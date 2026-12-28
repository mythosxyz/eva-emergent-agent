"""Headless CRON.md dispatch — ``eva cron tick``, the clock that needs no body.

The TUI's CronMixin is the only thing that ticks CRON.md: its poll timer
lives in the interactive process. When the Main TUI is down — reboot,
crash, migration, 3am — due ``Agent:`` jobs silently never fire: no child
process is spawned, no ``.cron.log`` block appears, no TIMELINE entry is
written. The absence is the failure (the 10-02 double no-start: both
reflection lanes, same night, zero traces). The interactive body was the
single point of failure for dispatch.

``eva cron tick`` is the same dispatch without the body: a one-shot,
process-shaped poll for host crontabs. A nightly entry like
``30 3 * * * cd /path/to/workspace && eva cron tick`` fires the due
``Agent:`` jobs as headless children (``kon.subagent``) exactly the way the
TUI would — same prompt block, same cross-process lock semantics, same
``rc=`` audit blocks in each sub-agent's ``.cron.log`` — so a missed 03:00
reflection leaves a trace, not silence.

What a tick does, per invocation:

- Discovers CRON.md from the working directory (the usual walk up to the
  git root / home) and re-parses it — edits take effect immediately, no
  daemon to restart.
- Dispatches only ``Agent:``-tagged jobs (recurring and one-shot; the
  dispatchable kinds). Plain jobs inject into a running agent — there is
  no body here; ``Persona:`` jobs run in-process against the main
  workspace's config and library; LATER jobs fire on the later pulse.
  All three are skipped with a printed reason, never silently.
- Persists last-fired baselines in ``<cron-dir>/.cron.state.json`` (the
  TUI keeps them in memory and reseeds on start; a tick is a fresh
  process every time, so its clock must survive between invocations).
  First sighting of a job seeds the baseline instead of firing — no
  back-fire storm for windows that elapsed before the tick was installed.
  A due slot that passed while nothing ran fires at the first tick that
  sees it (late delivery beats silent loss — recurring jobs included,
  once per slot, cron-style).
- One-shots fire when ``run_at`` has passed, archive themselves in
  CRON.md exactly like the TUI (``# (executed …, delivered)``), and keep
  a fired-guard in the state file so an archive write failure can never
  cause a re-fire.
- REQ jobs retry on sub-agent lock contention
  (``cron.required_retry_attempts`` / ``required_retry_delay_seconds``);
  non-REQ jobs drop the slot when the sub-agent is busy — the same
  semantics the TUI applies.
- Serialises overlapping ticks with a pid-stamped lock
  (``.cron-tick.lock`` next to CRON.md): a second tick reports and exits 0
  — the host cron will be back. If the Main TUI's poll is also live, both
  clocks may select the same job around a due boundary; the sub-agent's
  own session lock makes the loser a clean busy-drop.

The tick intentionally does not gate on ``[cron] enabled``: it is an
explicit operator invocation (the host crontab entry), not an ambient
poll that has to justify waking the agent. ``cron.filename`` and the REQ
retry knobs apply as usual. ``[heartbeat].cron`` / ``[compaction].cron``
config schedules are interactive-body machinery and are not ticked.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from croniter import croniter

from .context.cron import CronJob, archive_one_shot, build_cron_prompt, find_cron
from .session_lock import SessionBusyError, headless_session_lock
from .subagent import SubagentResult, resolve_agent_dir, run_subagent_prompt

# Persistent last-fired state, next to CRON.md (hidden, like .cron.log in
# the sub-agent workspaces): ``last_fired`` baselines for recurring jobs
# and ``fired_oneshots`` guards for one-shots, keyed by job key.
STATE_FILENAME = ".cron.state.json"
STATE_VERSION = 1

# Tick-level lock id: the lock file is ``<cron-dir>/.cron-tick.lock``
# (pid-stamped and stale-safe, the session-lock mechanics).
TICK_LOCK_ID = "cron-tick"

_PROMPT_ECHO_CHARS = 80


# ---------------------------------------------------------------------
# Persistent state
# ---------------------------------------------------------------------


def _empty_state() -> dict[str, Any]:
    return {"version": STATE_VERSION, "last_fired": {}, "fired_oneshots": {}}


def _load_state(path: Path) -> tuple[dict[str, Any], str | None]:
    """Load the tick state file, returning ``(state, warning)``.

    A missing file is the first-tick case (empty state, no warning). A
    corrupt one is degraded loudly to empty: re-seeding is the safe
    direction (a job fires later than intended, never twice).
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return _empty_state(), None
    except (OSError, ValueError) as e:
        return _empty_state(), f"unreadable state {path} ({e}); treating as empty"

    state = _empty_state()
    if not isinstance(raw, dict):
        return state, f"unexpected state shape in {path}; treating as empty"
    for section in ("last_fired", "fired_oneshots"):
        value = raw.get(section)
        if isinstance(value, dict):
            state[section] = {str(k): str(v) for k, v in value.items()}
    return state, None


def _save_state(path: Path, state: dict[str, Any]) -> bool:
    """Atomically persist the state. False means unwritable — callers must
    fail closed (without persisted last-fired, a recurring job would
    re-dispatch on every tick)."""
    state["version"] = STATE_VERSION
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return True
    except OSError:
        tmp.unlink(missing_ok=True)
        return False


def _prune(state: dict[str, Any], jobs: list[CronJob]) -> None:
    """Drop state entries whose jobs are gone or commented out.

    A just-fired one-shot survives this (its line is still active in the
    parse at selection time); the guard is reaped on a later tick once the
    archive has removed the line — or kept for as long as a failed archive
    leaves the line active, which is exactly the guard's job.
    """
    live = {job.key for job in jobs}
    for section in ("last_fired", "fired_oneshots"):
        state[section] = {k: v for k, v in state[section].items() if k in live}


# ---------------------------------------------------------------------
# Due selection (the tick-side twin of CronMixin._evaluate_job)
# ---------------------------------------------------------------------


def _select_jobs(
    jobs: list[CronJob], state: dict[str, Any], now: datetime
) -> tuple[list[CronJob], list[tuple[CronJob, str]]]:
    """Split parsed jobs into ``(due, skipped)`` and advance the state.

    Recurring jobs seed their baseline on first sighting (no back-fire
    for pre-install windows) and mark due slots as fired at selection —
    the same order CronMixin uses, which also deduplicates a duplicated
    line within one batch. One-shots due now are guarded immediately.
    Marks are committed (saved) before any child spawns: a tick that dies
    mid-dispatch leaves the child running as an independent process, and
    the committed mark correctly says "fired" — the inverse ordering
    would turn a tick death into a double dispatch on the next tick.
    """
    due: list[CronJob] = []
    skipped: list[tuple[CronJob, str]] = []
    for job in jobs:
        if not job.agent:
            if job.super_object:
                reason = (
                    f"{job.super_object} fires on the interactive scheduler "
                    "(Main TUI), not the headless tick"
                )
            else:
                reason = "no Agent: tag — needs the interactive body"
            if job.kind == "later":
                reason = "LATER fires on the later pulse (interactive)"
            skipped.append((job, reason))
            continue
        if job.kind == "later":
            skipped.append((job, "LATER fires on the later pulse (interactive)"))
            continue
        if job.kind == "oneshot":
            assert job.run_at is not None  # guaranteed by the parser
            if job.key in state["fired_oneshots"]:
                continue  # fired under a failed archive — the guard holds
            if job.run_at > now:
                continue  # future one-shot: neither due nor skipped
            state["fired_oneshots"][job.key] = now.isoformat()
            due.append(job)
            continue
        last = state["last_fired"].get(job.key)
        if last is None:
            state["last_fired"][job.key] = now.isoformat()
            continue
        try:
            last_dt = datetime.fromisoformat(last)
        except (TypeError, ValueError):
            state["last_fired"][job.key] = now.isoformat()  # corrupt entry: reseed
            continue
        try:
            nxt = croniter(job.cron_expr, last_dt).get_next(datetime)
        except Exception:
            continue
        if nxt <= now:
            state["last_fired"][job.key] = now.isoformat()
            due.append(job)
    return due, skipped


# ---------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------


async def _dispatch(job: CronJob, agent_dir: Path) -> SubagentResult:
    """One sub-agent dispatch with the TUI's REQ retry semantics."""
    from kon import config

    prompt = build_cron_prompt(job)
    attempts = config.cron.required_retry_attempts if job.required else 1
    delay = max(config.cron.required_retry_delay_seconds, 1.0)
    result: SubagentResult | None = None
    for attempt in range(1, attempts + 1):
        result = await run_subagent_prompt(agent_dir, prompt)
        if not result.busy or attempt == attempts:
            break
        await asyncio.sleep(delay)
    assert result is not None
    return result


def _echo(job: CronJob) -> str:
    text = (
        job.prompt
        if len(job.prompt) <= _PROMPT_ECHO_CHARS
        else job.prompt[:_PROMPT_ECHO_CHARS] + "…"
    )
    return text.replace("\n", " ")


def _report(job: CronJob, agent_dir: Path, result: SubagentResult) -> str:
    """One ``rc=`` line per dispatch — the .cron.log convention, on stdout.

    Host cron mail, a systemd unit or a redirect all capture the same
    provenance the sub-agent's own audit block carries, so a 03:00
    no-start is diagnosed from either end.
    """
    head = f'rc={result.returncode} agent={agent_dir} cron="{job.cron_expr}" {_echo(job)}'
    if result.ok:
        return head
    if result.busy:
        suffix = "(busy — REQ retries exhausted)" if job.required else "(busy — dropped)"
        return f"{head} {suffix}"
    detail = result.stderr_tail.splitlines()[-1] if result.stderr_tail else ""
    return f"{head} (failed{': ' + detail if detail else ''})"


def _run_due(due: list[CronJob], state: dict[str, Any], state_file: Path, now: datetime) -> int:
    """Dispatch due jobs sequentially, committing the state after each.

    Exit code: 0 when every dispatch completed or was a clean drop
    (non-REQ busy is cron semantics — the sub-agent was occupied, the slot
    goes to it), 1 when any child failed, a REQ job exhausted its busy
    retries, or the state could not be committed.
    """
    exit_code = 0
    for job in due:
        agent_dir = resolve_agent_dir(job.agent, relative_to=job.source_path)
        result = asyncio.run(_dispatch(job, agent_dir))
        # Stamp last-fired with the same clock selection used (the injected
        # ``now``, real wall time in production): a mixed clock would make
        # the next due-check compute from a different timeline than the
        # marks (the date-dependent tick test caught exactly that).
        stamp = now.isoformat()
        if job.kind == "oneshot":
            if not archive_one_shot(job.source_path, job.raw_line, "delivered", now):
                print(
                    f"warning: could not archive one-shot in {job.source_path} "
                    f"(line {job.line_no}) — the state-file guard keeps it from re-firing",
                    file=sys.stderr,
                )
        else:
            state["last_fired"][job.key] = stamp
        if not _save_state(state_file, state):
            print(
                f"cron tick: could not write {state_file} — stopping before the next "
                "dispatch (fail closed: without persisted last-fired a recurring "
                "job would re-fire on every tick)",
                file=sys.stderr,
            )
            print(_report(job, agent_dir, result))
            return 1
        print(_report(job, agent_dir, result))
        if not (result.ok or (result.busy and not job.required)):
            # A failed child fails the tick; a busy drop fails it only for
            # REQ jobs — REQ is the operator's "this must run", so when the
            # retries ran out, the host cron should hear about it.
            exit_code = 1
    return exit_code


# ---------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------


def run_cron_tick(
    *, cwd: str | None = None, state_path: str | None = None, now: datetime | None = None
) -> int:
    """Fire due ``Agent:`` jobs from the discovered CRON.md, once.

    Returns a process exit code: 0 = tick completed (whether or not jobs
    fired; skips and non-REQ busy-drops are normal cron traffic), 1 =
    nothing to tick (no CRON.md), a failed child, a REQ job that exhausted
    its busy retries, or an unwritable state file.
    """
    now = now or datetime.now()
    parsed = find_cron(cwd)
    if parsed is None:
        print(
            "cron tick: no CRON.md found (searched from the working directory up "
            "to the git root / home)",
            file=sys.stderr,
        )
        return 1

    cron_file = Path(parsed.path)
    state_file = Path(state_path).expanduser() if state_path else cron_file.parent / STATE_FILENAME
    state, warning = _load_state(state_file)
    if warning:
        print(f"cron tick: {warning}", file=sys.stderr)

    due, skipped = _select_jobs(parsed.jobs, state, now)
    for job, reason in skipped:
        print(f"skip: [{job.kind}] {job.cron_expr} {_echo(job)} ({reason})")
    _prune(state, parsed.jobs)

    # Commit seeds and marks before anything dispatches: an unwritable
    # state file must fail the tick before a child is spawned, or every
    # tick would re-dispatch the same due jobs.
    if not _save_state(state_file, state):
        print(
            f"cron tick: cannot write {state_file} — refusing to dispatch "
            "(fail closed: without persisted last-fired a recurring job would "
            "re-fire on every tick)",
            file=sys.stderr,
        )
        return 1

    if not due:
        print(f"cron tick: 0 due, {len(skipped)} skipped ({cron_file})")
        return 0

    print(f"cron tick: {len(due)} due, {len(skipped)} skipped ({cron_file})")
    try:
        with headless_session_lock(cron_file.parent, TICK_LOCK_ID):
            return _run_due(due, state, state_file, now)
    except SessionBusyError as e:
        print(f"cron tick: another tick holds the lock — skipping ({e})", file=sys.stderr)
        return 0
    except OSError as e:
        print(f"cron tick: cannot acquire the tick lock: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # never leave the host cron without a diagnosis
        print(f"cron tick: unexpected failure: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
