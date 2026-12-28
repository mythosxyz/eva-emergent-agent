"""Drives scheduled CRON.md jobs.

This is the INTERACTIVE clock: the poll timer lives in the TUI process, so
while the Main TUI is down nothing ticks here. ``eva cron tick``
(:mod:`kon.cron_tick`) is the headless twin for host crontabs — it fires
due ``Agent:`` jobs with the same dispatch machinery (``kon.subagent``),
prompt block and ``.cron.log`` audit trail, no body required.

A poll timer fires every ``cron.poll_interval_seconds`` (default 60s). On
each poll, CRON.md is re-read and parsed. Two job kinds are supported:

Recurring cron jobs — for each job whose next scheduled time (since last
fire) is in the past:

- If the agent is idle: inject the prompt as a user message via the standard
  ``_run_agent`` path.
- If the agent is busy and the job is **not** REQ: skip the tick. The next
  due time is recomputed from the last fire, so the missed slot is dropped
  (cron semantics — no catch-up).
- If the agent is busy and the job **is** REQ: schedule a retry. Retries run
  ``cron.required_retry_attempts`` times with ``cron.required_retry_delay_seconds``
  between them. If all attempts find the agent still busy, the prompt is
  force-appended to ``_pending_queue`` so the active run drains it next.

One-shot timestamp jobs (``YYYY-MM-DD[-HH[-MM[-SS]]] prompt [REQ]``) — fire
once when ``run_at`` is reached, then archive themselves by commenting out
their line in CRON.md with an execution note (delivered / queued / skipped).
If the agent is busy at fire time, non-REQ jobs are archived as skipped
immediately (no retry); REQ jobs follow the same retry/force-enqueue path
as recurring jobs and are archived when resolved. Commented entries are
never re-parsed, so a one-shot never re-executes; the in-memory
``_cron_last_fired`` guard additionally prevents re-firing within a session
even if the archive write fails.

LATER jobs (``LATER prompt [ONE] [REQ] [Agent:<path>]``) are NOT driven by
this poll — they fire on the later pulse once agent and user have been
idle for ``later.idle_timeout_minutes`` (see :mod:`kon.ui.later`).

**Config schedules** — two optional cron expressions in config.toml ride the
same poll (no CRON.md file needed): ``[heartbeat].cron`` fires the
HEARTBEAT.md event at the scheduled times instead of the fixed interval
timer, and ``[compaction].cron`` compacts the agent (the exact ``/compact``
path — LLM summary via the configured delegate) at the scheduled times.
Both exist for huge-context windows (GLM-5.2+ 1M): the window rarely fills
enough to trigger overflow compaction, but the *weight* of stale context
still grows with wall-clock time — so the operator compacts on a schedule
instead (e.g. nightly at 03:00). A compaction fire whose context window
fill is at or below ``[compaction].cron_fill_skip`` (default 10%) is
skipped: a boundary on a nearly-empty window buys nothing but still pays
the delegate call. Config slots are **deferred, not dropped**: while the
agent is busy the slot stays due and fires at the first idle poll after its
scheduled time (poll_interval_seconds granularity).

**Sub-agent jobs** (any kind tagged ``Agent:/path/to/agent``) never inject
into this agent: they are dispatched as a separate headless eva process
running in the tagged workspace (see :mod:`kon.subagent`), which resumes
that workspace's own session. Dispatch happens regardless of this agent's
busy/compacting state — the sub-agent has its own cross-process lock. REQ
sub-agent jobs retry on lock contention; one-shots archive as delivered
once dispatched.

**Persona jobs** (any kind tagged ``Persona:<name>``) likewise never inject
into this agent: they run a named ``[personas.<name>]`` delegate in-process
(see :mod:`kon.persona`) — its own session shard, its own model route, its
reply filed into its Library. Same busy/REQ semantics as sub-agent jobs.

**The wake-gate** ("the window law"): while a persona dispatch
is pending on this runtime, every MAIN-lane ambient wake defers,
open-ended-forward — heartbeat (both schedules), scheduled compaction, plain
CRON.md jobs, the LATER pulse, REQ retries. A main-lane wake landing inside
a persona dispatch's pending window is the mechanism that starves the dial:
dispatch survives late wakes; completion survives nothing. The gate opens
when the persona run completes or gives up — no retry-after, ever (zombie
dials stay dead; silence is loud at a network-detectable address). User/IPC
messages are never gated: the user is sovereign.

**Timer promotion / super-objects**: a recurring CRON.md line whose prompt
is exactly ``HEARTBEAT``, ``COMPACTION``, ``SLEEP`` or ``DAY`` fires a
built-in scheduler pass (see :mod:`kon.context.cron`). These slots are
DEFERRED, not dropped — same semantics as the config.toml cron schedules:
while busy (or gated) the slot stays due and is taken at the first idle
poll. A ``HEARTBEAT``/``COMPACTION`` line duplicates the matching
config.toml timer at your peril (wake-family uniqueness — a one-time
warning is announced).

**The DAY system**: ``<cron-expr> DAY [N]`` starts the day —
humans start their day when they decide, even if the day has started
already. On the first poll of each new calendar day (while a DAY line
exists) the day-file trio rotates: DAY.md → YESTERDAY.md, YESTERDAY.md →
JOURNAL/YYYY-MM-DD.md, a fresh empty DAY.md (:mod:`kon.context.day`). The
DAY fire then injects the DAY.md wake. ``N`` budgets the DAY PULSES —
uniquely-tracked idle re-wakes for the rest of the day (checked on this
same poll, sharing the LATER idle clock and freeze semantics) so a day
with downloads, builds or pending replies keeps itself alive without
spending — or being spent by — the ``[later].max_laters`` budget. The
budget is live-read from CRON.md every poll: a seat editing ``DAY 4`` in
its HEARTBEAT raises the remaining budget without a restart.

Last-fired timestamps are kept in-memory and reset on restart, so recurring
jobs do not back-fire for windows that elapsed while Eva was offline.
One-shot jobs are the exception: an entry whose time already passed while
Eva was offline fires on the first poll that sees it due (late delivery
beats silent loss — archiving guarantees it only ever happens once).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from croniter import croniter
from textual.timer import Timer

from ..context import find_cron, find_heartbeat
from ..context.cron import (
    SUPER_OBJECT_COMPACTION,
    SUPER_OBJECT_DAY,
    SUPER_OBJECT_HEARTBEAT,
    SUPER_OBJECT_SLEEP,
    archive_one_shot,
)
from ..context.cron import build_cron_prompt as _build_cron_prompt
from .chat import ChatLog
from .widgets import QueueDisplay

if TYPE_CHECKING:
    from ..context.cron import CronJob


class WakeGateMixin:
    """The wake-gate ("the window law").

    Shared base of the heartbeat, cron and later mixins: while a persona
    dispatch is pending on this runtime, every MAIN-lane ambient wake defers,
    open-ended-forward — heartbeat (both schedules), scheduled compaction,
    plain CRON.md jobs, the LATER pulse, REQ retries. A main-lane wake
    landing inside a persona dispatch's pending window is the mechanism that
    starves the dial: dispatch survives late wakes; completion survives
    nothing. The gate opens when the persona run completes or gives up — no
    retry-after, ever (zombie dials stay dead; silence is loud at a
    network-detectable address). User/IPC messages are never gated: the user is
    sovereign.
    """

    def _persona_gate_active(self) -> bool:
        """True while any persona dispatch is in flight on this runtime."""
        # getattr fallback so partial harnesses (no app __init__) never
        # explode on the gate — same pattern as LaterMixin's pulse counter.
        return bool(getattr(self, "_persona_dispatches", None))

    def _begin_persona_dispatch(self, key: str) -> None:
        dispatches = getattr(self, "_persona_dispatches", None)
        if dispatches is None:
            dispatches = set()
            self._persona_dispatches = dispatches
        dispatches.add(key)

    def _end_persona_dispatch(self, key: str) -> None:
        dispatches = getattr(self, "_persona_dispatches", None)
        if dispatches is not None:
            dispatches.discard(key)


class CronMixin(WakeGateMixin):
    _is_running: bool
    _compacting: bool
    _cwd: str
    _cron_poll_timer: Timer | None
    _cron_last_fired: dict[str, datetime]
    _cron_retry_timers: dict[str, Timer]
    _config_cron_last_fired: dict[str, datetime]
    _pending_queue: Any  # deque[tuple[str, str]] — typed loosely for mixin use
    # Wake-gate: the keys of persona dispatches currently in flight on this
    # runtime. While non-empty, main-lane ambient wakes defer (see the
    # WakeGateMixin docstring — "the window law").
    _persona_dispatches: set[str]
    # [SLEEP] cycle state machine: None = idle, else the current stage (see
    # _fire_sleep_cycle / _advance_sleep_cycle).
    _sleep_stage: str | None
    _sleep_persona: str
    _sleep_persona_failed: bool
    _sleep_cron_expr: str
    # The LAM (Last Assistant Message): the curate turn's
    # closing prose, held between stage 2 and stage 3 so the compaction
    # boundary lands as EOD_SUM + LAM. Class-level fallback so partial
    # harnesses never explode (same pattern as the DAY state below).
    _sleep_lam: str | None = None
    # One-shot wake-family-uniqueness warning flag.
    _cron_uniqueness_warned: bool
    # DAY system state: the last DAY fire's date ("YYYY-MM-DD"), the pulses
    # used from today's budget, and whether the spent-budget notice ran.
    # Class-level fallbacks so partial harnesses never explode (same pattern
    # as LaterMixin's pulse counter).
    _day_started_date: str | None = None
    _day_pulses_used: int = 0
    _day_budget_spent_announced: bool = False
    # The last day-rotation announcement key ("YYYY-MM-DD:kind") so a
    # rotation failure announces once per day, not once per poll.
    _day_rotation_announced: str = ""

    if TYPE_CHECKING:
        app: Any
        query_one: Any
        run_worker: Any
        _run_agent: Any
        _runtime: Any

        def _update_queue_display(self) -> None: ...
        def _reset_later_budget(self) -> None: ...
        def _publish_boundary_event(self, event: str, **extra: Any) -> int: ...
        def _fire_heartbeat_from_cron(self) -> bool: ...

    def _setup_cron(self) -> None:
        from kon import config

        if not (config.cron.enabled or self._config_crons_active()):
            self._cron_poll_timer = None
            return

        interval = max(config.cron.poll_interval_seconds, 1.0)
        self._cron_poll_timer = self.app.set_interval(interval, self._poll_cron)

    def _stop_cron(self) -> None:
        if self._cron_poll_timer is not None:
            self._cron_poll_timer.stop()
            self._cron_poll_timer = None
        for timer in list(self._cron_retry_timers.values()):
            timer.stop()
        self._cron_retry_timers.clear()

    def _poll_cron(self) -> None:
        from kon import config

        now = datetime.now()
        parsed: Any = None
        if config.cron.enabled:
            parsed = find_cron(self._cwd)
            if parsed is not None:
                self._warn_wake_family_duplicates(parsed)
                # The DAY system's midnight rotation runs BEFORE any job is
                # evaluated: a DAY fire landing on the same poll must see
                # the rotated trio (empty DAY.md, yesterday banked).
                self._rotate_day_files(parsed, now)
                # Routed dispatches (Agent:/Persona:) evaluate BEFORE the
                # main-lane jobs and super-objects: a persona dial due on the
                # same poll as a compaction/heartbeat slot must hold the
                # wake-gate before those slots are judged, or a same-minute
                # compaction would fire into the dial's pending window — the
                # exact race the gate exists to kill (file order must not be
                # load-bearing).
                jobs = [
                    job
                    for job in parsed.jobs
                    if not (job.agent or job.persona) and job.kind != "later"
                ]
                routed = [
                    job
                    for job in parsed.jobs
                    if (job.agent or job.persona) and job.kind != "later"
                ]
                for job in [*routed, *jobs]:
                    self._evaluate_job(job, now)
        self._advance_sleep_cycle(now)
        self._poll_day_pulse(parsed, now)
        self._poll_config_crons(now)

    # ------------------------------------------------------------------
    # Super-objects (timer promotion: HEARTBEAT / COMPACTION / SLEEP)
    # ------------------------------------------------------------------

    def _warn_wake_family_duplicates(self, parsed: Any) -> None:
        """Announce a config.toml timer + CRON.md super-object duplication.

        Wake-family uniqueness (REV 2's rival law): running the config
        heartbeat AND a CRON.md HEARTBEAT line — or config compaction cron
        AND a COMPACTION line — creates new rival wakes, the exact mechanism
        the window law kills. Warned once per session; the runtime still
        honours both (the operator resolves the duplication).
        """
        if getattr(self, "_cron_uniqueness_warned", False):
            return
        from kon import config

        self._cron_uniqueness_warned = True
        if not parsed.jobs:
            return
        supers = {job.super_object for job in parsed.jobs if job.super_object}
        messages: list[str] = []
        if config.heartbeat.enabled and config.heartbeat.cron and SUPER_OBJECT_HEARTBEAT in supers:
            messages.append(
                "wake-family duplication: [heartbeat].cron in config.toml AND a "
                '"HEARTBEAT" line in CRON.md both drive the heartbeat — disable one '
                "(timers moved to CRON.md: config keeps mechanics, CRON.md keeps timers)"
            )
        if config.compaction.cron and SUPER_OBJECT_COMPACTION in supers:
            messages.append(
                "wake-family duplication: [compaction].cron in config.toml AND a "
                '"COMPACTION" line in CRON.md both drive scheduled compaction — '
                "disable one"
            )
        if not messages:
            return
        try:
            chat = self.query_one("#chat-log", ChatLog)
            for text in messages:
                chat.add_info_message(f"⚠ {text}", warning=True)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Config-driven schedules ([heartbeat].cron / [compaction].cron)
    # ------------------------------------------------------------------

    def _config_crons_active(self) -> bool:
        """Whether any config.toml cron schedule is configured (heartbeat or
        compaction). These ride the CRON.md poll timer without needing
        ``[cron] enabled`` or a CRON.md file."""
        from kon import config

        return bool((config.heartbeat.enabled and config.heartbeat.cron) or config.compaction.cron)

    def _config_cron_schedules(self) -> list[tuple[str, str, Callable[[], bool]]]:
        """The active config schedules as ``(key, expr, fire)`` triples.

        ``fire`` returns True when the slot was consumed (fired or nothing
        to do), False to defer it to the next poll.
        """
        from kon import config

        schedules: list[tuple[str, str, Callable[[], bool]]] = []
        if config.heartbeat.enabled and config.heartbeat.cron:
            expr = config.heartbeat.cron
            schedules.append((f"heartbeat\n{expr}", expr, self._fire_heartbeat_from_cron))
        if config.compaction.cron:
            expr = config.compaction.cron
            schedules.append((f"compaction\n{expr}", expr, self._fire_cron_compaction))
        return schedules

    def _poll_config_crons(self, now: datetime) -> None:
        for key, expr, fire in self._config_cron_schedules():
            self._evaluate_config_cron(key, expr, now, fire)

    def _evaluate_config_cron(
        self, key: str, expr: str, now: datetime, fire: Callable[[], bool]
    ) -> None:
        """Due-check one config-driven cron schedule.

        Same first-sighting baseline as recurring CRON.md jobs: the first
        poll after startup seeds the baseline so nothing back-fires for
        windows that elapsed before Eva started. Unlike CRON.md jobs, slots
        are deferred rather than dropped: while ``fire`` reports busy the
        slot stays due (last-fired is not advanced) and is taken at the
        first idle poll after the scheduled time.
        """
        last = self._config_cron_last_fired.get(key)
        if last is None:
            self._config_cron_last_fired[key] = now
            return

        try:
            nxt = croniter(expr, last).get_next(datetime)
        except Exception:
            # Invalid expressions never fire (config validation normally
            # disabled them already — this is the belt to the braces).
            return

        if nxt > now:
            return

        if fire():
            self._config_cron_last_fired[key] = now

    def _fire_cron_compaction(self) -> bool:
        """A ``[compaction].cron`` slot (or a CRON.md ``COMPACTION`` line) is
         due: compact via the exact ``/compact`` path (``runtime.compact_now()``
        , compaction delegate included). Returns False while busy/compacting
         OR while the wake-gate holds, so the slot defers to the next poll;
         consumes it otherwise — even when there is nothing to compact yet (no
         conversation) or the window fill is at or below ``cron_fill_skip`` (a
         boundary on a nearly-empty window buys nothing), the scheduled tick
         happened.
        """
        if self._persona_gate_active() or self._is_running or self._compacting:
            return False

        runtime = getattr(self, "_runtime", None)
        if (
            runtime is None
            or runtime.provider is None
            or runtime.session is None
            or not runtime.session.all_messages
        ):
            return True

        from kon import config

        threshold = config.compaction.cron_fill_skip
        if threshold > 0:
            from ..runtime import context_fill_percent

            fill = context_fill_percent(runtime)
            if fill <= threshold:
                chat = self.query_one("#chat-log", ChatLog)
                chat.add_info_message(
                    f"◷ Scheduled compaction skipped "
                    f"(fill {fill:.1f}% <= cron_fill_skip {threshold:g}%)"
                )
                return True

        expr = config.compaction.cron
        chat = self.query_one("#chat-log", ChatLog)
        if expr:
            chat.add_info_message(f"◷ Scheduled compaction ({expr})")
        chat.show_spinner_status("Compacting...")
        self._compacting = True
        self._publish_boundary_event("compaction_start", boundary="compact")
        self.run_worker(self._do_cron_compaction(), exclusive=True)
        return True

    async def _do_cron_compaction(self) -> None:
        """Worker body for the cron-driven compaction (mirrors ``/compact``)."""
        chat = self.query_one("#chat-log", ChatLog)
        try:
            result = await self._runtime.compact_now()
            self._compacting = False
            chat.add_compaction_message(result.tokens_before)
            self._publish_boundary_event(
                "compaction_complete", boundary="compact", tokens_before=result.tokens_before
            )
        except Exception as e:
            self._compacting = False
            self._publish_boundary_event(
                "compaction_complete", boundary="compact", aborted=True, reason=str(e)
            )
            # Scheduled compaction failures are not fatal (unlike an overflow
            # boundary there is no context pressure behind this fire) — but
            # they should be visible: the operator scheduled this deliberately.
            chat.add_info_message(f"⚠ Scheduled compaction failed: {e}", warning=True)

    def _evaluate_job(self, job: CronJob, now: datetime) -> None:
        if job.kind == "oneshot":
            self._evaluate_one_shot(job, now)
            return

        last = self._cron_last_fired.get(job.key)
        if last is None:
            # First sighting: seed baseline to now so we don't back-fire
            # for windows that elapsed before Eva started.
            self._cron_last_fired[job.key] = now
            return

        try:
            nxt = croniter(job.cron_expr, last).get_next(datetime)
        except Exception:
            return

        if nxt > now:
            return

        if job.super_object:
            # Super-object slots are deferred, not dropped (config-cron
            # semantics): the slot is consumed only when the pass actually
            # fired (or had nothing to do) — never while busy or gated.
            if self._fire_super_object(job):
                self._cron_last_fired[job.key] = now
            return

        if self._persona_gate_active():
            # Wake-gate: a main-lane job stays due, open-ended-forward,
            # until the persona dispatch completes or gives up.
            return

        self._cron_last_fired[job.key] = now
        self._fire_cron_job(job)

    def _evaluate_one_shot(self, job: CronJob, now: datetime) -> None:
        assert job.run_at is not None  # guaranteed by the parser
        if job.run_at > now:
            return
        if job.key in self._cron_last_fired:
            # Already resolved this session — normally the archive write
            # removed the entry, but guard re-firing if it failed.
            return
        if self._compacting or self._persona_gate_active():
            # Defer the decision until compaction finishes / the gate opens;
            # the entry stays active and is re-evaluated on the next poll.
            return

        self._cron_last_fired[job.key] = now
        self._fire_one_shot(job)

    # ------------------------------------------------------------------
    # Super-objects (timer promotion: HEARTBEAT / COMPACTION / SLEEP)
    # ------------------------------------------------------------------

    def _fire_super_object(self, job: CronJob) -> bool:
        """Fire one built-in scheduler pass for a super-object CRON.md line.

        Returns True when the slot was consumed (fired, or nothing to do);
        False to defer it to the next poll (busy / wake-gate). Super-objects
        never inject a prompt into the agent.
        """
        if job.super_object == SUPER_OBJECT_HEARTBEAT:
            return self._fire_heartbeat_from_cron()
        if job.super_object == SUPER_OBJECT_COMPACTION:
            return self._fire_cron_compaction()
        if job.super_object == SUPER_OBJECT_SLEEP:
            return self._fire_sleep_cycle(job)
        if job.super_object == SUPER_OBJECT_DAY:
            return self._fire_day(job)
        return True  # unknown keyword: consume quietly (parser is forward-open)

    # ------------------------------------------------------------------
    # The DAY system (day-file rotation + the DAY fire + DAY pulses)
    # ------------------------------------------------------------------

    def _day_job(self, parsed: Any) -> CronJob | None:
        """The CRON.md DAY super-object line (first match; None if absent).

        Accepts a ``ParsedCronFile`` or a bare job list (test harnesses).
        """
        if parsed is None:
            return None
        jobs = parsed.jobs if hasattr(parsed, "jobs") else parsed
        return next((job for job in jobs if job.super_object == SUPER_OBJECT_DAY), None)

    def _day_budget(self, job: CronJob | None) -> int:
        """Today's DAY pulse budget: the line's N, or ``[day].pulses``.

        Read live on every poll — a seat editing ``DAY 4`` in CRON.md during
        its HEARTBEAT raises the remaining budget without a restart.
        """
        from kon import config

        if job is not None and job.day_pulses is not None:
            return job.day_pulses
        return config.day.pulses

    def _rotate_day_files(self, parsed: Any, now: datetime) -> None:
        """The midnight rotation, run on the first poll of each new day.

        Only while a DAY line exists in CRON.md (adoption is a CRON.md edit).
        Failures announce once per day — a broken rotation must never spin on
        every poll. The smart-roll parts (carry open rows, NOTES/ map,
        reflection links) ride the ``[day]`` config toggles.
        """
        job = self._day_job(parsed)
        if job is None:
            return
        from kon import config

        from ..context.day import rotate_day_files

        day_cfg = config.day
        try:
            result = rotate_day_files(
                Path(job.source_path).parent,
                now.date(),
                carry_open_tasks=day_cfg.carry_open_tasks,
                notes_map=day_cfg.notes_map,
                reflection_links=day_cfg.reflection_links,
            )
        except Exception as e:
            key = f"{now.date().isoformat()}:error"
            if self._day_rotation_announced != key:
                self._day_rotation_announced = key
                self._announce_day(f"⚠ DAY rotation failed: {e}", warning=True)
            return
        if result.did_something:
            self._day_rotation_announced = f"{now.date().isoformat()}:rotated"
            parts = []
            if result.rolled:
                parts.append("DAY.md → YESTERDAY.md")
            if result.journaled:
                parts.append(f"YESTERDAY.md → {Path(result.journaled).name}")
            if result.carried_tasks:
                parts.append(f"{result.carried_tasks} row(s) carried forward")
            if result.carried_bullets:
                parts.append(f"{result.carried_bullets} bullet row(s) carried forward")
            if result.shape_carried:
                parts.append("shape carried forward")
            if result.notes_mapped:
                parts.append(f"NOTES/ map ({result.notes_mapped})")
            if result.day_reset:
                parts.append("fresh DAY.md")
            if result.reflections_linked:
                parts.append(f"{result.reflections_linked} reflection link(s)")
            self._announce_day(f"☀ Day rotation ({now.date().isoformat()}): {', '.join(parts)}")

    def _fire_day(self, job: CronJob, now: datetime | None = None) -> bool:
        """Fire the DAY start: open the day, inject the DAY.md wake.

        Returns False to defer the slot (busy or gated — super-object
        semantics: deferred, never dropped); True when consumed. The fire
        opens the day's pulse budget (the line's N or ``[day].pulses``).
        ``now`` is the poll clock — real wall time in production, injected
        in tests so the pulse date-guard cannot straddle a calendar day.
        """
        if self._persona_gate_active() or self._is_running or self._compacting:
            return False
        budget = self._day_budget(job)
        self._day_started_date = (now or datetime.now()).strftime("%Y-%m-%d")
        self._day_pulses_used = 0
        self._day_budget_spent_announced = False
        prompt = self._build_day_prompt(job, "start", budget, budget)
        try:
            chat = self.query_one("#chat-log", ChatLog)
            chat.add_user_message(f"☀ Day ({job.cron_expr}) — start the day ({budget} pulses)")
        except Exception:
            pass
        # The DAY wake is a message boundary like any cron injection.
        self._reset_later_budget()
        self._is_running = True
        self.run_worker(self._run_agent(prompt), exclusive=True)
        return True

    def _poll_day_pulse(self, parsed: Any, now: datetime) -> None:
        """The DAY pulse check, driven by the cron poll.

        A DAY pulse is a uniquely-tracked idle wake: after today's DAY fire,
        the seat gets up to N idle-time re-wakes to continue its day —
        counted against the DAY budget, never against ``[later].max_laters``
        (and LATER pulses never spend the DAY budget). Shares the LATER
        idle clock and freeze semantics: while the agent is busy, gated, or
        inside QUIET-HOURS the pulse waits — the clock state decides.
        """
        from kon import config

        job = self._day_job(parsed)
        if job is None:
            return
        today = now.strftime("%Y-%m-%d")
        if self._day_started_date != today:
            return  # the day has not been started (no DAY fire yet today)
        budget = self._day_budget(job)
        if self._day_pulses_used >= budget:
            if budget > 0 and not self._day_budget_spent_announced:
                self._day_budget_spent_announced = True
                self._announce_day(
                    f"☀ Day budget spent ({self._day_pulses_used}/{budget} day pulses "
                    "today) — edit the DAY line in CRON.md for more"
                )
            return
        if self._persona_gate_active():
            return  # wake-gate: freeze (idle clock untouched, like the LATER pulse)
        if self._is_running or self._compacting:
            # Agent busy → the combined idle clock has not started yet (the
            # same reset the later poll applies; harmless when doubled).
            self._touch_day_idle_clock()
            return
        quiet_active = getattr(self, "_later_quiet_active", None)
        if quiet_active is not None and quiet_active():
            return  # QUIET-HOURS: freeze
        elapsed = self._touch_day_idle_clock(peek=True)
        if elapsed < config.later.idle_timeout_minutes * 60.0:
            return
        self._day_pulses_used += 1
        remaining = budget - self._day_pulses_used
        prompt = self._build_day_prompt(job, "pulse", budget, remaining)
        try:
            chat = self.query_one("#chat-log", ChatLog)
            chat.add_user_message(
                f"☀ Day pulse ({self._day_pulses_used}/{budget}) — continue the day"
            )
        except Exception:
            pass
        self._reset_later_budget()
        self._is_running = True
        self.run_worker(self._run_agent(prompt), exclusive=True)

    def _touch_day_idle_clock(self, peek: bool = False) -> float:
        """Read (or reset) the shared agent+user idle clock.

        The clock itself lives in LaterMixin (``_later_last_activity``);
        getattr keeps standalone-CronMixin harnesses alive.
        """
        stamp = getattr(self, "_later_last_activity", None)
        if stamp is None:
            stamp = time.monotonic()
            if not peek:
                self._later_last_activity = stamp
            return 0.0
        if not peek:
            self._later_last_activity = time.monotonic()
        return time.monotonic() - stamp

    def _build_day_prompt(self, job: CronJob, kind: str, budget: int, count: int) -> str:
        """The ``<day>`` wake block: config mechanics, scheduler timing.

        The prose is resolved at fire time: a SYSTEM.md ``day.start`` /
        ``day.pulse`` section wins, else the ``[day]`` config value — live,
        no restart (the seat edits its own wake prose).
        """
        from kon import config

        from ..context.system import KEY_DAY_PULSE, KEY_DAY_START, system_prose

        day = config.day
        fallback = day.start_prompt if kind == "start" else day.pulse_prompt
        key = KEY_DAY_START if kind == "start" else KEY_DAY_PULSE
        text = system_prose(key, fallback, self._cwd)
        text = text.replace("{pulses}", str(budget)).replace("{remaining}", str(count))
        kind_attr = ' kind="pulse"' if kind == "pulse" else ' kind="start"'
        intro = (
            "This is the DAY fire — the seat's day is starting. Undertake the task above."
            if kind == "start"
            else "This is a DAY pulse — the day-start scheduler waking you to continue "
            "the day. Undertake the task above."
        )
        return (
            f'<day schedule="{job.cron_expr}"{kind_attr} pulses="{budget}" '
            f'remaining="{count}">\n{text}\n</day>\n\n{intro}'
        )

    def _announce_day(self, text: str, warning: bool = False) -> None:
        try:
            chat = self.query_one("#chat-log", ChatLog)
            chat.add_info_message(text, warning=warning)
        except Exception:
            pass

    def _fire_sleep_cycle(self, job: CronJob) -> bool:
        """Fire the [SLEEP] cycle (stage 1: the persona's night watch).

        Returns False to defer the slot (busy, gated, or a cycle already in
        flight); True when the slot was consumed. With ``[sleep]
        enabled = false`` the slot is consumed with a visible no-op — a
        SLEEP line on a seat that has not adopted the cycle announces
        instead of silently doing nothing.
        """
        from kon import config

        from ..context.system import KEY_SLEEP_PERSONA, system_prose

        sleep = config.sleep
        if not sleep.enabled:
            self._announce_sleep(
                "☾ SLEEP line ignored: [sleep] enabled = false in config.toml "
                "(the cycle is config-gated; enable it or remove the line)"
            )
            return True
        if self._sleep_stage_current() is not None:
            return False  # one cycle at a time — defer
        if self._persona_gate_active() or self._is_running or self._compacting:
            return False
        persona = sleep.persona.strip()
        if not persona or persona not in config.personas:
            self._announce_sleep(
                f"☾ SLEEP cycle aborted: [sleep].persona {persona!r} is not a "
                "declared [personas.*] section in config.toml"
            )
            return True  # config mistake must not spin on a due slot

        prompt = system_prose(KEY_SLEEP_PERSONA, sleep.persona_prompt.strip(), self._cwd).strip()
        self._sleep_stage = "persona"
        self._sleep_persona = persona
        self._sleep_persona_failed = False
        self._sleep_cron_expr = job.cron_expr
        self._sleep_lam = None  # a fresh cycle never inherits a stale handoff
        try:
            chat = self.query_one("#chat-log", ChatLog)
            chat.add_info_message(
                f"☾ Sleep cycle ({job.cron_expr}) stage 1: persona {persona} "
                "keeps the night watch (wake-gate held)"
            )
        except Exception:
            pass
        # Route through the persona dispatch path so the wake-gate covers
        # the whole pending window (the window law: this stage is exactly
        # what main-lane wakes used to starve).
        dispatch = replace(
            job,
            persona=persona,
            prompt=prompt,
            agent="",
            required=False,
            super_object=SUPER_OBJECT_SLEEP,
        )
        self._dispatch_persona_job(dispatch, announce=False)
        return True

    def _announce_sleep(self, text: str, warning: bool = False) -> None:
        try:
            chat = self.query_one("#chat-log", ChatLog)
            chat.add_info_message(text, warning=warning)
        except Exception:
            pass

    def _sleep_stage_current(self) -> str | None:
        """The active SLEEP stage (getattr fallback for partial harnesses)."""
        return getattr(self, "_sleep_stage", None)

    def _advance_sleep_cycle(self, now: datetime) -> None:
        """The SLEEP cycle's waiting stages, driven by the cron poll.

        Each stage waits for the previous one and for an idle, ungated main
        lane; the stage-triggering happens here, the stage COMPLETION sets
        the next stage (inside the stage's worker, so ordering is exact).
        A restart mid-cycle drops the remaining stages (in-memory state).
        """
        stage = self._sleep_stage_current()
        if stage == "wake-read":
            if self._persona_gate_active() or self._is_running or self._compacting:
                return
            self._inject_sleep_wake_read(now)
        elif stage == "compact":
            if self._is_running or self._compacting:
                return
            self._start_sleep_compaction(now)
        elif stage == "heartbeat":
            if self._persona_gate_active() or self._is_running or self._compacting:
                return
            self._inject_sleep_heartbeat(now)

    def _sleep_main_prompt(self) -> str:
        from kon import config

        from ..context.system import KEY_SLEEP_MAIN, system_prose
        from ..persona import library_dir, resolve_persona

        sleep = config.sleep
        stale_note = ""
        if getattr(self, "_sleep_persona_failed", False):
            stale_note = (
                " Note: last night's Inner Self run FAILED before filing a "
                "reflection — LATEST.md may be stale; check its date and be "
                "honest about the gap in your curate."
            )
        library = "Library"
        try:
            spec = resolve_persona(self._sleep_persona)
            library = str(library_dir(self._cwd, self._sleep_persona, spec))
        except Exception:
            pass
        prompt = system_prose(KEY_SLEEP_MAIN, sleep.main_prompt.strip(), self._cwd)
        return (
            prompt.replace("{persona}", self._sleep_persona)
            .replace("{library}", library)
            .replace("{stale_note}", stale_note)
        )

    def _inject_sleep_wake_read(self, now: datetime) -> None:
        """Stage 2: the main lane wakes and reads the night's reflection +
        curates MEMORY.md (one run)."""
        self._sleep_stage = "wake-read-run"
        prompt = self._sleep_main_prompt()
        chat = self.query_one("#chat-log", ChatLog)
        chat.add_user_message(
            f"☾ Sleep cycle ({self._sleep_cron_expr}) stage 2: wake-read + curate"
        )
        self._reset_later_budget()
        self._is_running = True
        self.run_worker(self._run_sleep_stage_run(prompt, "compact"), exclusive=True)

    def _start_sleep_compaction(self, now: datetime) -> None:
        """Stage 3: the REM-like consolidation (the exact /compact path,
        ``cron_fill_skip`` mechanic included)."""
        from kon import config

        runtime = getattr(self, "_runtime", None)
        if (
            runtime is None
            or runtime.provider is None
            or runtime.session is None
            or not runtime.session.all_messages
        ):
            # Nothing to compact — the stage is consumed all the same.
            self._sleep_lam = None
            self._sleep_stage = "heartbeat"
            return
        threshold = config.compaction.cron_fill_skip
        if threshold > 0:
            from ..runtime import context_fill_percent

            fill = context_fill_percent(runtime)
            if fill <= threshold:
                self._announce_sleep(
                    f"☾ Sleep cycle stage 3 skipped: compaction fill {fill:.1f}% "
                    f"<= cron_fill_skip {threshold:g}%"
                )
                self._sleep_lam = None  # no boundary to bank the LAM into
                self._sleep_stage = "heartbeat"
                return
        self._sleep_stage = "compact-run"
        self._announce_sleep(f"☾ Sleep cycle stage 3: compaction ({self._sleep_cron_expr})")
        chat = self.query_one("#chat-log", ChatLog)
        chat.show_spinner_status("Compacting...")
        self._compacting = True
        self._publish_boundary_event("compaction_start", boundary="compact")
        self.run_worker(self._run_sleep_stage_compaction(), exclusive=True)

    async def _run_sleep_stage_compaction(self) -> None:
        chat = self.query_one("#chat-log", ChatLog)
        lam = getattr(self, "_sleep_lam", None)
        try:
            result = await self._runtime.compact_now(lam=lam)
            self._compacting = False
            chat.add_compaction_message(result.tokens_before)
            if lam and lam.strip():
                self._announce_sleep(
                    f"☾ Sleep cycle stage 3: curate prose banked as LAM "
                    f"({len(lam.strip()):,} chars) into the compaction boundary"
                )
            self._publish_boundary_event(
                "compaction_complete", boundary="compact", tokens_before=result.tokens_before
            )
        except Exception as e:
            self._compacting = False
            self._publish_boundary_event(
                "compaction_complete", boundary="compact", aborted=True, reason=str(e)
            )
            self._announce_sleep(f"⚠ Sleep cycle stage 3 failed: {e}", warning=True)
        finally:
            # The wake contract still fires after a failed consolidation —
            # morning comes regardless; we own the whole cycle. The held
            # LAM is banked (or dropped with a failed boundary) either way:
            # it must never leak into the next cycle — stage 2 recaptures.
            self._sleep_lam = None
            self._sleep_stage = "heartbeat"

    def _inject_sleep_heartbeat(self, now: datetime) -> None:
        """Stage 4: the HEARTBEAT.md wake contract — the morning read."""
        from .heartbeat import _HEARTBEAT_PROMPT_TEMPLATE

        result = find_heartbeat(self._cwd)
        if result is None:
            self._sleep_stage = None
            self._announce_sleep("☾ Sleep cycle complete (no HEARTBEAT.md wake contract found)")
            return
        path, content = result
        self._sleep_stage = "heartbeat-run"
        prompt = _HEARTBEAT_PROMPT_TEMPLATE.format(path=path, content=content)
        chat = self.query_one("#chat-log", ChatLog)
        chat.add_user_message(f"☾ Sleep cycle ({self._sleep_cron_expr}) stage 4: wake — ♥ {path}")
        self._reset_later_budget()
        self._is_running = True
        self.run_worker(self._run_sleep_stage_run(prompt, None), exclusive=True)

    async def _run_sleep_stage_run(self, prompt: str, next_stage: str | None) -> None:
        """One main-lane run inside the cycle; on completion the stage hand-off."""
        try:
            await self._run_agent(prompt)
        finally:
            if next_stage is None:
                self._sleep_stage = None
                self._announce_sleep("☾ Sleep cycle complete")
            else:
                # The curate run (stage 2) is done: hold its closing prose
                # as the LAM () for stage 3 to bank into the
                # compaction boundary (EOD_SUM + LAM).
                self._capture_sleep_lam()
                self._sleep_stage = next_stage

    def _capture_sleep_lam(self) -> None:
        """Hold the curate turn's closing prose as the LAM.

        Prose only — ``Session.last_assistant_prose`` walks past toolcall
        and reasoning blocks — held on the cycle until stage 3 lands it,
        labeled, in the compaction summary. A capture is best-effort: no
        prose found (or no session) means stage 3 compacts without a LAM,
        exactly the pre-LAM behavior.
        """
        self._sleep_lam = None
        runtime = getattr(self, "_runtime", None)
        session = getattr(runtime, "session", None)
        if session is None:
            return
        try:
            self._sleep_lam = session.last_assistant_prose()
        except Exception:
            self._sleep_lam = None

    def _fire_one_shot(self, job: CronJob) -> None:
        if job.agent:
            # Sub-agent one-shot: delivery IS the dispatch. The archive note
            # records the hand-off; retries (REQ + sub-agent busy) happen
            # inside the dispatched worker.
            self._dispatch_agent_job(job)
            self._archive_one_shot(job, "delivered")
            return

        if job.persona:
            # Persona one-shot: same dispatch-is-delivery semantics — the
            # persona has its own session shard and library, never this
            # agent's context.
            self._dispatch_persona_job(job)
            self._archive_one_shot(job, "delivered")
            return

        if not self._is_running:
            self._inject_cron_prompt(job)
            self._archive_one_shot(job, "delivered")
            return

        if not job.required:
            # One-shot semantics: busy + not REQ → skip, no retry. Archive
            # immediately so the entry never fires again.
            self._archive_one_shot(job, "skipped-busy")
            return

        # REQ + busy: same retry sequence as recurring jobs; archive once
        # resolved (delivered / queued / queue-full).
        self._schedule_cron_retry(
            job,
            attempts_remaining=_required_attempts(),
            on_resolve=lambda outcome: self._archive_one_shot(job, outcome),
        )

    def _archive_one_shot(self, job: CronJob, outcome: str) -> None:
        ok = archive_one_shot(job.source_path, job.raw_line, outcome, datetime.now())
        if not ok:
            # Keep the failure visible; the in-memory guard above prevents
            # re-firing for the rest of the session.
            try:
                chat = self.query_one("#chat-log", ChatLog)
                chat.add_info_message(
                    f"Could not archive one-shot cron entry in {job.source_path} "
                    f"(line {job.line_no}) — it will not re-fire this session.",
                    warning=True,
                )
            except Exception:
                pass

    def _fire_cron_job(self, job: CronJob) -> None:
        if job.agent:
            # Sub-agent jobs never touch this agent's run state: dispatch
            # regardless of busy/compacting — the sub-agent has its own
            # workspace, its own session and its own cross-process lock.
            self._dispatch_agent_job(job)
            return

        if job.persona:
            # Persona jobs dispatch the same way: in-process, own session
            # shard, own in-process/file lock — this agent's busy state is
            # irrelevant.
            self._dispatch_persona_job(job)
            return

        if not self._is_running and not self._compacting:
            self._inject_cron_prompt(job)
            return

        if self._compacting:
            # Don't enqueue or fire during compaction; the missed slot is
            # dropped per cron semantics (no catch-up). REQ jobs behave the
            # same — the alternative would be queueing into a state we're
            # actively reshaping.
            return

        if not self._is_running:
            return

        if not job.required:
            return

        # REQ + busy: start retry sequence
        self._schedule_cron_retry(job, attempts_remaining=_required_attempts())

    def _schedule_cron_retry(
        self,
        job: CronJob,
        attempts_remaining: int,
        on_resolve: Callable[[str], None] | None = None,
    ) -> None:
        # Cancel any prior retry timer for this job (defensive)
        prior = self._cron_retry_timers.pop(job.key, None)
        if prior is not None:
            prior.stop()

        def _resolve(outcome: str) -> None:
            if on_resolve is not None:
                on_resolve(outcome)

        def _retry() -> None:
            self._cron_retry_timers.pop(job.key, None)
            if self._persona_gate_active():
                # Wake-gate: the retry waits, open-ended-forward, without
                # spending an attempt — the persona dispatch in flight has
                # priority over the main lane.
                timer = self.app.set_timer(delay, _retry)
                self._cron_retry_timers[job.key] = timer
                return
            if not self._is_running:
                self._inject_cron_prompt(job)
                _resolve("delivered")
                return

            if attempts_remaining <= 1:
                # Exhausted: force-enqueue for the active run to drain next.
                if self._enqueue_cron_prompt(job):
                    _resolve("queued")
                else:
                    _resolve("queue-full")
                return

            self._schedule_cron_retry(job, attempts_remaining - 1, on_resolve)

        from kon import config

        delay = max(config.cron.required_retry_delay_seconds, 1.0)
        timer = self.app.set_timer(delay, _retry)
        self._cron_retry_timers[job.key] = timer

    def _inject_cron_prompt(self, job: CronJob) -> None:
        prompt = _build_cron_prompt(job)
        chat = self.query_one("#chat-log", ChatLog)
        chat.add_user_message(f"◷ Cron ({job.cron_expr}) {job.prompt}")
        # A cron job places the agent into a busy state — a message boundary
        # that refreshes the later.max_laters pulse budget.
        self._reset_later_budget()
        self._is_running = True
        self.run_worker(self._run_agent(prompt), exclusive=True)

    # ------------------------------------------------------------------
    # Sub-agent dispatch (Agent:<path> tag)
    # ------------------------------------------------------------------

    def _dispatch_agent_job(self, job: CronJob) -> None:
        """Hand the job to a sub-agent workspace instead of this agent.

        The sub-agent is a separate headless eva process running in the
        tagged workspace: it resumes that workspace's own session
        (its ``current.jsonl``), so the dispatched run never touches this
        agent's context or session. Runs as a NON-exclusive worker — a
        sub-agent dispatch is not a run of *this* agent and must not
        queue behind one.
        """
        from ..subagent import resolve_agent_dir

        agent_dir = resolve_agent_dir(job.agent, relative_to=job.source_path)
        self._announce_agent_dispatch(job, agent_dir)
        self.run_worker(self._run_agent_job(job, agent_dir), exclusive=False)

    def _announce_agent_dispatch(self, job: CronJob, agent_dir) -> None:
        try:
            chat = self.query_one("#chat-log", ChatLog)
            chat.add_info_message(f"◷ Cron ({job.cron_expr}) {job.prompt} → sub-agent {agent_dir}")
        except Exception:
            pass

    async def _run_agent_job(self, job: CronJob, agent_dir) -> None:
        """Await one sub-agent dispatch, retrying REQ jobs on lock contention."""
        import asyncio

        from kon import config

        from ..subagent import run_subagent_prompt

        prompt = _build_cron_prompt(job)
        attempts = config.cron.required_retry_attempts if job.required else 1
        delay = max(config.cron.required_retry_delay_seconds, 1.0)

        result = None
        for attempt in range(1, attempts + 1):
            result = await run_subagent_prompt(agent_dir, prompt)
            if not result.busy or attempt == attempts:
                break
            await asyncio.sleep(delay)

        assert result is not None
        self._report_agent_job_result(job, result)

    def _report_agent_job_result(self, job: CronJob, result) -> None:
        try:
            chat = self.query_one("#chat-log", ChatLog)
            if result.ok:
                chat.add_info_message(
                    f"◷ Sub-agent {result.agent_path} finished ({job.cron_expr}) exit 0"
                )
            elif result.busy:
                chat.add_info_message(
                    f"◷ Sub-agent {result.agent_path} was busy; job dropped ({job.cron_expr})",
                    warning=True,
                )
            else:
                detail = result.stderr_tail or f"exit {result.returncode}"
                chat.add_info_message(
                    f"◷ Sub-agent {result.agent_path} failed ({job.cron_expr}): {detail}",
                    warning=True,
                )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Persona dispatch (Persona:<name> tag)
    # ------------------------------------------------------------------

    def _dispatch_persona_job(self, job: CronJob, *, announce: bool = True) -> None:
        """Hand the job to a named persona delegate.

        The persona runs IN this process but is still not this agent: it has
        its own session shard, its own model route and its own lock, and its
        narrative lands in its library — the main context is untouched. Runs
        as a NON-exclusive worker, like a sub-agent dispatch.

        The dispatch OPENS the wake-gate for its whole pending window: while
        it runs, every main-lane ambient wake (heartbeat, scheduled
        compaction, plain cron jobs, the LATER pulse) defers — the window
        law. The gate closes when the run completes or gives up.
        """
        self._begin_persona_dispatch(job.key)
        if announce:
            self._announce_persona_dispatch(job)
        self.run_worker(self._run_persona_job(job), exclusive=False)

    def _announce_persona_dispatch(self, job: CronJob) -> None:
        try:
            chat = self.query_one("#chat-log", ChatLog)
            schedule = job.cron_expr if job.kind != "later" else "later"
            chat.add_info_message(f"◷ Cron ({schedule}) {job.prompt} → persona {job.persona}")
        except Exception:
            pass

    async def _run_persona_job(self, job: CronJob) -> None:
        """Await one persona dispatch, retrying REQ jobs while it is busy."""
        import asyncio

        from kon import config

        from ..persona import run_persona

        try:
            prompt = _build_cron_prompt(job)
            attempts = config.cron.required_retry_attempts if job.required else 1
            delay = max(config.cron.required_retry_delay_seconds, 1.0)

            result = None
            for attempt in range(1, attempts + 1):
                result = await run_persona(job.persona, prompt, cwd=self._cwd)
                if not result.busy or attempt == attempts:
                    break
                await asyncio.sleep(delay)

            assert result is not None
            self._report_persona_job_result(job, result)
        finally:
            # The gate opens when the dial completes or gives up — however
            # it ends (ok, busy-exhausted, failed, cancelled).
            self._end_persona_dispatch(job.key)

    def _report_persona_job_result(self, job: CronJob, result) -> None:
        if job.super_object == SUPER_OBJECT_SLEEP:
            # Stage 1 of the [SLEEP] cycle: file the outcome, then hand the
            # baton to stage 2 (the wake-read). A failed dial does not cancel
            # the wake contract — the cycle continues with a stale-reflection
            # note in the wake-read prompt.
            if result.ok:
                self._announce_sleep(
                    f"☾ Sleep cycle stage 1 done: persona {result.name} filed "
                    f"{result.library_entry or '(no narrative)'}"
                )
            else:
                self._sleep_persona_failed = True
                detail = (
                    result.error or "; ".join(result.notes[-2:]) or f"exit {result.returncode}"
                )
                self._announce_sleep(
                    f"⚠ Sleep cycle stage 1 FAILED (persona {result.name}): {detail} "
                    "— the wake contract still runs",
                    warning=True,
                )
            self._sleep_stage = "wake-read"
            return
        try:
            chat = self.query_one("#chat-log", ChatLog)
            schedule = job.cron_expr if job.kind != "later" else "later"
            if result.ok:
                where = result.library_entry or "(no narrative)"
                chat.add_info_message(f"◷ Persona {result.name} finished ({schedule}) → {where}")
            elif result.busy:
                chat.add_info_message(
                    f"◷ Persona {result.name} was busy; job dropped ({schedule})", warning=True
                )
            else:
                detail = (
                    result.error or "; ".join(result.notes[-2:]) or f"exit {result.returncode}"
                )
                chat.add_info_message(
                    f"◷ Persona {result.name} failed ({schedule}): {detail}", warning=True
                )
        except Exception:
            pass

    def _enqueue_cron_prompt(self, job: CronJob) -> bool:
        prompt = _build_cron_prompt(job)
        display = f"◷ Cron ({job.cron_expr}) {job.prompt} (queued)"
        if len(self._pending_queue) >= QueueDisplay.MAX_QUEUE:
            # Queue full: drop. Cron jobs are best-effort even when REQ —
            # the alternative is unbounded growth.
            return False
        self._pending_queue.append((display, prompt))
        # The enqueued cron becomes the run's next prompt — the same message
        # boundary as a direct injection, so the budget refreshes here too.
        self._reset_later_budget()
        self._update_queue_display()
        return True


def _required_attempts() -> int:
    from kon import config

    return config.cron.required_retry_attempts
