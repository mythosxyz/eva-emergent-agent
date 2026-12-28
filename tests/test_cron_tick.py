"""``eva cron tick`` — headless CRON.md dispatch without the Main TUI.

The tick is the fix for the dispatch SPOF: the TUI's CronMixin poll only
exists while the interactive body runs, so 03:00 ``Agent:`` reflections
silently never fired when it was down. These tests pin the tick's
semantics: discovery, seeding vs. firing, persistence across invocations,
one-shot archiving + guards, REQ retries, skip reasons, fail-closed state
handling and the tick lock.
"""

import asyncio
import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from kon.cli import build_parser
from kon.cron_tick import STATE_FILENAME, TICK_LOCK_ID, run_cron_tick
from kon.subagent import SubagentResult

# ---------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------


class _Dispatcher:
    """Recording async stand-in for ``run_subagent_prompt``."""

    def __init__(self, results: list[SubagentResult] | None = None):
        self.calls: list[tuple[Path, str]] = []
        self.results = results or []

    async def __call__(self, agent_dir, prompt, **kw):
        self.calls.append((Path(agent_dir), prompt))
        if self.results:
            return self._next_result()
        return SubagentResult(agent_path=str(agent_dir), returncode=0, stdout_tail="done")

    def _next_result(self):
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A workspace with a CRON.md and a reflecta sub-agent dir; cwd = tmp."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "reflecta").mkdir()
    return tmp_path


def _write_cron(workspace, text: str) -> Path:
    cron = workspace / "CRON.md"
    cron.write_text(text, encoding="utf-8")
    return cron


def _patch_dispatch(monkeypatch, dispatcher: _Dispatcher) -> _Dispatcher:
    monkeypatch.setattr("kon.cron_tick.run_subagent_prompt", dispatcher)
    return dispatcher


T0 = datetime(2026, 10, 1, 3, 30, 0)


def _tick(**kw):
    kw.setdefault("now", T0)
    return run_cron_tick(**kw)


def _read_state(workspace) -> dict:
    return json.loads((workspace / STATE_FILENAME).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------


def test_no_cron_file_is_an_error(workspace, capsys):
    assert _tick() == 1
    assert "no CRON.md" in capsys.readouterr().err


def test_discovers_cron_from_subdirectory(tmp_path, monkeypatch):
    _write_cron(tmp_path, "30 3 * * * reflect Agent:./reflecta\n")
    (tmp_path / "reflecta").mkdir()
    nested = tmp_path / "deep" / "deeper"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)
    dispatcher = _patch_dispatch(monkeypatch, _Dispatcher())
    assert _tick(cwd=str(tmp_path)) == 0  # first sighting: seeds only
    assert dispatcher.calls == []
    assert list(_read_state(tmp_path)["last_fired"])  # state lives next to CRON.md


# ---------------------------------------------------------------------
# Seeding vs. firing (recurring jobs)
# ---------------------------------------------------------------------


def test_first_tick_seeds_without_firing(workspace, monkeypatch, capsys):
    _write_cron(workspace, "30 3 * * * reflect Agent:./reflecta\n")
    dispatcher = _patch_dispatch(monkeypatch, _Dispatcher())

    assert _tick() == 0
    assert dispatcher.calls == []
    state = _read_state(workspace)
    assert list(state["last_fired"]) == ["30 3 * * *\nreflect\nagent ./reflecta"]
    assert "0 due" in capsys.readouterr().out


def test_due_job_fires_on_a_later_tick(workspace, monkeypatch, capsys):
    _write_cron(workspace, "30 3 * * * reflect Agent:./reflecta\n")
    dispatcher = _patch_dispatch(monkeypatch, _Dispatcher())
    _tick()  # seed

    night = T0 + timedelta(days=1, minutes=1)
    assert run_cron_tick(now=night) == 0
    assert len(dispatcher.calls) == 1
    agent_dir, prompt = dispatcher.calls[0]
    assert agent_dir == workspace / "reflecta"
    assert "<cron" in prompt and 'agent="./reflecta"' in prompt and "reflect" in prompt
    assert "rc=0" in capsys.readouterr().out


def test_fires_once_per_slot_not_once_per_tick(workspace, monkeypatch):
    _write_cron(workspace, "30 3 * * * reflect Agent:./reflecta\n")
    dispatcher = _patch_dispatch(monkeypatch, _Dispatcher())
    _tick()  # seed

    night = T0 + timedelta(days=1, minutes=1)
    assert run_cron_tick(now=night) == 0
    assert run_cron_tick(now=night + timedelta(minutes=3)) == 0
    assert run_cron_tick(now=night + timedelta(minutes=7)) == 0
    assert len(dispatcher.calls) == 1
    # next night fires again
    assert run_cron_tick(now=night + timedelta(days=1)) == 0
    assert len(dispatcher.calls) == 2


def test_slot_missed_while_down_fires_at_first_tick(workspace, monkeypatch):
    """The point of the tick: a due slot that passed while nothing ran is
    delivered late (once), not lost like the 10-02 no-starts."""
    _write_cron(workspace, "30 3 * * * reflect Agent:./reflecta\n")
    dispatcher = _patch_dispatch(monkeypatch, _Dispatcher())
    _tick()  # seed at 10-01 03:30

    # machine down at 10-02 03:30; first tick after boot is 09:00
    assert run_cron_tick(now=T0 + timedelta(days=1, hours=5, minutes=30)) == 0
    assert len(dispatcher.calls) == 1


def test_multiple_missed_slots_fire_once(workspace, monkeypatch):
    _write_cron(workspace, "0 * * * * hourly sweep Agent:./reflecta\n")
    dispatcher = _patch_dispatch(monkeypatch, _Dispatcher())
    _tick()  # seed at 03:30

    # five hourly slots elapsed while down: one catch-up fire, cron-style
    assert run_cron_tick(now=T0 + timedelta(hours=5)) == 0
    assert len(dispatcher.calls) == 1


def test_duplicate_lines_fire_once_per_batch(workspace, monkeypatch):
    _write_cron(
        workspace, "30 3 * * * reflect Agent:./reflecta\n30 3 * * * reflect Agent:./reflecta\n"
    )
    dispatcher = _patch_dispatch(monkeypatch, _Dispatcher())
    _tick()  # seed

    assert run_cron_tick(now=T0 + timedelta(days=1, minutes=1)) == 0
    assert len(dispatcher.calls) == 1


def test_corrupt_state_degrades_to_empty_and_reseeds(workspace, monkeypatch, capsys):
    _write_cron(workspace, "30 3 * * * reflect Agent:./reflecta\n")
    (workspace / STATE_FILENAME).write_text("{not json", encoding="utf-8")
    dispatcher = _patch_dispatch(monkeypatch, _Dispatcher())

    assert _tick() == 0
    assert dispatcher.calls == []
    assert "unreadable state" in capsys.readouterr().err
    assert list(_read_state(workspace)["last_fired"])


# ---------------------------------------------------------------------
# Dispatch semantics
# ---------------------------------------------------------------------


def test_req_job_retries_on_busy_then_fires(workspace, monkeypatch):
    _write_cron(workspace, "30 3 * * * reflect REQ Agent:./reflecta\n")
    results = [
        SubagentResult(
            agent_path="/x",
            returncode=2,
            stderr_tail="session s is already being run by another process (pid 9)",
        ),
        SubagentResult(agent_path="/x", returncode=0),
    ]
    dispatcher = _patch_dispatch(monkeypatch, _Dispatcher(results))
    sleeps: list[float] = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    _tick()  # seed
    dispatcher.calls.clear()

    assert run_cron_tick(now=T0 + timedelta(days=1, minutes=1)) == 0
    assert len(dispatcher.calls) == 2
    assert sleeps == [60.0]


def test_req_job_busy_exhausts_retries_and_fails(workspace, monkeypatch):
    from kon import get_config

    get_config()._parsed.cron.required_retry_attempts = 2
    _write_cron(workspace, "30 3 * * * reflect REQ Agent:./reflecta\n")
    busy = SubagentResult(
        agent_path="/x",
        returncode=2,
        stderr_tail="session s is already being run by another process (pid 9)",
    )
    dispatcher = _patch_dispatch(monkeypatch, _Dispatcher([busy, busy, busy, busy]))

    async def fake_sleep(delay):
        pass

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    _tick()
    dispatcher.calls.clear()

    assert run_cron_tick(now=T0 + timedelta(days=1, minutes=1)) == 1
    assert len(dispatcher.calls) == 2


def test_non_req_busy_drops_the_slot_without_failing(workspace, monkeypatch, capsys):
    """Busy non-REQ drop is cron semantics (the TUI does the same), not a
    tick failure — the audit block in .cron.log carries the rc."""
    _write_cron(workspace, "30 3 * * * reflect Agent:./reflecta\n")
    busy = SubagentResult(
        agent_path="/x",
        returncode=2,
        stderr_tail="session s is already being run by another process (pid 9)",
    )
    dispatcher = _patch_dispatch(monkeypatch, _Dispatcher([busy]))
    _tick()
    dispatcher.calls.clear()

    assert run_cron_tick(now=T0 + timedelta(days=1, minutes=1)) == 0
    assert len(dispatcher.calls) == 1
    assert "busy — dropped" in capsys.readouterr().out


def test_failed_child_sets_exit_code(workspace, monkeypatch, capsys):
    _write_cron(workspace, "30 3 * * * reflect Agent:./reflecta\n")
    dispatcher = _patch_dispatch(
        monkeypatch,
        _Dispatcher([SubagentResult(agent_path="/x", returncode=1, stderr_tail="boom")]),
    )
    _tick()
    dispatcher.calls.clear()

    assert run_cron_tick(now=T0 + timedelta(days=1, minutes=1)) == 1
    assert "rc=1" in capsys.readouterr().out


def test_missing_agent_workspace_fails_without_spawning(workspace, monkeypatch, capsys):
    """Real dispatch path: run_subagent_prompt refuses a missing dir (127)
    before any spawn — and the tick surfaces it."""
    from kon.subagent import run_subagent_prompt

    _write_cron(workspace, "30 3 * * * reflect Agent:./vanished\n")
    monkeypatch.setattr("kon.cron_tick.run_subagent_prompt", run_subagent_prompt)
    _tick()  # seed

    assert run_cron_tick(now=T0 + timedelta(days=1, minutes=1)) == 1
    assert "rc=127" in capsys.readouterr().out


def test_dispatch_report_carries_rc_and_agent(workspace, monkeypatch, capsys):
    _write_cron(workspace, "30 3 * * * reflect Agent:./reflecta\n")
    _patch_dispatch(monkeypatch, _Dispatcher())
    _tick()
    capsys.readouterr()

    assert run_cron_tick(now=T0 + timedelta(days=1, minutes=1)) == 0
    out = capsys.readouterr().out
    assert f'rc=0 agent={workspace / "reflecta"} cron="30 3 * * *"' in out


# ---------------------------------------------------------------------
# One-shots
# ---------------------------------------------------------------------


def test_oneshot_fires_archives_and_guards(workspace, monkeypatch):
    _write_cron(workspace, "2026-10-01-03-00-00 write the brief Agent:./reflecta\n")
    dispatcher = _patch_dispatch(monkeypatch, _Dispatcher())

    assert _tick() == 0
    assert len(dispatcher.calls) == 1
    content = (workspace / "CRON.md").read_text(encoding="utf-8")
    assert content.startswith("# 2026-10-01-03-00-00 write the brief Agent:./reflecta")
    assert "# (executed" in content and "delivered" in content
    assert list(_read_state(workspace)["fired_oneshots"])


@pytest.mark.skipif(
    os.getuid() == 0, reason="chmod 0444 cannot stop root: precondition needs a non-root CI seat"
)
def test_oneshot_guard_holds_when_archive_fails(workspace, monkeypatch):
    """Read-only CRON.md: dispatch happens, archive fails, the state-file
    guard must keep the next tick from re-firing the still-active line."""
    _write_cron(workspace, "2026-10-01-03-00-00 write the brief Agent:./reflecta\n")
    dispatcher = _patch_dispatch(monkeypatch, _Dispatcher())
    cron = workspace / "CRON.md"
    cron.chmod(0o444)
    try:
        assert _tick() == 0
        assert len(dispatcher.calls) == 1
        # line could not be commented out
        assert not cron.read_text(encoding="utf-8").startswith("#")
        assert list(_read_state(workspace)["fired_oneshots"])

        dispatcher.calls.clear()
        assert run_cron_tick(now=T0 + timedelta(minutes=5)) == 0
        assert dispatcher.calls == []  # the guard, not the (active) line, decides
    finally:
        cron.chmod(0o644)


def test_oneshot_in_the_future_is_untouched(workspace, monkeypatch):
    _write_cron(workspace, "2026-12-25-09-00-00 christmas brief Agent:./reflecta\n")
    dispatcher = _patch_dispatch(monkeypatch, _Dispatcher())

    assert _tick() == 0
    assert dispatcher.calls == []
    assert not (workspace / "CRON.md").read_text(encoding="utf-8").startswith("#")


def test_oneshot_whose_time_passed_while_down_fires_late(workspace, monkeypatch):
    _write_cron(workspace, "2026-10-01-03-00-00 overdue brief Agent:./reflecta\n")
    dispatcher = _patch_dispatch(monkeypatch, _Dispatcher())

    assert run_cron_tick(now=T0 + timedelta(hours=6)) == 0
    assert len(dispatcher.calls) == 1


# ---------------------------------------------------------------------
# Skips — the tick never silently ignores a job
# ---------------------------------------------------------------------


def test_local_persona_and_later_jobs_are_skipped_with_reasons(workspace, monkeypatch, capsys):
    _write_cron(
        workspace,
        "30 3 * * * local reflection\n"
        "30 4 * * * persona reflection Persona:innerself\n"
        "LATER tidy memory ONE Agent:./reflecta\n"
        "30 5 * * * lane reflection Agent:./reflecta\n",
    )
    dispatcher = _patch_dispatch(monkeypatch, _Dispatcher())

    assert _tick() == 0  # seeds the lane job (first sighting)
    dispatcher.calls.clear()
    assert run_cron_tick(now=T0 + timedelta(days=1, minutes=1)) == 0
    assert len(dispatcher.calls) == 1  # only the Agent: job
    out = capsys.readouterr().out
    assert "needs the interactive body" in out
    assert "later pulse" in out
    assert "1 due, 3 skipped" in out


# ---------------------------------------------------------------------
# State handling: fail closed, never double-fire
# ---------------------------------------------------------------------


@pytest.mark.skipif(
    os.getuid() == 0, reason="chmod 0444 cannot stop root: precondition needs a non-root CI seat"
)
def test_unwritable_state_refuses_to_dispatch(workspace, monkeypatch, capsys):
    _write_cron(workspace, "30 3 * * * reflect Agent:./reflecta\n")
    dispatcher = _patch_dispatch(monkeypatch, _Dispatcher())
    assert _tick() == 0  # seeds (and proves the state file was writable)
    os.chmod(workspace, 0o555)
    try:
        assert run_cron_tick(now=T0 + timedelta(days=1, minutes=1)) == 1
        assert dispatcher.calls == []  # refused before any dispatch
        assert "refusing to dispatch" in capsys.readouterr().err
    finally:
        os.chmod(workspace, 0o755)


def test_state_write_failure_mid_batch_stops_dispatching(workspace, monkeypatch, capsys):
    """Two due jobs; the state file becomes unwritable after the first
    dispatch — the second must not fire (its mark can't be committed)."""
    _write_cron(
        workspace, "30 3 * * * lane one Agent:./reflecta\n30 4 * * * lane two Agent:./reflecta\n"
    )
    dispatcher = _patch_dispatch(monkeypatch, _Dispatcher())
    _tick()  # seed
    dispatcher.calls.clear()

    state_file = workspace / STATE_FILENAME
    original_save = json.dumps  # noqa: F841

    real_read = state_file.read_text

    def kill_state_after_first():
        # make the state file unwritable once the first dispatch lands
        state_file.chmod(0o444)
        return real_read()

    calls = {"n": 0}
    real_write_text = Path.write_text

    def guarded_write_text(self, data, *a, **kw):
        if self.name == STATE_FILENAME + ".tmp":
            calls["n"] += 1
            if calls["n"] > 1:  # first save (pre-lock) ok, second (mid-batch) fails
                raise PermissionError(13, "simulated")
        return real_write_text(self, data, *a, **kw)

    monkeypatch.setattr(Path, "write_text", guarded_write_text)
    try:
        rc = run_cron_tick(now=T0 + timedelta(days=1, minutes=1))
        assert rc == 1
        assert len(dispatcher.calls) == 1  # first fired, second held back
        err = capsys.readouterr().err
        assert "could not write" in err or "cannot write" in err
    finally:
        monkeypatch.undo()
        state_file.chmod(0o644)


# ---------------------------------------------------------------------
# Tick lock — overlapping invocations never double-dispatch
# ---------------------------------------------------------------------


def test_second_tick_while_one_runs_exits_clean(workspace, monkeypatch, capsys):
    _write_cron(workspace, "30 3 * * * reflect Agent:./reflecta\n")
    dispatcher = _patch_dispatch(monkeypatch, _Dispatcher())
    _tick()  # seed

    # a live tick (our own pid) already holds the lock
    lock = workspace / f".{TICK_LOCK_ID}.lock"
    lock.write_text(f"{os.getpid()}\n", encoding="utf-8")
    try:
        assert run_cron_tick(now=T0 + timedelta(days=1, minutes=1)) == 0
        assert dispatcher.calls == []
        assert "another tick holds the lock" in capsys.readouterr().err
    finally:
        lock.unlink(missing_ok=True)


def test_stale_tick_lock_is_stolen(workspace, monkeypatch):
    _write_cron(workspace, "30 3 * * * reflect Agent:./reflecta\n")
    dispatcher = _patch_dispatch(monkeypatch, _Dispatcher())
    _tick()

    # a dead process left the lock behind
    lock = workspace / f".{TICK_LOCK_ID}.lock"
    lock.write_text("999999\n", encoding="utf-8")
    try:
        assert run_cron_tick(now=T0 + timedelta(days=1, minutes=1)) == 0
        assert len(dispatcher.calls) == 1
    finally:
        lock.unlink(missing_ok=True)


# ---------------------------------------------------------------------
# CLI surface
# ---------------------------------------------------------------------


def test_cli_parses_cron_tick():
    args = build_parser().parse_args(["cron", "tick"])
    assert args.subcommand == "cron"
    assert args.cron_action == "tick"
    assert args.dir is None


def test_cli_parses_cron_tick_dir():
    args = build_parser().parse_args(["cron", "tick", "--dir", "/srv/relay"])
    assert args.subcommand == "cron"
    assert args.dir == "/srv/relay"


# ---------------------------------------------------------------------
# Persistence across invocations (the clock survives between ticks)
# ---------------------------------------------------------------------


def test_state_survives_across_process_style_invocations(workspace, monkeypatch):
    """Each run_cron_tick call models a fresh process: the seed from the
    first invocation must carry the due-detection of the third."""
    _write_cron(workspace, "*/10 * * * * sweep Agent:./reflecta\n")
    dispatcher = _patch_dispatch(monkeypatch, _Dispatcher())

    assert _tick() == 0  # seed 03:30
    assert run_cron_tick(now=T0 + timedelta(minutes=5)) == 0  # not due yet
    assert run_cron_tick(now=T0 + timedelta(minutes=11)) == 0  # due
    assert run_cron_tick(now=T0 + timedelta(minutes=17)) == 0  # consumed
    assert len(dispatcher.calls) == 1
