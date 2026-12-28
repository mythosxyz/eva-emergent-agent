"""Tests for the SLEEP-CYCLE system: the runtime wake-gate (the
window law), the CRON.md timer promotion (HEARTBEAT / COMPACTION / SLEEP
super-objects + the QUIET-HOURS directive), and the [SLEEP] cycle state
machine.
"""

import asyncio
import time as time_mod
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any

from kon import get_config
from kon.context.cron import (
    CronJob,
    ParsedCronFile,
    QuietWindow,
    parse_cron_content,
    parse_quiet_hours_line,
    parse_quiet_windows,
    quiet_window_active,
)
from kon.ui.cron import CronMixin
from kon.ui.heartbeat import HeartbeatMixin

# ---------------------------------------------------------------------
# Parser: super-objects + QUIET-HOURS
# ---------------------------------------------------------------------


def test_super_object_lines_parse_with_marker():
    jobs = parse_cron_content(
        "0 3 * * * HEARTBEAT\n30 3 * * * COMPACTION\n0 21 * * * SLEEP\n", "/tmp/CRON.md"
    )
    assert [job.super_object for job in jobs] == ["HEARTBEAT", "COMPACTION", "SLEEP"]
    assert all(job.kind == "cron" for job in jobs)
    assert all(not job.agent and not job.persona for job in jobs)


def test_super_object_keywords_are_case_sensitive():
    jobs = parse_cron_content("0 3 * * * heartbeat\n0 4 * * * Sleep\n", "/tmp/CRON.md")
    assert all(job.super_object == "" for job in jobs)


def test_super_object_with_route_tag_is_a_normal_job():
    jobs = parse_cron_content("0 3 * * * HEARTBEAT Persona:reflection\n", "/tmp/CRON.md")
    assert len(jobs) == 1
    assert jobs[0].super_object == "", "a routed line is never a super-object"
    assert jobs[0].persona == "reflection"
    assert jobs[0].prompt == "HEARTBEAT"


def test_super_object_lines_never_reach_the_headless_tick_reason():
    from kon.cron_tick import _select_jobs

    job = parse_cron_content("0 3 * * * SLEEP\n", "/tmp/CRON.md")[0]
    state = {"last_fired": {}, "fired_oneshots": {}}
    due, skipped = _select_jobs([job], state, datetime.now())
    assert due == []
    assert any("interactive scheduler" in reason for _, reason in skipped)


def test_quiet_hours_directive_parses():
    windows = parse_quiet_windows(
        "QUIET-HOURS 23:00-06:30\n"
        "LATER something\n"
        "# QUIET-HOURS 01:00-02:00 (commented — ignored)\n"
        "QUIET-HOURS 9:05-11:00\n"
    )
    assert windows == [
        QuietWindow(start=time(23, 0), end=time(6, 30)),
        QuietWindow(start=time(9, 5), end=time(11, 0)),
    ]


def test_quiet_hours_tolerates_a_trailing_seat_comment():
    # a seat's adopt line carried a trailing # annotation for weeks while
    # the strict regex silently ignored the whole directive — a trailing
    # seat comment is part of the human-edited file's grammar.
    windows = parse_quiet_windows(
        "QUIET-HOURS 00:30-08:00   # a seat adopt: LATER pulse night-quiet (freeze semantics)\n"
    )
    assert windows == [QuietWindow(start=time(0, 30), end=time(8, 0))]


def test_quiet_hours_invalid_lines_ignored():
    assert parse_quiet_windows("QUIET-HOURS 25:00-06:30\nQUIET-HOURS nonsense\n") == []


def test_quiet_window_active_wrap_and_straight():
    wrap = QuietWindow(start=time(23, 0), end=time(6, 30))
    straight = QuietWindow(start=time(9, 0), end=time(17, 0))
    assert quiet_window_active(wrap, datetime(2026, 10, 14, 23, 30))
    assert quiet_window_active(wrap, datetime(2026, 10, 14, 3, 0))
    assert not quiet_window_active(wrap, datetime(2026, 10, 14, 12, 0))
    assert quiet_window_active(straight, datetime(2026, 10, 14, 12, 0))
    assert not quiet_window_active(straight, datetime(2026, 10, 14, 3, 0))


def test_quiet_hours_line_exact_match_required():
    assert parse_quiet_hours_line("QUIET-HOURS 23:00-06:30") is not None
    assert parse_quiet_hours_line("QUIET-HOURS  23:00 - 06:30") is None
    assert parse_quiet_hours_line("LATER QUIET-HOURS 23:00-06:30") is None


# ---------------------------------------------------------------------
# Wake-gate harness
# ---------------------------------------------------------------------


class _FakeApp:
    def __init__(self):
        self.timers_started: list[tuple[float, object]] = []

    def set_timer(self, delay, callback):
        self.timers_started.append((delay, callback))

        class _T:
            def stop(self):
                pass

        return _T()

    def set_interval(self, interval, callback):  # pragma: no cover
        class _T:
            def stop(self):
                pass

        return _T()


class _FakeChat:
    def __init__(self):
        self.infos: list[str] = []
        self.users: list[str] = []

    def add_info_message(self, text, **kw):
        self.infos.append(text)

    def add_user_message(self, text, **kw):
        self.users.append(text)

    def show_spinner_status(self, text):
        pass

    def add_compaction_message(self, tokens):  # pragma: no cover
        pass


class _RecordedCoroutine:
    def __init__(self, prompt):
        self.prompt = prompt

    def __await__(self):
        if False:
            yield  # pragma: no cover
        return self.prompt


class _GateHarness(HeartbeatMixin, CronMixin):
    """HeartbeatMixin + CronMixin harness (the app composes both)."""

    def __init__(self, is_running: bool = False, cwd: str = "/tmp"):
        self._is_running = is_running
        self._compacting = False
        self._cwd = cwd
        self._pending_queue = []
        self.app = _FakeApp()
        self.chat = _FakeChat()
        self._cron_poll_timer = None
        self._cron_last_fired: dict[str, datetime] = {}
        self._cron_retry_timers: dict[str, Any] = {}
        self._config_cron_last_fired: dict[str, datetime] = {}
        self._sleep_stage: str | None = None
        self._sleep_persona = ""
        self._sleep_persona_failed = False
        self._sleep_cron_expr = ""
        self._cron_uniqueness_warned = False
        self.injected_prompts: list[str] = []
        self.run_worker_calls: list[Any] = []
        self.heartbeat_fired = 0

    def query_one(self, selector, widget_type=None):
        return self.chat

    def run_worker(self, coro, exclusive=False):
        self.run_worker_calls.append(coro)

    async def _run_agent(self, prompt):
        self.injected_prompts.append(prompt)
        # The real _run_agent clears the busy flag when the run ends.
        self._is_running = False
        return prompt

    def _reset_later_budget(self):
        pass

    def _update_queue_display(self):
        pass

    def _publish_boundary_event(self, event, **extra):
        return 0


def _drain(h) -> None:
    """Run all captured worker coroutines (the app would execute them)."""
    loop = asyncio.new_event_loop()
    try:
        while h.run_worker_calls:
            loop.run_until_complete(h.run_worker_calls.pop(0))
    finally:
        loop.close()


def _job(expr="* * * * *", prompt="hello", **kw):
    return CronJob(
        cron_expr=expr,
        prompt=prompt,
        required=kw.get("required", False),
        line_no=1,
        source_path="/tmp/CRON.md",
        key=f"{expr}\n{prompt}",
        super_object=kw.get("super_object", ""),
    )


# ---------------------------------------------------------------------
# The wake-gate: main-lane wakes defer while a persona dispatch is pending
# ---------------------------------------------------------------------


def test_gate_opens_and_closes_with_persona_dispatches():
    h = _GateHarness()
    assert not h._persona_gate_active()
    h._begin_persona_dispatch("k1")
    assert h._persona_gate_active()
    h._begin_persona_dispatch("k2")
    h._end_persona_dispatch("k1")
    assert h._persona_gate_active(), "one dial still pending"
    h._end_persona_dispatch("k2")
    assert not h._persona_gate_active()


def test_gate_survives_dispatch_exception():
    h = _GateHarness()
    h._begin_persona_dispatch("k")
    try:
        raise RuntimeError("dial died")
    except RuntimeError:
        h._end_persona_dispatch("k")
    assert not h._persona_gate_active()


def test_gated_heartbeat_cron_slot_defers_then_fires(tmp_path, monkeypatch):
    (tmp_path / "HEARTBEAT.md").write_text("- do the thing\n")
    h = _GateHarness(cwd=str(tmp_path))
    h._begin_persona_dispatch("dial")

    assert h._fire_heartbeat_from_cron() is False, "gated: slot defers"
    assert h.injected_prompts == []

    h._end_persona_dispatch("dial")
    assert h._fire_heartbeat_from_cron() is True, "gate open: heartbeat fires"
    _drain(h)
    assert len(h.injected_prompts) == 1
    assert "do the thing" in h.injected_prompts[0]


def test_gated_heartbeat_interval_tick_skips(tmp_path):
    (tmp_path / "HEARTBEAT.md").write_text("- do the thing\n")
    h = _GateHarness(cwd=str(tmp_path))
    h._begin_persona_dispatch("dial")
    h._fire_heartbeat_idle()
    assert h.injected_prompts == []
    h._end_persona_dispatch("dial")
    h._fire_heartbeat_idle()
    _drain(h)
    assert len(h.injected_prompts) == 1


def test_gated_scheduled_compaction_defers(monkeypatch):
    h = _GateHarness()
    h._begin_persona_dispatch("dial")
    assert h._fire_cron_compaction() is False, "gated: compaction defers"
    h._end_persona_dispatch("dial")
    # No runtime / no conversation: consumed with nothing to do.
    assert h._fire_cron_compaction() is True


def test_gated_main_lane_cron_job_stays_due():
    h = _GateHarness()
    job = _job()
    baseline = datetime(2026, 10, 14, 2, 0)
    h._cron_last_fired[job.key] = baseline
    now = baseline + timedelta(seconds=90)
    h._begin_persona_dispatch("dial")

    h._evaluate_job(job, now)

    assert h.injected_prompts == []
    assert h._cron_last_fired[job.key] == baseline, "slot NOT consumed — deferred"

    h._end_persona_dispatch("dial")
    h._evaluate_job(job, now)
    _drain(h)
    assert len(h.injected_prompts) == 1
    assert h._cron_last_fired[job.key] == now


def test_gated_one_shot_stays_unarchived(tmp_path):
    from kon.context.cron import parse_cron_content

    line = "2026-08-25-18-00-00 Remind the operator REQ\n"
    path = tmp_path / "CRON.md"
    path.write_text(line)
    job = parse_cron_content(line, str(path))[0]
    h = _GateHarness(cwd=str(tmp_path))
    h._begin_persona_dispatch("dial")

    h._evaluate_one_shot(job, datetime(2026, 8, 25, 19, 0))

    assert job.key not in h._cron_last_fired, "one-shot decision deferred"
    assert line in path.read_text(), "entry stays active while gated"


def test_gated_req_retry_waits_without_spending_attempts(monkeypatch):
    from kon.context.cron import parse_cron_content

    cfg = get_config()
    monkeypatch.setattr(cfg.cron, "required_retry_attempts", 3)
    monkeypatch.setattr(cfg.cron, "required_retry_delay_seconds", 5.0)

    job = parse_cron_content("* * * * * hello REQ\n", "/tmp/CRON.md")[0]
    h = _GateHarness(is_running=True)
    h._begin_persona_dispatch("dial")

    h._schedule_cron_retry(job, attempts_remaining=3)

    # The retry timer is armed; firing the callback while gated re-arms it
    # WITHOUT spending an attempt.
    _delay, callback = h.app.timers_started[0]
    callback()
    assert len(h.app.timers_started) == 2, "re-armed"

    h._end_persona_dispatch("dial")
    h._is_running = False
    callback()
    _drain(h)
    assert h.injected_prompts, "delivered once the gate opened"


def test_persona_dispatch_job_holds_gate_for_whole_window(monkeypatch):
    h = _GateHarness()
    job = parse_cron_content("0 3 * * * reflect Persona:reflection\n", "/tmp/CRON.md")[0]
    released = []

    real_end = h._end_persona_dispatch

    def _spy_end(key):
        real_end(key)
        released.append(key)

    monkeypatch.setattr(h, "_end_persona_dispatch", _spy_end)

    # Fake the persona worker: completes (report included) only after we say so.
    class _FakePersonaRun:
        def __await__(self):
            if False:
                yield  # pragma: no cover
            return None

    calls: list[Any] = []

    def _fake_run_persona_job(inner_job):
        calls.append(inner_job)
        return _FakePersonaRun()

    monkeypatch.setattr(h, "_run_persona_job", _fake_run_persona_job)
    h._dispatch_persona_job(job)

    assert h._persona_gate_active(), "gate held during the pending window"
    assert calls and calls[0].persona == "reflection"

    # The worker completes: the report + the finally-block close the gate.
    from kon.persona import PersonaResult

    h._report_persona_job_result(
        job, PersonaResult(name="reflection", returncode=0, library_entry="/x.md")
    )
    h._end_persona_dispatch(job.key)
    assert not h._persona_gate_active()
    assert released == [job.key]


# ---------------------------------------------------------------------
# Timer promotion: HEARTBEAT / COMPACTION super-objects
# ---------------------------------------------------------------------


def _seed(h: _GateHarness, job: CronJob, baseline: datetime) -> datetime:
    h._cron_last_fired[job.key] = baseline
    return baseline + timedelta(seconds=90)


def test_heartbeat_super_object_fires_the_wake_contract(tmp_path):
    (tmp_path / "HEARTBEAT.md").write_text("- morning sweep\n")
    h = _GateHarness(cwd=str(tmp_path))
    job = _job(expr="30 3 * * *", prompt="HEARTBEAT", super_object="HEARTBEAT")
    now = _seed(h, job, datetime(2026, 10, 14, 3, 29))

    h._evaluate_job(job, now)

    assert h._cron_last_fired[job.key] == now, "slot consumed"
    _drain(h)
    assert len(h.injected_prompts) == 1, "the heartbeat fired from the CRON.md line"
    assert "morning sweep" in h.injected_prompts[0]


def test_heartbeat_super_object_defers_while_busy_and_gated(tmp_path):
    (tmp_path / "HEARTBEAT.md").write_text("- morning sweep\n")
    h = _GateHarness(cwd=str(tmp_path), is_running=True)
    job = _job(expr="30 3 * * *", prompt="HEARTBEAT", super_object="HEARTBEAT")
    baseline = datetime(2026, 10, 14, 3, 29)
    h._cron_last_fired[job.key] = baseline
    now = baseline + timedelta(seconds=90)

    h._evaluate_job(job, now)
    assert h._cron_last_fired[job.key] == baseline, "busy: slot stays due"

    h._is_running = False
    h._begin_persona_dispatch("dial")
    h._evaluate_job(job, now)
    assert h._cron_last_fired[job.key] == baseline, "gated: slot stays due"

    h._end_persona_dispatch("dial")
    h._evaluate_job(job, now)
    assert h._cron_last_fired[job.key] == now, "taken at the first idle, ungated poll"


def test_compaction_super_object_consumes_via_compaction_machinery():
    h = _GateHarness()
    job = _job(expr="0 3 * * *", prompt="COMPACTION", super_object="COMPACTION")
    now = _seed(h, job, datetime(2026, 10, 14, 2, 59))

    h._evaluate_job(job, now)

    assert h._cron_last_fired[job.key] == now, "consumed (no runtime: nothing to compact)"
    assert h.run_worker_calls == [], "no compaction worker without a conversation"


def test_sleep_line_without_enabled_config_announces_and_consumes():
    h = _GateHarness()
    job = _job(expr="0 3 * * *", prompt="SLEEP", super_object="SLEEP")
    now = _seed(h, job, datetime(2026, 10, 14, 2, 59))

    h._evaluate_job(job, now)

    assert h._cron_last_fired[job.key] == now
    assert any("[sleep] enabled = false" in m for m in h.chat.infos), h.chat.infos


def test_wake_family_uniqueness_warning_fires_once(monkeypatch):
    h = _GateHarness()
    parsed = ParsedCronFile(
        path="/tmp/CRON.md", jobs=[_job(prompt="HEARTBEAT", super_object="HEARTBEAT")]
    )
    cfg = get_config()
    from kon.config import HeartbeatConfig

    monkeypatch.setattr(cfg._parsed, "heartbeat", HeartbeatConfig(enabled=True, cron="30 3 * * *"))
    h._warn_wake_family_duplicates(parsed)
    h._warn_wake_family_duplicates(parsed)

    dupes = [m for m in h.chat.infos if "wake-family duplication" in m]
    assert len(dupes) == 1, h.chat.infos


# ---------------------------------------------------------------------
# The [SLEEP] cycle
# ---------------------------------------------------------------------


def _sleep_config(monkeypatch, **kw):
    """Patch the [sleep] section through the parsed pydantic model."""
    from kon.config import SleepConfig

    cfg = get_config()
    monkeypatch.setattr(cfg._parsed, "sleep", SleepConfig(**kw))


def _persona_declared(monkeypatch, **persona_kw):
    from kon.config import PersonaConfig

    cfg = get_config()
    monkeypatch.setattr(
        cfg._parsed, "personas", {"reflection": PersonaConfig(prompt="be honest", **persona_kw)}
    )


def test_sleep_cycle_stage1_dispatches_persona_and_holds_gate(monkeypatch):
    _sleep_config(monkeypatch, enabled=True, persona="reflection")
    _persona_declared(monkeypatch)
    h = _GateHarness()
    job = _job(expr="0 3 * * *", prompt="SLEEP", super_object="SLEEP")
    _seed(h, job, datetime(2026, 10, 14, 2, 59))

    dispatched: list[CronJob] = []

    def _fake_dispatch(inner, *, announce=True):
        dispatched.append(inner)

    monkeypatch.setattr(h, "_dispatch_persona_job", _fake_dispatch)
    assert h._fire_sleep_cycle(job) is True
    assert h._sleep_stage == "persona"
    assert len(dispatched) == 1
    inner = dispatched[0]
    assert inner.persona == "reflection"
    assert inner.super_object == "SLEEP"
    assert inner.prompt.strip(), "the persona gets the stage prompt from [sleep]"


def test_sleep_cycle_defers_while_busy_or_another_cycle_in_flight(monkeypatch):
    _sleep_config(monkeypatch, enabled=True, persona="reflection")
    _persona_declared(monkeypatch)
    h = _GateHarness(is_running=True)
    job = _job(expr="0 3 * * *", prompt="SLEEP", super_object="SLEEP")
    baseline = datetime(2026, 10, 14, 2, 59)
    h._cron_last_fired[job.key] = baseline

    assert h._fire_sleep_cycle(job) is False, "busy main lane: defer"
    assert h._sleep_stage is None
    assert h._cron_last_fired[job.key] == baseline, "slot stays due"

    h._is_running = False
    h._sleep_stage = "compact"  # a cycle already in flight
    assert h._fire_sleep_cycle(job) is False, "one cycle at a time"


def test_sleep_cycle_aborts_loudly_on_unknown_persona(monkeypatch):
    _sleep_config(monkeypatch, enabled=True, persona="reflection")
    cfg = get_config()
    monkeypatch.setattr(cfg._parsed, "personas", {})
    h = _GateHarness()
    job = _job(expr="0 3 * * *", prompt="SLEEP", super_object="SLEEP")
    _seed(h, job, datetime(2026, 10, 14, 2, 59))

    assert h._fire_sleep_cycle(job) is True, "config mistake consumed, not spun on"
    assert h._sleep_stage is None
    assert any("not a declared" in m for m in h.chat.infos)


def test_sleep_stage1_report_advances_to_wake_read_on_success():
    h = _GateHarness()
    h._sleep_stage = "persona"
    h._sleep_persona = "reflection"
    h._sleep_persona_failed = False
    job = _job(expr="0 3 * * *", prompt="SLEEP", super_object="SLEEP")

    from kon.persona import PersonaResult

    h._report_persona_job_result(
        job, PersonaResult(name="reflection", returncode=0, library_entry="/lib/x.md")
    )

    assert h._sleep_stage == "wake-read"
    assert not h._sleep_persona_failed


def test_sleep_stage1_failure_keeps_the_wake_contract():
    h = _GateHarness()
    h._sleep_stage = "persona"
    h._sleep_persona = "reflection"
    h._sleep_persona_failed = False
    job = _job(expr="0 3 * * *", prompt="SLEEP", super_object="SLEEP")

    from kon.persona import PersonaResult

    h._report_persona_job_result(
        job, PersonaResult(name="reflection", returncode=1, error="provider 500")
    )

    assert h._sleep_stage == "wake-read", "a failed dial does not cancel the wake"
    assert h._sleep_persona_failed


def test_sleep_wake_read_injects_when_idle(tmp_path, monkeypatch):
    _persona_declared(monkeypatch, library="Library/Reflection")
    h = _GateHarness(cwd=str(tmp_path))
    h._sleep_stage = "wake-read"
    h._sleep_persona = "reflection"
    h._sleep_persona_failed = True
    h._sleep_cron_expr = "0 3 * * *"

    h._advance_sleep_cycle(datetime.now())

    assert h._sleep_stage == "wake-read-run"
    assert len(h.run_worker_calls) == 1

    # The run completes -> the cycle moves to the compaction stage.
    worker = h.run_worker_calls[0]
    asyncio.get_event_loop_policy().new_event_loop().run_until_complete(worker)
    assert h._sleep_stage == "compact"
    assert len(h.injected_prompts) == 1
    prompt = h.injected_prompts[0]
    assert "{persona}" not in prompt and "{library}" not in prompt
    assert "{stale_note}" not in prompt
    assert "FAILED" in prompt, "the stale-reflection note rides along"


def test_sleep_wake_read_waits_for_gate_and_idle():
    h = _GateHarness(is_running=True)
    h._sleep_stage = "wake-read"
    h._advance_sleep_cycle(datetime.now())
    assert h._sleep_stage == "wake-read", "waits for the main lane"


def test_sleep_compaction_stage_fill_skip_consumes_to_heartbeat(monkeypatch):
    h = _GateHarness()

    class _FakeRuntime:
        provider = object()
        session = type("S", (), {"all_messages": [object()]})()

    monkeypatch.setattr(h, "_runtime", _FakeRuntime(), raising=False)
    import kon.runtime as rt_mod

    monkeypatch.setattr(rt_mod, "context_fill_percent", lambda runtime: 5.0)
    cfg = get_config()
    monkeypatch.setattr(cfg.compaction, "cron_fill_skip", 10.0)

    h._sleep_stage = "compact"
    h._sleep_cron_expr = "0 3 * * *"
    h._advance_sleep_cycle(datetime.now())

    assert h._sleep_stage == "heartbeat", "nearly-empty window: boundary skipped"
    assert h.run_worker_calls == []
    assert any("cron_fill_skip" in m for m in h.chat.infos)


def test_sleep_compaction_stage_runs_worker_and_advances(monkeypatch):
    h = _GateHarness()
    recorded: dict[str, Any] = {}

    class _FakeRuntime:
        provider = object()
        session = type("S", (), {"all_messages": [object()]})()

        async def compact_now(self, lam=None):
            recorded["lam"] = lam

            class _R:
                tokens_before = 1234

            return _R()

    monkeypatch.setattr(h, "_runtime", _FakeRuntime(), raising=False)
    import kon.runtime as rt_mod

    monkeypatch.setattr(rt_mod, "context_fill_percent", lambda runtime: 50.0)
    cfg = get_config()
    monkeypatch.setattr(cfg.compaction, "cron_fill_skip", 10.0)

    h._sleep_stage = "compact"
    h._advance_sleep_cycle(datetime.now())

    assert h._sleep_stage == "compact-run"
    assert h._compacting is True
    assert len(h.run_worker_calls) == 1

    # The worker body: completion clears the flag and advances the stage.
    worker = h.run_worker_calls[0]
    asyncio.get_event_loop_policy().new_event_loop().run_until_complete(worker)
    assert h._compacting is False
    assert h._sleep_stage == "heartbeat"
    assert recorded["lam"] is None, "no stage-2 capture in this test: LAM is None"
    assert h._sleep_lam is None, "the held LAM is cleared after the boundary"


def test_sleep_heartbeat_stage_fires_the_wake_contract(tmp_path):
    (tmp_path / "HEARTBEAT.md").write_text("- the wake contract\n")
    h = _GateHarness(cwd=str(tmp_path))
    h._sleep_stage = "heartbeat"
    h._sleep_cron_expr = "0 3 * * *"

    h._advance_sleep_cycle(datetime.now())

    assert h._sleep_stage == "heartbeat-run"
    assert len(h.run_worker_calls) == 1

    # Run completes: the cycle is done.
    worker = h.run_worker_calls[0]
    asyncio.get_event_loop_policy().new_event_loop().run_until_complete(worker)
    assert h._sleep_stage is None
    assert len(h.injected_prompts) == 1
    assert "the wake contract" in h.injected_prompts[0]


def test_sleep_heartbeat_stage_without_file_completes(tmp_path):
    h = _GateHarness(cwd=str(tmp_path))
    h._sleep_stage = "heartbeat"
    h._advance_sleep_cycle(datetime.now())
    assert h._sleep_stage is None
    assert any("no HEARTBEAT.md" in m for m in h.chat.infos)


def test_sleep_cycle_end_to_end_staging(monkeypatch, tmp_path):
    """Stage order: persona -> wake-read -> compact -> heartbeat -> done."""
    (tmp_path / "HEARTBEAT.md").write_text("- wake\n")
    _sleep_config(monkeypatch, enabled=True, persona="reflection")
    _persona_declared(monkeypatch)
    h = _GateHarness(cwd=str(tmp_path))
    job = _job(expr="0 3 * * *", prompt="SLEEP", super_object="SLEEP")
    now = _seed(h, job, datetime(2026, 10, 14, 2, 59))

    dispatched: list[CronJob] = []
    monkeypatch.setattr(
        h, "_dispatch_persona_job", lambda inner, *, announce=True: dispatched.append(inner)
    )

    # Stage 1: the dial.
    h._evaluate_job(job, now)
    assert h._sleep_stage == "persona"
    assert h._cron_last_fired[job.key] == now

    # The dial completes -> wake-read.
    from kon.persona import PersonaResult

    h._report_persona_job_result(
        job, PersonaResult(name="reflection", returncode=0, library_entry="/lib/x.md")
    )
    assert h._sleep_stage == "wake-read"

    # Idle poll -> wake-read run injected -> compact stage on completion.
    h._advance_sleep_cycle(now)
    assert h._sleep_stage == "wake-read-run"
    worker = h.run_worker_calls[0]
    asyncio.get_event_loop_policy().new_event_loop().run_until_complete(worker)
    assert h._sleep_stage == "compact"

    # No runtime -> compaction consumed straight to heartbeat.
    h._advance_sleep_cycle(now)
    assert h._sleep_stage == "heartbeat"

    # Idle poll -> wake contract -> done.
    h._advance_sleep_cycle(now)
    assert h._sleep_stage == "heartbeat-run"
    worker = h.run_worker_calls[-1]
    asyncio.get_event_loop_policy().new_event_loop().run_until_complete(worker)
    assert h._sleep_stage is None

    # Two main-lane prompts total: wake-read + heartbeat (stage 1 is a persona run).
    assert len(h.injected_prompts) == 2
    assert any("wake-read" in u for u in h.chat.users)


# ---------------------------------------------------------------------
# QUIET-HOURS x the LATER pulse
# ---------------------------------------------------------------------


class _LaterHarnessBase:
    """A LaterMixin composite with app deps faked, idle since forever."""

    run_worker_calls: list[Any]
    injected_prompts: list[str]

    def __init__(self, cwd: str):
        self._is_running = False
        self._compacting = False
        self._cwd = cwd
        self._later_timer = None
        self._later_last_activity = time_mod.monotonic() - 10_000.0
        self._later_resolved: set[str] = set()
        self._later_pulses_fired = 0
        self.run_worker_calls = []
        self.injected_prompts = []

    def query_one(self, selector, widget_type=None):
        return _FakeChat()

    def run_worker(self, coro, exclusive=False):
        self.run_worker_calls.append(coro)

    async def _run_agent(self, prompt):
        self.injected_prompts.append(prompt)
        self._is_running = False
        return prompt


def _later_mixin(tmp_path: Path) -> Any:
    from kon.ui.later import LaterMixin

    class _Harness(_LaterHarnessBase, LaterMixin):
        pass

    return _Harness(str(tmp_path))


def test_later_pulse_frozen_inside_quiet_hours(tmp_path, monkeypatch):
    (tmp_path / "CRON.md").write_text("QUIET-HOURS 23:00-06:30\nLATER Check github stats\n")
    h = _later_mixin(tmp_path)

    class _Night:
        @classmethod
        def now(cls):
            return datetime(2026, 10, 15, 3, 0)  # inside 23:00-06:30

    class _Noon:
        @classmethod
        def now(cls):
            return datetime(2026, 10, 14, 12, 0)  # outside the window

    # Freeze: pulse long due but suppressed — and the idle clock must NOT
    # reset (open-ended-forward: the pulse fires after the window ends).
    monkeypatch.setattr("kon.ui.later.datetime", _Night)
    clock_before = h._later_last_activity
    h._poll_later()
    assert h.run_worker_calls == []
    assert h._later_last_activity == clock_before, "frozen, not reset"

    # Outside the window (noon): the pulse fires.
    monkeypatch.setattr("kon.ui.later.datetime", _Noon)
    h._poll_later()
    assert h.run_worker_calls, "pulse fires outside the quiet window"


def test_later_pulse_frozen_while_persona_gate_held(tmp_path):
    (tmp_path / "CRON.md").write_text("LATER Check github stats\n")
    h = _later_mixin(tmp_path)
    h._begin_persona_dispatch("dial")

    clock_before = h._later_last_activity
    h._poll_later()

    assert h.run_worker_calls == []
    assert h._later_last_activity == clock_before, "the clock freezes, not resets"


def test_same_poll_dial_and_compaction_gate_wins_regardless_of_file_order(tmp_path, monkeypatch):
    """The dial and a compaction slot due on the SAME poll: the routed dial
    evaluates first and holds the wake-gate, so the compaction slot defers —
    file order must not be load-bearing (the 03:00 crowd-collision)."""
    # COMPACTION line FIRST in the file — the adversarial order.
    (tmp_path / "CRON.md").write_text(
        "0 3 * * * COMPACTION\n0 3 * * * Inner-reflection time Persona:reflection REQ\n"
    )
    # The poll clock is pinned to 04:00: a daily 03:00 slot is only ever
    # "due" when the wall clock is past 03:00 (the next occurrence is
    # legitimately in the future before that), so the seeded 01:00 baselines
    # below would NOT be due for a run inside 00:00-03:00 local — the test
    # was wall-clock dependent. Pinning the poll makes the race deterministic
    # at any hour.
    real_datetime = datetime

    class _PinnedDatetime(real_datetime):
        @classmethod
        def now(cls, tz=None):
            return real_datetime.now().replace(hour=4, minute=0, second=0, microsecond=0)

    monkeypatch.setattr("kon.ui.cron.datetime", _PinnedDatetime)
    h = _GateHarness(cwd=str(tmp_path))
    cfg = get_config()
    monkeypatch.setattr(cfg.cron, "enabled", True)
    # Seed so the 03:00 slots are already due under the pinned 04:00 poll
    # (a baseline from before today's 03:00 puts the next fire in the past).
    baseline = real_datetime.now().replace(hour=1, minute=0, second=0, microsecond=0)
    h._cron_last_fired["0 3 * * *\nCOMPACTION"] = baseline
    h._cron_last_fired["0 3 * * *\nInner-reflection time\npersona reflection"] = baseline

    dispatched: list[Any] = []

    def _fake_dispatch(job, *, announce=True):
        h._begin_persona_dispatch(job.key)  # the real dispatch opens the gate
        dispatched.append(job)

    monkeypatch.setattr(h, "_dispatch_persona_job", _fake_dispatch)

    h._poll_cron()

    assert len(dispatched) == 1, "the dial dispatched"
    assert h._persona_gate_active(), "the gate held"
    # The compaction slot was NOT consumed: it is still at its seeded
    # baseline (deferred), not marked fired at this poll.
    compaction_key = "0 3 * * *\nCOMPACTION"
    assert h._cron_last_fired[compaction_key] == baseline, "compaction deferred, slot stays due"
