"""Tests for the config.toml-driven cron schedules.

Two optional 5-field cron expressions ride the CRON.md poll timer without
needing ``[cron] enabled`` or a CRON.md file:

- ``[heartbeat].cron`` — fires the HEARTBEAT.md event at the scheduled times
  instead of the fixed ``interval_minutes`` timer.
- ``[compaction].cron`` — compacts the agent (the exact ``/compact`` path)
  at the scheduled times: time-based context hygiene for huge windows
  (GLM-5.2+ 1M context) that rarely fill enough to trigger overflow
  compaction but keep accumulating stale context weight.

Both defer slots that land while the agent is busy: the slot stays due and
fires at the first idle poll after the scheduled time (they are never
dropped — a 09:00 weekday heartbeat still runs at 09:01).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from kon import get_config
from kon.ui.cron import CronMixin
from kon.ui.heartbeat import HeartbeatMixin

# ---------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------


class _FakeTimer:
    def __init__(self):
        self.stopped = False

    def stop(self):
        self.stopped = True


class _FakeApp:
    def __init__(self):
        self.timers_started: list[tuple[float, object]] = []
        self.intervals_started: list[tuple[float, object]] = []

    def set_timer(self, delay, callback):
        self.timers_started.append((delay, callback))
        return _FakeTimer()

    def set_interval(self, interval, callback):
        self.intervals_started.append((interval, callback))
        return _FakeTimer()


class _FakeChat:
    def __init__(self):
        self.user_messages: list[str] = []
        self.info_messages: list[tuple[str, bool]] = []
        self.compaction_messages: list[int] = []
        self.statuses: list[str] = []

    def add_user_message(self, content, **kw):
        self.user_messages.append(content)

    def add_info_message(self, message, error: bool = False, warning: bool = False):
        self.info_messages.append((message, warning))

    def add_compaction_message(self, tokens_before: int):
        self.compaction_messages.append(tokens_before)

    def show_spinner_status(self, message: str):
        self.statuses.append(message)


class _FakeSession:
    def __init__(self, has_messages: bool = True):
        self.all_messages = [object()] if has_messages else []


class _FakeRuntime:
    def __init__(
        self,
        has_messages: bool = True,
        error: Exception | None = None,
        usage: int = 50_000,
        context_window: int = 100_000,
    ):
        self.provider = object()
        self.session = _FakeSession(has_messages)
        self.compact_calls = 0
        self.tokens_before = 4321
        self._error = error
        self.usage = usage
        self.agent = SimpleNamespace(config=SimpleNamespace(context_window=context_window))

    def latest_assistant_usage_tokens(self) -> int:
        return self.usage

    async def compact_now(self):
        self.compact_calls += 1
        if self._error is not None:
            raise self._error
        return type("CompactionResult", (), {"tokens_before": self.tokens_before})()


class _Harness(CronMixin, HeartbeatMixin):
    """Concrete CronMixin+HeartbeatMixin with all external deps faked."""

    def __init__(self, is_running: bool = False, runtime: _FakeRuntime | None = None):
        self._is_running = is_running
        self._compacting = False
        self._cwd = "/tmp"
        self._pending_queue = type("Q", (), {"items": []})()
        self.app = _FakeApp()
        self.chat = _FakeChat()
        self._runtime: Any = runtime
        self.run_worker_calls: list[Any] = []
        self.boundary_events: list[tuple[str, dict]] = []
        self.injected_prompts: list[str] = []
        # Mixin state (no __init__ on the mixins by design)
        self._heartbeat_timer = None
        self._cron_poll_timer = None
        self._cron_last_fired = {}
        self._cron_retry_timers = {}
        self._config_cron_last_fired = {}

    def query_one(self, selector, widget_type=None):
        return self.chat

    def run_worker(self, coro, exclusive=False):
        self.run_worker_calls.append(coro)

    def _run_agent(self, prompt):
        self.injected_prompts.append(prompt)
        return _RecordedCoroutine(prompt)

    def _update_queue_display(self):
        pass

    def _reset_later_budget(self):
        pass

    def _publish_boundary_event(self, event: str, **extra):
        self.boundary_events.append((event, extra))
        return len(self.boundary_events)


class _RecordedCoroutine:
    def __init__(self, prompt):
        self.prompt = prompt

    def __await__(self):
        if False:
            yield  # pragma: no cover
        return self.prompt


def _set_schedule(monkeypatch, heartbeat: str | None = None, compaction: str | None = None):
    cfg = get_config()
    if heartbeat is not None:
        monkeypatch.setattr(cfg.heartbeat, "enabled", True)
        monkeypatch.setattr(cfg.heartbeat, "cron", heartbeat)
    if compaction is not None:
        monkeypatch.setattr(cfg.compaction, "cron", compaction)


# ---------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------


def test_cron_schedule_config_defaults():
    cfg = get_config()
    assert cfg.heartbeat.cron == ""
    assert cfg.compaction.cron == ""


def test_valid_cron_schedules_are_kept():
    from kon.config import CompactionConfig, HeartbeatConfig

    assert HeartbeatConfig(enabled=True, cron="0 9 * * 1-5").cron == "0 9 * * 1-5"
    assert CompactionConfig(cron="0 3 * * *").cron == "0 3 * * *"


def test_invalid_cron_schedule_warns_and_disables():
    """A cron typo must not raise: any ValidationError falls back to built-in
    defaults for the WHOLE config, so invalid schedules warn and turn off."""
    from kon.config import CompactionConfig, HeartbeatConfig

    assert HeartbeatConfig(enabled=True, cron="definitely not cron").cron == ""
    assert CompactionConfig(cron="99 * * *").cron == ""


def test_blank_and_none_cron_schedules_mean_off():
    from kon.config import CompactionConfig, HeartbeatConfig

    assert HeartbeatConfig(enabled=True, cron="").cron == ""
    assert HeartbeatConfig(enabled=True, cron="   ").cron == ""
    assert CompactionConfig(cron="").cron == ""


# ---------------------------------------------------------------------
# cron_fill_skip config
# ---------------------------------------------------------------------


def test_cron_fill_skip_config_default():
    cfg = get_config()
    assert cfg.compaction.cron_fill_skip == 10.0


def test_cron_fill_skip_accepts_number_and_percent_string():
    from typing import cast

    from kon.config import CompactionConfig

    assert CompactionConfig(cron_fill_skip=10).cron_fill_skip == 10.0
    assert CompactionConfig(cron_fill_skip=25.5).cron_fill_skip == 25.5
    # The "25%" form arrives as a str from config.toml and is coerced by the
    # before-validator; cast silences the constructor's declared float type.
    assert CompactionConfig(cron_fill_skip=cast(Any, "25%")).cron_fill_skip == 25.0
    assert CompactionConfig(cron_fill_skip=0).cron_fill_skip == 0.0


def test_cron_fill_skip_out_of_range_rejected():
    """Out-of-range values raise → the whole config falls back to defaults
    (with a warning), the same failure mode as a cron typo."""
    from pydantic import ValidationError

    from kon.config import CompactionConfig

    with pytest.raises(ValidationError):
        CompactionConfig(cron_fill_skip=150)
    with pytest.raises(ValidationError):
        CompactionConfig(cron_fill_skip=-1)


# ---------------------------------------------------------------------
# _evaluate_config_cron: the shared scheduling engine
# ---------------------------------------------------------------------


def test_first_sighting_seeds_baseline_does_not_fire():
    h = _Harness()
    fired: list[int] = []

    h._evaluate_config_cron(
        "k", "* * * * *", datetime(2026, 7, 10, 9, 0), lambda: fired.append(1) or True
    )

    assert fired == []
    assert h._config_cron_last_fired["k"] == datetime(2026, 7, 10, 9, 0)


def test_due_slot_fires_and_consumes():
    h = _Harness()
    fired: list[int] = []
    baseline = datetime(2026, 7, 10, 8, 59)
    h._config_cron_last_fired["k"] = baseline

    h._evaluate_config_cron(
        "k", "0 9 * * *", baseline + timedelta(minutes=2), lambda: fired.append(1) or True
    )

    assert fired == [1]
    assert h._config_cron_last_fired["k"] == baseline + timedelta(minutes=2)


def test_not_due_slot_does_not_fire():
    h = _Harness()
    fired: list[int] = []
    baseline = datetime(2026, 7, 10, 9, 0)
    h._config_cron_last_fired["k"] = baseline

    h._evaluate_config_cron(
        "k", "0 23 * * *", baseline + timedelta(minutes=5), lambda: fired.append(1) or True
    )

    assert fired == []


def test_busy_slot_defers_to_first_idle_poll():
    """Unlike CRON.md jobs (drop), config slots are deferred: last-fired is
    not advanced while busy, so the slot stays due until it can fire."""
    h = _Harness()
    fired: list[int] = []
    baseline = datetime(2026, 7, 10, 8, 59)
    h._config_cron_last_fired["k"] = baseline

    busy_at = baseline + timedelta(minutes=2)  # 09:01, slot was 09:00
    h._evaluate_config_cron("k", "0 9 * * *", busy_at, lambda: False)
    assert fired == []
    assert h._config_cron_last_fired["k"] == baseline  # slot not consumed

    idle_at = baseline + timedelta(minutes=3)
    h._evaluate_config_cron("k", "0 9 * * *", idle_at, lambda: fired.append(1) or True)
    assert fired == [1]
    assert h._config_cron_last_fired["k"] == idle_at


def test_missed_slots_fire_exactly_once_when_idle():
    """A busy spell spanning many slots yields a single fire when idle."""
    h = _Harness()
    fires: list[int] = []
    baseline = datetime(2026, 7, 10, 9, 0)
    h._config_cron_last_fired["k"] = baseline

    # Agent busy from 09:00 to 09:31 with a */5 schedule: 6 slots missed.
    h._evaluate_config_cron(
        "k", "*/5 * * * *", datetime(2026, 7, 10, 9, 31), lambda: fires.append(1) or True
    )

    assert fires == [1]


def test_invalid_expression_never_fires():
    h = _Harness()
    fired: list[int] = []
    baseline = datetime(2026, 7, 10, 9, 0)
    h._config_cron_last_fired["k"] = baseline

    h._evaluate_config_cron(
        "k", "garbage", baseline + timedelta(hours=1), lambda: fired.append(1) or True
    )

    assert fired == []


# ---------------------------------------------------------------------
# Poll wiring
# ---------------------------------------------------------------------


def test_setup_cron_starts_poll_for_config_schedule_alone(monkeypatch):
    """No [cron] enabled and no CRON.md needed: a config schedule alone must
    start the shared poll."""
    monkeypatch.setattr(get_config().cron, "enabled", False)
    _set_schedule(monkeypatch, compaction="0 3 * * *")

    h = _Harness()
    h._setup_cron()

    assert h._cron_poll_timer is not None
    assert len(h.app.intervals_started) == 1


def test_setup_cron_idle_when_nothing_configured(monkeypatch):
    monkeypatch.setattr(get_config().cron, "enabled", False)

    h = _Harness()
    h._setup_cron()

    assert h._cron_poll_timer is None


def test_poll_skips_cronmd_when_disabled_but_still_evaluates_config_crons(monkeypatch):
    import kon.ui.cron as cron_mod

    monkeypatch.setattr(get_config().cron, "enabled", False)
    _set_schedule(monkeypatch, compaction="* * * * *")

    def _boom(cwd):
        raise AssertionError("CRON.md must not be read when [cron] is disabled")

    monkeypatch.setattr(cron_mod, "find_cron", _boom)

    h = _Harness(runtime=_FakeRuntime())
    baseline = datetime.now() - timedelta(seconds=90)
    h._config_cron_last_fired["compaction\n* * * * *"] = baseline

    h._poll_cron()

    # Compaction fired via the poll: worker scheduled, boundary opened.
    assert len(h.run_worker_calls) == 1
    assert ("compaction_start", {"boundary": "compact"}) in h.boundary_events
    asyncio.run(h.run_worker_calls[0])
    assert h.chat.compaction_messages == [4321]


def test_poll_config_crons_drives_both_schedules(monkeypatch, tmp_path):
    monkeypatch.setattr(get_config().cron, "enabled", False)
    _set_schedule(monkeypatch, heartbeat="* * * * *", compaction="* * * * *")

    h = _Harness(runtime=_FakeRuntime())
    h._cwd = str(tmp_path)
    (tmp_path / "HEARTBEAT.md").write_text("# tasks\n", encoding="utf-8")
    baseline = datetime.now() - timedelta(seconds=90)
    h._config_cron_last_fired["heartbeat\n* * * * *"] = baseline
    h._config_cron_last_fired["compaction\n* * * * *"] = baseline

    h._poll_cron()

    # Heartbeat wins this poll (it fires first and places the agent into a
    # busy state); the compaction slot defers to the next idle poll.
    assert len(h.run_worker_calls) == 1
    assert "<heartbeat" in h.injected_prompts[0]
    assert h.chat.compaction_messages == []

    h._is_running = False
    baseline2 = datetime.now() - timedelta(seconds=90)
    h._config_cron_last_fired["compaction\n* * * * *"] = baseline2
    h._poll_cron()

    assert len(h.run_worker_calls) == 2
    asyncio.run(h.run_worker_calls[1])
    assert h.chat.compaction_messages == [4321]


# ---------------------------------------------------------------------
# Heartbeat cron
# ---------------------------------------------------------------------


def test_heartbeat_cron_expr_requires_enabled(monkeypatch):
    monkeypatch.setattr(get_config().heartbeat, "cron", "0 9 * * 1-5")
    assert _Harness()._heartbeat_cron_expr() == ""  # enabled = false

    _set_schedule(monkeypatch, heartbeat="0 9 * * 1-5")
    assert _Harness()._heartbeat_cron_expr() == "0 9 * * 1-5"


def test_setup_heartbeat_uses_no_interval_when_cron_set(monkeypatch):
    _set_schedule(monkeypatch, heartbeat="0 9 * * 1-5")

    h = _Harness()
    h._setup_heartbeat()

    assert h._heartbeat_timer is None
    assert h.app.intervals_started == []


def test_setup_heartbeat_keeps_interval_without_cron(monkeypatch):
    monkeypatch.setattr(get_config().heartbeat, "enabled", True)
    h = _Harness()
    h._setup_heartbeat()

    assert h._heartbeat_timer is not None
    assert len(h.app.intervals_started) == 1


def test_cron_heartbeat_busy_defers(monkeypatch, tmp_path):
    _set_schedule(monkeypatch, heartbeat="0 9 * * 1-5")
    h = _Harness(is_running=True)
    h._cwd = str(tmp_path)
    (tmp_path / "HEARTBEAT.md").write_text("# tasks\n", encoding="utf-8")

    assert h._fire_heartbeat_from_cron() is False
    assert h.run_worker_calls == []


def test_cron_heartbeat_idle_without_file_consumes_tick(monkeypatch, tmp_path):
    _set_schedule(monkeypatch, heartbeat="0 9 * * 1-5")
    h = _Harness()
    h._cwd = str(tmp_path)

    assert h._fire_heartbeat_from_cron() is True
    assert h.run_worker_calls == []


def test_cron_heartbeat_fires_when_idle(monkeypatch, tmp_path):
    _set_schedule(monkeypatch, heartbeat="0 9 * * 1-5")
    h = _Harness()
    h._cwd = str(tmp_path)
    (tmp_path / "HEARTBEAT.md").write_text("# daily hygiene\n", encoding="utf-8")

    assert h._fire_heartbeat_from_cron() is True
    assert len(h.run_worker_calls) == 1
    assert "<heartbeat" in h.injected_prompts[0]
    assert "daily hygiene" in h.injected_prompts[0]


# ---------------------------------------------------------------------
# Compaction cron
# ---------------------------------------------------------------------


def test_cron_compaction_busy_defers():
    h = _Harness(is_running=True, runtime=_FakeRuntime())

    assert h._fire_cron_compaction() is False
    assert h.run_worker_calls == []
    assert h.boundary_events == []


def test_cron_compaction_compacting_defers():
    h = _Harness(runtime=_FakeRuntime())
    h._compacting = True

    assert h._fire_cron_compaction() is False


def test_cron_compaction_without_conversation_consumes_tick():
    h = _Harness(runtime=_FakeRuntime(has_messages=False))

    assert h._fire_cron_compaction() is True
    assert h.run_worker_calls == []


def test_cron_compaction_without_runtime_consumes_tick():
    h = _Harness(runtime=None)

    assert h._fire_cron_compaction() is True
    assert h.run_worker_calls == []


def test_cron_compaction_fill_at_threshold_skips(monkeypatch):
    """fill == cron_fill_skip (inclusive <=): skip the delegate call — no
    compaction runs, no boundary events — but the tick is consumed."""
    _set_schedule(monkeypatch, compaction="0 3 * * *")
    h = _Harness(runtime=_FakeRuntime(usage=10_000, context_window=100_000))  # exactly 10%

    assert h._fire_cron_compaction() is True
    assert h.run_worker_calls == []
    assert h.boundary_events == []
    assert h._compacting is False
    assert any("cron_fill_skip" in msg for msg, _ in h.chat.info_messages)


def test_cron_compaction_fill_below_threshold_skips():
    h = _Harness(runtime=_FakeRuntime(usage=1_000, context_window=100_000))  # 1%

    assert h._fire_cron_compaction() is True
    assert h.run_worker_calls == []
    assert h.boundary_events == []


def test_cron_compaction_fill_above_threshold_fires(monkeypatch):
    _set_schedule(monkeypatch, compaction="0 3 * * *")
    runtime = _FakeRuntime(usage=10_500, context_window=100_000)  # 10.5%
    h = _Harness(runtime=runtime)

    assert h._fire_cron_compaction() is True
    assert len(h.run_worker_calls) == 1


def test_cron_compaction_fill_skip_zero_disables_skip(monkeypatch):
    """cron_fill_skip = 0 means never skip: even a 0% fill compacts."""
    monkeypatch.setattr(get_config().compaction, "cron_fill_skip", 0.0)
    h = _Harness(runtime=_FakeRuntime(usage=0, context_window=100_000))

    assert h._fire_cron_compaction() is True
    assert len(h.run_worker_calls) == 1


def test_cron_compaction_fill_skip_custom_threshold(monkeypatch):
    """A raised threshold skips more fires (config values are float after
    pydantic parsing — the "75%" string form is covered at config level)."""
    monkeypatch.setattr(get_config().compaction, "cron_fill_skip", 75.0)
    h = _Harness(runtime=_FakeRuntime(usage=70_000, context_window=100_000))  # 70% <= 75%

    assert h._fire_cron_compaction() is True
    assert h.run_worker_calls == []


def test_cron_compaction_fill_skip_end_to_end_via_poll(monkeypatch):
    """The full path: due slot → idle → fill too low → skipped, but the
    slot is consumed — the next fire is the NEXT scheduled slot."""
    _set_schedule(monkeypatch, compaction="*/5 * * * *")
    h = _Harness(runtime=_FakeRuntime(usage=5_000, context_window=100_000))
    baseline = datetime(2026, 7, 10, 2, 59)
    h._config_cron_last_fired["compaction\n*/5 * * * *"] = baseline

    h._evaluate_config_cron(
        "compaction\n*/5 * * * *",
        "*/5 * * * *",
        baseline + timedelta(minutes=2),
        h._fire_cron_compaction,
    )

    assert h.run_worker_calls == []
    assert h._config_cron_last_fired["compaction\n*/5 * * * *"] == baseline + timedelta(minutes=2)


def test_cron_compaction_fires_compact_now(monkeypatch):
    _set_schedule(monkeypatch, compaction="0 3 * * *")
    runtime = _FakeRuntime()
    h = _Harness(runtime=runtime)

    assert h._fire_cron_compaction() is True
    assert h._compacting is True
    assert len(h.run_worker_calls) == 1
    assert ("compaction_start", {"boundary": "compact"}) in h.boundary_events
    assert any("0 3 * * *" in msg for msg, _ in h.chat.info_messages)

    asyncio.run(h.run_worker_calls[0])

    assert runtime.compact_calls == 1
    assert h._compacting is False
    assert h.chat.compaction_messages == [4321]
    assert ("compaction_complete", {"boundary": "compact", "tokens_before": 4321}) in (
        h.boundary_events
    )


def test_cron_compaction_failure_is_visible_not_fatal(monkeypatch):
    _set_schedule(monkeypatch, compaction="0 3 * * *")
    runtime = _FakeRuntime(error=RuntimeError("delegate dead"))
    h = _Harness(runtime=runtime)

    assert h._fire_cron_compaction() is True
    asyncio.run(h.run_worker_calls[0])

    assert h._compacting is False
    assert (
        "compaction_complete",
        {"boundary": "compact", "aborted": True, "reason": "delegate dead"},
    ) in (h.boundary_events)
    warnings = [msg for msg, warning in h.chat.info_messages if warning]
    assert any("Scheduled compaction failed" in msg for msg in warnings)


def test_cron_compaction_end_to_end_via_poll(monkeypatch):
    """The full path: due slot → idle → compact via the poll tick."""
    _set_schedule(monkeypatch, compaction="*/5 * * * *")
    h = _Harness(runtime=_FakeRuntime())
    baseline = datetime(2026, 7, 10, 2, 59)
    h._config_cron_last_fired["compaction\n*/5 * * * *"] = baseline

    h._evaluate_config_cron(
        "compaction\n*/5 * * * *",
        "*/5 * * * *",
        baseline + timedelta(minutes=2),
        h._fire_cron_compaction,
    )

    assert h._compacting is True
    assert len(h.run_worker_calls) == 1

    # While the compaction runs, a second due slot must not re-enter.
    h._evaluate_config_cron(
        "compaction\n*/5 * * * *",
        "*/5 * * * *",
        baseline + timedelta(minutes=6),
        h._fire_cron_compaction,
    )
    assert len(h.run_worker_calls) == 1

    asyncio.run(h.run_worker_calls[0])
    assert h._compacting is False


# ---------------------------------------------------------------------
# Heartbeat cron end-to-end via the poll
# ---------------------------------------------------------------------


def test_heartbeat_cron_end_to_end_via_poll(monkeypatch, tmp_path: Path):
    _set_schedule(monkeypatch, heartbeat="0 9 * * 1-5")
    h = _Harness()
    h._cwd = str(tmp_path)
    (tmp_path / "HEARTBEAT.md").write_text("- [ ] check git status\n", encoding="utf-8")

    baseline = datetime(2026, 7, 10, 8, 59)
    h._config_cron_last_fired["heartbeat\n0 9 * * 1-5"] = baseline

    h._poll_cron()

    assert len(h.run_worker_calls) == 1
    assert "<heartbeat" in h.injected_prompts[0]
    # The heartbeat is a message boundary: the later budget refreshes.
    assert h._config_cron_last_fired["heartbeat\n0 9 * * 1-5"] > baseline


def test_heartbeat_cron_busy_then_idle_delivers(monkeypatch, tmp_path: Path):
    _set_schedule(monkeypatch, heartbeat="0 9 * * 1-5")
    h = _Harness(is_running=True)
    h._cwd = str(tmp_path)
    (tmp_path / "HEARTBEAT.md").write_text("- [ ] check git status\n", encoding="utf-8")
    baseline = datetime(2026, 7, 10, 8, 59)
    h._config_cron_last_fired["heartbeat\n0 9 * * 1-5"] = baseline

    # 09:01 — agent busy: slot stays due.
    h._poll_cron()
    assert h.run_worker_calls == []
    assert h._config_cron_last_fired["heartbeat\n0 9 * * 1-5"] == baseline

    # 09:02 — agent idle: the deferred heartbeat delivers.
    h._is_running = False
    h._poll_cron()

    assert len(h.run_worker_calls) == 1
    assert "<heartbeat" in h.injected_prompts[0]
