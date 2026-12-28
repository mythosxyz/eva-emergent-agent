"""Tests for the [LATER] system: INBOX.d storage, LATER cron parsing, and the
LaterMixin idle pulse."""

from __future__ import annotations

import re
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from kon import get_config
from kon.context import (
    count_messages,
    find_inbox_dir,
    list_messages,
    resolve_inbox_dir,
    store_message,
)
from kon.context.cron import CronJob, find_cron, parse_cron_content, parse_later_line
from kon.ui.cron import CronMixin
from kon.ui.heartbeat import HeartbeatMixin
from kon.ui.ipc_mixin import IPCMixin
from kon.ui.later import LaterMixin
from kon.ui.queue_ui import QueuedPrompt


def _later_config(monkeypatch: pytest.MonkeyPatch, **overrides) -> None:
    cfg = get_config()
    defaults = {
        "enabled": True,
        "idle_timeout_minutes": 30.0,
        "max_laters": 0,
        "max_later_crons": 10,
        "skip_later_crons": 70.0,
        "prompt_template": (
            "{count} new messages in ./INBOX.d/ and under take the following tasks:\n"
        ),
    }
    defaults.update(overrides)
    for key, value in defaults.items():
        monkeypatch.setattr(cfg.later, key, value)


# =====================================================================
# INBOX.d storage
# =====================================================================


def test_store_message_creates_one_file_per_message(tmp_path):
    p1 = store_message(str(tmp_path), "first message")
    p2 = store_message(str(tmp_path), "second message")

    assert p1.parent == tmp_path / "INBOX.d"
    assert p1.name != p2.name
    assert p1.read_text(encoding="utf-8") == "first message\n"
    assert p2.read_text(encoding="utf-8") == "second message\n"
    assert count_messages(str(tmp_path)) == 2


def test_store_message_collision_gets_suffix(tmp_path):
    inbox = tmp_path / "INBOX.d"
    inbox.mkdir()
    stamp_file = inbox / (time.strftime("%Y-%m-%d-%H-%M-%S") + ".md")
    stamp_file.write_text("pre-existing exact-second message")

    p = store_message(str(tmp_path), "collision")
    assert p != stamp_file
    assert p.name.startswith(time.strftime("%Y-%m-%d-%H-%M-%S"))
    assert p.name.endswith(".md")
    assert count_messages(str(tmp_path)) == 2


def test_count_messages_zero_when_no_inbox(tmp_path):
    assert find_inbox_dir(str(tmp_path)) is None
    assert count_messages(str(tmp_path)) == 0
    assert list_messages(str(tmp_path)) == []


def test_count_messages_ignores_non_message_files(tmp_path):
    store_message(str(tmp_path), "real message")
    inbox = resolve_inbox_dir(str(tmp_path))
    (inbox / "README.md").write_text("docs")
    (inbox / "2026-08-25-15-30-0.md").write_text("bad stamp pattern")
    (inbox / "notes.txt").write_text("not markdown")

    assert count_messages(str(tmp_path)) == 1


def test_inbox_discovery_prefers_closest_directory(tmp_path):
    # Outer INBOX.d exists; inner one wins for the inner cwd.
    (tmp_path / "INBOX.d").mkdir()
    inner = tmp_path / "sub"
    inner.mkdir()
    (inner / "INBOX.d").mkdir()

    assert find_inbox_dir(str(inner)) == inner / "INBOX.d"
    assert find_inbox_dir(str(tmp_path)) == tmp_path / "INBOX.d"


def test_resolve_inbox_dir_creates_at_cwd_when_missing(tmp_path):
    inbox = resolve_inbox_dir(str(tmp_path))
    assert inbox == tmp_path / "INBOX.d"
    assert inbox.is_dir()


def test_messages_listed_oldest_first(tmp_path):
    inbox = tmp_path / "INBOX.d"
    inbox.mkdir()
    (inbox / "2026-08-25-16-00-05.md").write_text("b")
    (inbox / "2026-08-25-15-30-00.md").write_text("a")
    (inbox / "2026-08-25-16-00-05-1.md").write_text("c")

    names = [p.name for p in list_messages(str(tmp_path))]
    assert names == [
        "2026-08-25-15-30-00.md",
        "2026-08-25-16-00-05.md",
        "2026-08-25-16-00-05-1.md",
    ]


# =====================================================================
# LATER line parsing
# =====================================================================


def test_parse_later_line_flags():
    assert parse_later_line("LATER Check github stats") == (
        "Check github stats",
        False,
        False,
        "",
        "",
        False,
    )
    assert parse_later_line("LATER Update memory ONE") == (
        "Update memory",
        True,
        False,
        "",
        "",
        False,
    )
    assert parse_later_line("LATER Recall yesterday ONE REQ") == (
        "Recall yesterday",
        True,
        True,
        "",
        "",
        False,
    )
    # Flags in either order
    assert parse_later_line("LATER Recall yesterday REQ ONE") == (
        "Recall yesterday",
        True,
        True,
        "",
        "",
        False,
    )
    assert parse_later_line("LATER forced REQ") == ("forced", False, True, "", "", False)
    # SYS implies REQ delivery
    assert parse_later_line("LATER Curate the vault SYS") == (
        "Curate the vault",
        False,
        True,
        "",
        "",
        True,
    )
    # Agent routing tag
    assert parse_later_line("LATER Check stats Agent:/opt/agents/stats") == (
        "Check stats",
        False,
        False,
        "/opt/agents/stats",
        "",
        False,
    )
    assert parse_later_line("LATER Recall ONE REQ Agent:~/agents/id") == (
        "Recall",
        True,
        True,
        "~/agents/id",
        "",
        False,
    )


def test_parse_later_line_rejects_invalid():
    assert parse_later_line("LATER") is None  # no prompt
    assert parse_later_line("LATER ONE REQ") is None  # flags but no prompt
    assert parse_later_line("# LATER commented out ONE") is None
    assert parse_later_line("") is None
    assert parse_later_line("* * * * * normal cron") is None
    assert parse_later_line("2026-08-25-18-00-00 oneshot job") is None


def test_parse_cron_content_mixed_kinds():
    content = "\n".join(
        [
            "* * * * * regular job REQ",
            "LATER Check github stats",
            "LATER Update memory ONE",
            "LATER Recall yesterday ONE REQ",
            "2026-08-25-18-00-00 Remind the operator REQ",
            "# LATER commented ONE",
        ]
    )
    jobs = parse_cron_content(content, "/tmp/CRON.md")

    kinds = [(j.kind, j.prompt, j.required, j.one_shot) for j in jobs]
    assert kinds == [
        ("cron", "regular job", True, False),
        ("later", "Check github stats", False, False),
        ("later", "Update memory", False, True),
        ("later", "Recall yesterday", True, True),
        ("oneshot", "Remind the operator", True, False),
    ]
    later_jobs = [j for j in jobs if j.kind == "later"]
    assert all(j.cron_expr == "LATER" for j in later_jobs)
    assert all(j.raw_line for j in later_jobs)
    # Keys distinguish flag combinations
    keys = {j.key for j in later_jobs}
    assert len(keys) == 3


# =====================================================================
# LaterMixin pulse
# =====================================================================


class _FakeChat:
    def __init__(self) -> None:
        self.user_messages: list[str] = []
        self.info_messages: list[str] = []

    def add_user_message(self, content, **kw):
        self.user_messages.append(content)

    def add_info_message(self, message, error=False, warning=False):
        self.info_messages.append(message)


class _FakeRuntime:
    def __init__(self, usage: int = 0, context_window: int = 100_000) -> None:
        self.usage = usage
        self.agent = SimpleNamespace(config=SimpleNamespace(context_window=context_window))

    def latest_assistant_usage_tokens(self) -> int:
        return self.usage


class _FakeApp:
    def __init__(self) -> None:
        self.intervals: list[tuple[float, object]] = []

    def set_interval(self, interval, callback):
        self.intervals.append((interval, callback))
        return SimpleNamespace(stop=lambda: None)


class _RecordedCoroutine:
    def __init__(self, prompt: str) -> None:
        self.prompt = prompt

    def __await__(self):
        if False:
            yield  # pragma: no cover
        return self.prompt


class _Harness(LaterMixin):
    """Concrete LaterMixin with all external deps faked."""

    def __init__(self, cwd: Path, is_running: bool = False, usage: int = 0):
        self._is_running = is_running
        self._compacting = False
        self._cwd = str(cwd)
        self._later_timer = None
        # Idle "since forever" by default so _poll_later is due immediately.
        self._later_last_activity = time.monotonic() - 10_000.0
        self._later_resolved: set[str] = set()
        self._later_pulses_fired = 0
        self._runtime = _FakeRuntime(usage=usage)
        self.app = _FakeApp()
        self.chat = _FakeChat()
        self.injected_prompts: list[str] = []
        self.run_worker_calls: list[object] = []

    def query_one(self, selector, widget_type=None):
        return self.chat

    def run_worker(self, coro, exclusive=False):
        self.run_worker_calls.append(coro)

    def _run_agent(self, prompt):
        self.injected_prompts.append(prompt)
        return _RecordedCoroutine(prompt)


def _write_cron(cwd: Path, lines: list[str]) -> Path:
    path = cwd / "CRON.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_pulse_fires_after_idle_with_count_and_tasks(tmp_path, monkeypatch):
    _later_config(monkeypatch)
    store_message(str(tmp_path), "msg one")
    store_message(str(tmp_path), "msg two")
    _write_cron(tmp_path, ["LATER Check github stats", "LATER Update memory ONE"])

    h = _Harness(tmp_path)
    h._poll_later()

    assert len(h.run_worker_calls) == 1
    prompt = h.injected_prompts[0]
    assert "<later" in prompt
    assert "2 new messages in ./INBOX.d/" in prompt
    assert "- Check github stats" in prompt
    assert "- Update memory ONE" in prompt
    # Bounded context: count only — no filenames, no message content.
    assert "msg one" not in prompt
    assert "msg two" not in prompt
    for name in [p.name for p in list_messages(str(tmp_path))]:
        assert name not in prompt
    assert h._is_running is True


def test_pulse_prompt_resolves_time_placeholder(tmp_path, monkeypatch):
    """{time} in later.prompt_template resolves to a YYYY-MM-DD-HH-MM-SS
    stamp (the INBOX.d filename format) taken at pulse delivery."""
    _later_config(
        monkeypatch, prompt_template="Pulsed at {time}: {count} new messages in ./INBOX.d/:\n"
    )
    store_message(str(tmp_path), "msg one")

    h = _Harness(tmp_path)
    h._poll_later()

    prompt = h.injected_prompts[0]
    match = re.search(r"Pulsed at (\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}): 1 new messages", prompt)
    assert match, prompt
    stamped = datetime.strptime(match.group(1), "%Y-%m-%d-%H-%M-%S")
    assert abs(stamped - datetime.now()) < timedelta(minutes=1)
    # the raw placeholder never reaches the model
    assert "{time}" not in prompt


def test_pulse_prompt_time_defaults_to_absent(tmp_path, monkeypatch):
    """The default prompt_template carries no {time}; the replace is a no-op
    and the pulse header is byte-identical to the pre-{time} behavior."""
    _later_config(monkeypatch)
    store_message(str(tmp_path), "msg one")

    h = _Harness(tmp_path)
    h._poll_later()

    prompt = h.injected_prompts[0]
    assert "1 new messages in ./INBOX.d/" in prompt


def test_pulse_does_not_fire_before_idle_timeout(tmp_path, monkeypatch):
    _later_config(monkeypatch, idle_timeout_minutes=30.0)
    store_message(str(tmp_path), "waiting")
    _write_cron(tmp_path, ["LATER Check github stats"])

    h = _Harness(tmp_path)
    h._touch_later_activity()  # user just typed
    h._poll_later()

    assert h.run_worker_calls == []


def test_pulse_fires_when_only_messages_wait(tmp_path, monkeypatch):
    _later_config(monkeypatch)
    store_message(str(tmp_path), "just a message")

    h = _Harness(tmp_path)
    h._poll_later()

    assert len(h.run_worker_calls) == 1
    assert "1 new messages in ./INBOX.d/" in h.injected_prompts[0]
    assert "Tasks:" not in h.injected_prompts[0]


def test_pulse_fires_when_only_crons_exist(tmp_path, monkeypatch):
    _later_config(monkeypatch)
    _write_cron(tmp_path, ["LATER Check github stats"])

    h = _Harness(tmp_path)
    h._poll_later()

    assert len(h.run_worker_calls) == 1
    assert "0 new messages in ./INBOX.d/" in h.injected_prompts[0]
    assert "- Check github stats" in h.injected_prompts[0]


def test_pulse_skipped_when_nothing_to_announce(tmp_path, monkeypatch):
    _later_config(monkeypatch)
    _write_cron(tmp_path, ["* * * * * regular cron only"])

    h = _Harness(tmp_path)
    h._poll_later()

    assert h.run_worker_calls == []
    assert h._is_running is False


def test_busy_agent_resets_idle_clock(tmp_path, monkeypatch):
    _later_config(monkeypatch, idle_timeout_minutes=0.001)  # 60ms
    store_message(str(tmp_path), "waiting")

    h = _Harness(tmp_path, is_running=True)
    before = h._later_last_activity
    h._poll_later()
    assert h.run_worker_calls == []
    assert h._later_last_activity > before  # clock reset while busy

    # Agent goes idle but the clock just restarted: still not due.
    h._is_running = False
    h._poll_later()
    assert h.run_worker_calls == []

    # After the full timeout elapses it fires.
    time.sleep(0.08)
    h._poll_later()
    assert len(h.run_worker_calls) == 1


def test_user_activity_resets_idle_clock(tmp_path, monkeypatch):
    _later_config(monkeypatch, idle_timeout_minutes=0.001)  # 60ms
    store_message(str(tmp_path), "waiting")

    h = _Harness(tmp_path)
    time.sleep(0.08)  # idle long enough
    h._touch_later_activity()  # ...but the user just typed
    h._poll_later()
    assert h.run_worker_calls == []


def test_pulse_resets_clock_after_firing(tmp_path, monkeypatch):
    _later_config(monkeypatch, idle_timeout_minutes=0.001)  # 60ms
    store_message(str(tmp_path), "waiting")

    h = _Harness(tmp_path)
    fired_at = time.monotonic()
    h._poll_later()
    assert len(h.run_worker_calls) == 1
    assert h._later_last_activity >= fired_at

    # Immediately idle again — the pulse waits for a fresh full window.
    h._is_running = False
    h._poll_later()
    assert len(h.run_worker_calls) == 1


def test_max_later_crons_caps_selection(tmp_path, monkeypatch):
    _later_config(monkeypatch, max_later_crons=2)
    _write_cron(tmp_path, [f"LATER task {i}" for i in range(5)])

    h = _Harness(tmp_path)
    h._poll_later()
    prompt = h.injected_prompts[0]
    assert "- task 0" in prompt
    assert "- task 1" in prompt
    assert "- task 2" not in prompt

    # Deferred later crons remain eligible: they are still parsed from the
    # file and selected on a fresh pulse.
    h2 = _Harness(tmp_path)
    h2._poll_later()

    assert "- task 0" in h2.injected_prompts[0]


def test_max_later_crons_req_does_not_consume_budget(tmp_path, monkeypatch):
    _later_config(monkeypatch, max_later_crons=1)
    _write_cron(tmp_path, ["LATER required task REQ", "LATER plain task 0", "LATER plain task 1"])

    h = _Harness(tmp_path)
    h._poll_later()
    prompt = h.injected_prompts[0]
    # REQ delivers regardless of the cap...
    assert "- required task REQ" in prompt
    # ...and one non-REQ still fits the budget of 1.
    assert "- plain task 0" in prompt
    assert "- plain task 1" not in prompt


def test_skip_later_crons_skips_non_req_when_context_full(tmp_path, monkeypatch):
    _later_config(monkeypatch, skip_later_crons=70.0)
    _write_cron(tmp_path, ["LATER optional task", "LATER mandatory task REQ"])

    # Context window 100k, 80k used → 80% fill ≥ 70% threshold.
    h = _Harness(tmp_path, usage=80_000)
    h._poll_later()
    prompt = h.injected_prompts[0]
    assert "- optional task" not in prompt
    assert "- mandatory task REQ" in prompt
    assert 'skipped="true"' in prompt

    # Below the threshold everything delivers.
    h2 = _Harness(tmp_path, usage=10_000)
    h2._poll_later()

    assert "- optional task" in h2.injected_prompts[0]


def test_skip_later_crons_boundary_is_inclusive(tmp_path, monkeypatch):
    _later_config(monkeypatch, skip_later_crons=70.0)
    _write_cron(tmp_path, ["LATER optional task"])

    # Exactly 70% fill → skipped (>= threshold).
    h = _Harness(tmp_path, usage=70_000)
    h._poll_later()
    assert h.run_worker_calls == []  # nothing left to announce


def test_later_one_archives_after_execution(tmp_path, monkeypatch):
    _later_config(monkeypatch)
    cron_path = _write_cron(tmp_path, ["LATER Update memory ONE", "LATER recurring task"])

    h = _Harness(tmp_path)
    h._poll_later()

    content = cron_path.read_text(encoding="utf-8")
    assert "# LATER Update memory ONE" in content
    assert "# (executed" in content
    assert "LATER recurring task" in content
    # In-memory guard knows the entry is resolved.
    assert any("Update memory" in key for key in h._later_resolved)


def test_later_one_guard_prevents_refire_when_archive_fails(tmp_path, monkeypatch):
    _later_config(monkeypatch)
    cron_path = _write_cron(tmp_path, ["LATER Update memory ONE"])

    h = _Harness(tmp_path)
    # Simulate archive failure: any write to CRON.md raises.
    original_write = Path.write_text

    def _failing_write(self, data, *args, **kwargs):
        if self.name == "CRON.md":
            raise OSError("disk on fire")
        return original_write(self, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", _failing_write)
    h._poll_later()
    assert len(h.run_worker_calls) == 1
    monkeypatch.undo()

    # File still holds the active line, but the in-memory guard blocks re-fire.
    assert "LATER Update memory ONE" in cron_path.read_text(encoding="utf-8")
    h2 = _Harness(tmp_path)
    h2._later_resolved = h._later_resolved
    h2._poll_later()
    assert h2.run_worker_calls == []


def test_max_laters_caps_pulses_until_boundary_reset(tmp_path, monkeypatch):
    _later_config(monkeypatch, max_laters=1)
    _write_cron(tmp_path, ["LATER Check github stats"])

    h = _Harness(tmp_path)
    h._poll_later()
    assert len(h.run_worker_calls) == 1
    assert h._later_pulses_fired == 1
    # The pulse that spends the budget says so, exactly once.
    assert h.chat.info_messages == [
        "◷ Later budget spent (max_laters = 1): no further later pulses until "
        "the next heartbeat, cron or user/IPC message"
    ]

    # A fresh idle window (agent finished, long quiet) — budget is spent.
    h._is_running = False
    h._later_last_activity = time.monotonic() - 10_000.0
    h._poll_later()
    assert len(h.run_worker_calls) == 1  # no second pulse
    assert h._later_pulses_fired == 1
    assert len(h.chat.info_messages) == 1  # notice not repeated

    # A message boundary (external event placing the agent into a busy
    # state) refreshes the budget: the next idle window may pulse again.
    h._reset_later_budget()
    h._poll_later()
    assert len(h.run_worker_calls) == 2
    assert h._later_pulses_fired == 1


def test_max_laters_no_notice_when_unlimited(tmp_path, monkeypatch):
    _later_config(monkeypatch, max_laters=0)
    store_message(str(tmp_path), "waiting")

    h = _Harness(tmp_path)
    h._poll_later()

    assert len(h.run_worker_calls) == 1
    assert h.chat.info_messages == []


def test_max_laters_budget_exhausted_from_the_start(tmp_path, monkeypatch):
    _later_config(monkeypatch, max_laters=2)
    store_message(str(tmp_path), "waiting")

    h = _Harness(tmp_path)
    h._later_pulses_fired = 2  # two pulses already fired this boundary
    h._poll_later()
    assert h.run_worker_calls == []
    assert h._later_budget_exhausted() is True


def test_max_laters_zero_is_unlimited(tmp_path, monkeypatch):
    _later_config(monkeypatch, max_laters=0)
    store_message(str(tmp_path), "waiting")

    h = _Harness(tmp_path)
    for _ in range(3):
        h._poll_later()
        assert h._later_budget_exhausted() is False
        h._is_running = False
        h._later_last_activity = time.monotonic() - 10_000.0

    assert len(h.run_worker_calls) == 3


def test_max_laters_content_gated_pulse_does_not_consume_budget(tmp_path, monkeypatch):
    _later_config(monkeypatch, max_laters=1)
    # Nothing waiting and no LATER crons: the poll is a no-op...
    h = _Harness(tmp_path)
    h._poll_later()
    assert h.run_worker_calls == []
    assert h._later_pulses_fired == 0

    # ...so the first real pulse still fits the budget of 1.
    store_message(str(tmp_path), "now there is something")
    h._later_last_activity = time.monotonic() - 10_000.0
    h._poll_later()
    assert len(h.run_worker_calls) == 1


# =====================================================================
# Message boundaries refresh the max_laters budget
# =====================================================================


class _BoundaryHarness(HeartbeatMixin, CronMixin, IPCMixin, LaterMixin):
    """Composes the run-kickoff mixins with LaterMixin so tests can prove
    that every external event placing the agent into a busy state refreshes
    the later.max_laters pulse budget."""

    def __init__(self, cwd: Path):
        self._is_running = False
        self._compacting = False
        self._cwd = str(cwd)
        # LaterMixin state
        self._later_timer = None
        self._later_last_activity = time.monotonic() - 10_000.0
        self._later_resolved: set[str] = set()
        self._later_pulses_fired = 0
        self._runtime = _FakeRuntime()
        # CronMixin state
        self._cron_poll_timer = None
        self._cron_last_fired = {}
        self._cron_retry_timers = {}
        # IPCMixin state
        self._pending_queue: deque[QueuedPrompt] = deque()
        self._steer_queue: deque[QueuedPrompt] = deque()
        self._ipc_server = None
        self._steer_event = None
        # Fakes
        self.app = _FakeApp()
        self.chat = _FakeChat()
        self.injected_prompts: list[str] = []
        self.run_worker_calls: list[object] = []

    def query_one(self, selector, widget_type=None):
        return self.chat

    def run_worker(self, coro, exclusive=False):
        self.run_worker_calls.append(coro)

    def _run_agent(self, prompt, images=None):
        self.injected_prompts.append(prompt)
        return _RecordedCoroutine(prompt)

    def _update_queue_display(self):
        pass


def _cron_job(required: bool = False) -> CronJob:
    return CronJob(
        cron_expr="* * * * *",
        prompt="cron task",
        required=required,
        line_no=1,
        source_path="/tmp/CRON.md",
        key="* * * * *\ncron task",
    )


def test_heartbeat_fire_refreshes_later_budget(tmp_path, monkeypatch):
    """The intended max_laters = 1 flow: one LATER pulse, silence — until a
    heartbeat places the agent into a busy state and a new pulse becomes
    possible."""
    _later_config(monkeypatch, max_laters=1)
    _write_cron(tmp_path, ["LATER Check github stats"])
    (tmp_path / "HEARTBEAT.md").write_text("- heartbeat task\n", encoding="utf-8")

    h = _BoundaryHarness(tmp_path)
    h._poll_later()
    assert len(h.run_worker_calls) == 1  # the budget of 1 is spent

    # Agent finishes the LATER run; a fresh idle window cannot pulse again.
    h._is_running = False
    h._later_last_activity = time.monotonic() - 10_000.0
    h._poll_later()
    assert len(h.run_worker_calls) == 1

    # A heartbeat event is a message boundary: budget refreshed.
    h._fire_heartbeat_idle()
    assert len(h.run_worker_calls) == 2
    assert h._later_pulses_fired == 0

    # After the heartbeat run ends, the next idle window may pulse again.
    h._is_running = False
    h._later_last_activity = time.monotonic() - 10_000.0
    h._poll_later()
    assert len(h.run_worker_calls) == 3
    assert h._later_pulses_fired == 1


def test_cron_injection_refreshes_later_budget(tmp_path, monkeypatch):
    _later_config(monkeypatch, max_laters=1)

    h = _BoundaryHarness(tmp_path)
    h._later_pulses_fired = 1  # budget spent
    h._inject_cron_prompt(_cron_job())

    assert h._later_pulses_fired == 0
    assert len(h.run_worker_calls) == 1


def test_cron_enqueue_refreshes_later_budget(tmp_path, monkeypatch):
    _later_config(monkeypatch, max_laters=1)

    h = _BoundaryHarness(tmp_path)
    h._later_pulses_fired = 1
    h._is_running = True  # REQ + busy → force-enqueue as next prompt
    assert h._enqueue_cron_prompt(_cron_job(required=True)) is True

    assert h._later_pulses_fired == 0
    assert h.run_worker_calls == []  # no run yet — the queue drains it next


@pytest.mark.asyncio
async def test_ipc_pending_kickoff_refreshes_later_budget(tmp_path, monkeypatch):
    _later_config(monkeypatch, max_laters=1)

    h = _BoundaryHarness(tmp_path)
    h._later_pulses_fired = 1
    await h._apply_ipc_message("do the thing", "◷ IPC (pending)", "pending")

    assert h._later_pulses_fired == 0
    assert h._is_running is True
    assert len(h.run_worker_calls) == 1


@pytest.mark.asyncio
async def test_ipc_enqueue_while_busy_refreshes_later_budget(tmp_path, monkeypatch):
    _later_config(monkeypatch, max_laters=1)

    h = _BoundaryHarness(tmp_path)
    h._later_pulses_fired = 1
    h._is_running = True
    await h._apply_ipc_message("queued thing", "◷ IPC (pending)", "pending")

    assert h._later_pulses_fired == 0
    assert list(h._pending_queue) == [("◷ IPC (pending)", "queued thing")]
    assert h.run_worker_calls == []


@pytest.mark.asyncio
async def test_ipc_steer_refreshes_later_budget(tmp_path, monkeypatch):
    _later_config(monkeypatch, max_laters=1)

    h = _BoundaryHarness(tmp_path)
    h._later_pulses_fired = 1
    h._is_running = True
    await h._apply_ipc_message("steer mid-run", "◷ IPC (steer)", "steer")

    assert h._later_pulses_fired == 0
    assert list(h._steer_queue) == [("◷ IPC (steer)", "steer mid-run")]
    assert h.run_worker_calls == []


@pytest.mark.asyncio
async def test_ipc_later_message_does_not_refresh_later_budget(tmp_path, monkeypatch):
    """Storing a later IPC message is LATER content, not a message boundary:
    it must not refresh the budget that caps its own announcement."""
    _later_config(monkeypatch, max_laters=1)

    h = _BoundaryHarness(tmp_path)
    h._later_pulses_fired = 1
    await h._apply_ipc_message("stored for later", "◷ IPC (later)", "later")

    assert h._later_pulses_fired == 1
    assert h.run_worker_calls == []
    assert count_messages(str(tmp_path)) == 1


class _UserInputHarness(LaterMixin):
    """Just enough surface for Kon.on_input_submitted to run against a
    plain object (the handler is invoked unbound, bypassing Textual's
    dispatch)."""

    def __init__(self, cwd: Path, is_running: bool):
        self._is_running = is_running
        self._compacting = False
        self._cwd = str(cwd)
        self._later_timer = None
        self._later_last_activity = time.monotonic()
        self._later_resolved: set[str] = set()
        self._later_pulses_fired = 1
        self._pending_queue: deque[QueuedPrompt] = deque()
        self._steer_queue: deque[QueuedPrompt] = deque()
        self._steer_event = None
        self.chat = _FakeChat()
        self.status_line = SimpleNamespace(set_status=lambda status: None)
        self.run_worker_calls: list[object] = []

    def _handle_command(self, text: str) -> bool:
        return False

    def _handle_shell_command(self, display_text: str, original_text: str) -> None:
        raise AssertionError("not a shell command")

    def _registered_slash_skills(self):
        return []

    def query_one(self, selector, widget_type=None):
        if selector == "#status-line":
            return self.status_line
        return self.chat

    def run_worker(self, coro, exclusive=False):
        self.run_worker_calls.append(coro)

    def _run_agent(self, prompt, images=None):
        return _RecordedCoroutine(prompt)

    def _update_queue_display(self):
        pass


def _submitted_event(text: str, steer: bool = False):
    from kon.ui.input import InputBox

    return InputBox.Submitted(text, steer=steer)


@pytest.mark.asyncio
async def test_user_message_run_refreshes_later_budget(tmp_path, monkeypatch):
    from kon.ui.app import Kon

    _later_config(monkeypatch, max_laters=1)
    h = _UserInputHarness(tmp_path, is_running=False)

    # Handler invoked unbound (bypassing Textual's dispatch) on a plain
    # harness object that carries the attributes it touches.
    await Kon.on_input_submitted(cast(Any, h), _submitted_event("hello there"))

    assert h._later_pulses_fired == 0
    assert h._is_running is True
    assert len(h.run_worker_calls) == 1


@pytest.mark.asyncio
async def test_user_message_queued_while_busy_refreshes_later_budget(tmp_path, monkeypatch):
    from kon.ui.app import Kon

    _later_config(monkeypatch, max_laters=1)
    h = _UserInputHarness(tmp_path, is_running=True)

    await Kon.on_input_submitted(cast(Any, h), _submitted_event("queued question"))

    assert h._later_pulses_fired == 0
    assert list(h._pending_queue) == [("queued question", "queued question", [])]
    assert h.run_worker_calls == []


def test_setup_later_disabled_sets_no_timer(tmp_path, monkeypatch):
    _later_config(monkeypatch, enabled=False)
    h = _Harness(tmp_path)
    h._setup_later()
    assert h._later_timer is None
    assert h.app.intervals == []


def test_setup_later_poll_interval_bounded(tmp_path, monkeypatch):
    _later_config(monkeypatch, idle_timeout_minutes=30.0)
    h = _Harness(tmp_path)
    h._setup_later()
    interval, _ = h.app.intervals[0]
    assert 1.0 <= interval <= 30.0


# =====================================================================
# Cron poll never fires LATER entries
# =====================================================================


class _CronHarness(CronMixin):
    def __init__(self, cwd: Path):
        self._is_running = False
        self._compacting = False
        self._cwd = str(cwd)
        self._pending_queue: list[tuple[str, str]] = []
        self._cron_poll_timer = None
        self._cron_last_fired = {}
        self._cron_retry_timers = {}
        self.injected_prompts: list[str] = []
        self.run_worker_calls: list[object] = []

    def query_one(self, selector, widget_type=None):
        return _FakeChat()

    def run_worker(self, coro, exclusive=False):
        self.run_worker_calls.append(coro)

    def _run_agent(self, prompt):
        self.injected_prompts.append(prompt)
        return _RecordedCoroutine(prompt)

    # Standalone CronMixin harness — no LaterMixin composed (the later
    # budget refresh is covered by the _BoundaryHarness tests below).
    def _reset_later_budget(self):
        pass

    def _update_queue_display(self):
        pass


def test_cron_poll_ignores_later_entries(tmp_path, monkeypatch):
    cfg = get_config()
    monkeypatch.setattr(cfg.cron, "enabled", True)
    _write_cron(tmp_path, ["LATER Check github stats", "* * * * * regular"])

    h = _CronHarness(tmp_path)
    # Seed the regular cron's baseline in the past so it is due now; if the
    # poll (wrongly) evaluated the LATER entry too, both would fire.
    h._cron_last_fired["* * * * *\nregular"] = datetime.now() - timedelta(minutes=2)
    h._poll_cron()

    assert len(h.run_worker_calls) == 1
    assert "regular" in h.injected_prompts[0]
    assert "Check github stats" not in h.injected_prompts[0]


def test_find_cron_sees_later_entries(tmp_path, monkeypatch):
    _write_cron(tmp_path, ["LATER Check github stats"])
    parsed = find_cron(str(tmp_path))
    assert parsed is not None
    assert [j.kind for j in parsed.jobs] == ["later"]


# =====================================================================
# [later] config keys
# =====================================================================


def test_config_max_laters_default_and_override():
    from kon.config import Config

    assert Config({}).later.max_laters == 0  # unlimited
    assert Config({"later": {"max_laters": 1}}).later.max_laters == 1


def test_config_max_laters_rejects_negative():
    import pydantic

    from kon.config import Config

    with pytest.raises(pydantic.ValidationError):
        Config({"later": {"max_laters": -1}})


def test_ipc_status_reports_later_pulse_count(tmp_path):
    """The status payload exposes the pulse budget so operators can tell
    "nothing to announce" apart from "max_laters spent"."""

    class _StatusHarness(IPCMixin):
        def __init__(self, cwd: Path, pulses: int) -> None:
            self._is_running = False
            self._compacting = False
            self._cwd = str(cwd)
            self._pending_queue: deque[QueuedPrompt] = deque()
            self._steer_queue: deque[QueuedPrompt] = deque()
            self._later_pulses_fired = pulses

    store_message(str(tmp_path), "waiting")
    payload = _StatusHarness(tmp_path, pulses=1)._ipc_status_payload()

    assert payload["later"] == 1
    assert payload["later_pulses"] == 1


# ---------------------------------------------------------------------
# Agent-tagged LATER entries dispatch to sub-agent workspaces
# ---------------------------------------------------------------------


class _DispatchHarness(_Harness):
    """Later harness with the CronMixin dispatch point stubbed in."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dispatched: list = []

    def _dispatch_agent_job(self, job):
        self.dispatched.append(job)


def test_later_agent_jobs_dispatch_instead_of_joining_pulse(tmp_path, monkeypatch):
    _later_config(monkeypatch)
    _write_cron(tmp_path, ["LATER Check stats Agent:/opt/agents/stats"])

    h = _DispatchHarness(tmp_path)
    h._poll_later()

    assert len(h.dispatched) == 1
    assert h.dispatched[0].agent == "/opt/agents/stats"
    # pure sub-agent pulse: this agent has nothing to do
    assert h.injected_prompts == []
    assert h._is_running is False


def test_later_agent_jobs_are_excluded_from_pulse_prompt(tmp_path, monkeypatch):
    _later_config(monkeypatch)
    store_message(str(tmp_path), "msg one")
    _write_cron(tmp_path, ["LATER Check stats", "LATER Reflect Agent:/opt/agents/r"])

    h = _DispatchHarness(tmp_path)
    h._poll_later()

    assert len(h.dispatched) == 1
    assert h.dispatched[0].prompt == "Reflect"
    prompt = h.injected_prompts[0]
    assert "- Check stats" in prompt
    assert "Reflect" not in prompt


def test_later_one_agent_job_archives_at_dispatch(tmp_path, monkeypatch):
    _later_config(monkeypatch)
    cron_md = _write_cron(tmp_path, ["LATER Reflect once ONE Agent:./reflecta"])
    h = _DispatchHarness(tmp_path)

    h._poll_later()

    assert len(h.dispatched) == 1
    content = cron_md.read_text()
    assert "# LATER Reflect once ONE Agent:./reflecta" in content
    assert "# (executed" in content
    # in-memory guard also set
    assert h.dispatched[0].key in h._later_resolved


class _PersonaDispatchHarness(_Harness):
    """Later harness with the persona dispatch point stubbed in."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.persona_dispatched: list = []

    def _dispatch_persona_job(self, job):
        self.persona_dispatched.append(job)


def test_later_persona_jobs_dispatch_instead_of_joining_pulse(tmp_path, monkeypatch):
    _later_config(monkeypatch)
    _write_cron(tmp_path, ["LATER Reflect when idle Persona:reflection"])

    h = _PersonaDispatchHarness(tmp_path)
    h._poll_later()

    assert len(h.persona_dispatched) == 1
    assert h.persona_dispatched[0].persona == "reflection"
    # pure persona pulse: this agent has nothing to do
    assert h.injected_prompts == []
    assert h._is_running is False


def test_later_persona_one_job_archives_at_dispatch(tmp_path, monkeypatch):
    _later_config(monkeypatch)
    cron_md = _write_cron(tmp_path, ["LATER Recall ONE Persona:reflection"])
    h = _PersonaDispatchHarness(tmp_path)

    h._poll_later()

    assert len(h.persona_dispatched) == 1
    content = cron_md.read_text()
    assert "# LATER Recall ONE Persona:reflection" in content
    assert "# (executed" in content
    assert h.persona_dispatched[0].key in h._later_resolved
