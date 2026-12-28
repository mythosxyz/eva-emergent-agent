"""Tests for the CronMixin scheduler logic.

These tests focus on the pure scheduling decisions (fire / skip / retry /
enqueue) by exercising ``_evaluate_job`` directly with a fake harness.
One-shot timestamp entries (kind="oneshot") additionally exercise the
self-archiving behavior against real temp files.
"""

import os
from datetime import datetime, timedelta

import pytest

from kon import get_config
from kon.context.cron import CronJob, parse_cron_content
from kon.ui.cron import CronMixin


def _set_test_cron_config(monkeypatch, **overrides):
    """Inject small retry values into the live config for the duration of a test."""
    cfg = get_config()
    monkeypatch.setattr(cfg.cron, "required_retry_attempts", overrides.get("attempts", 2))
    monkeypatch.setattr(cfg.cron, "required_retry_delay_seconds", overrides.get("delay", 5.0))


class _FakeApp:
    """Captures set_timer / set_interval callbacks for inspection."""

    def __init__(self):
        self.timers_started: list[tuple[float, object]] = []
        self.intervals_started: list[tuple[float, object]] = []

    def set_timer(self, delay, callback):
        self.timers_started.append((delay, callback))
        return _FakeTimer()

    def set_interval(self, interval, callback):
        self.intervals_started.append((interval, callback))
        return _FakeTimer()


class _FakeTimer:
    def __init__(self):
        self.stopped = False

    def stop(self):
        self.stopped = True


class _FakeQueue:
    def __init__(self):
        self.items: list[tuple[str, str]] = []

    def append(self, item):
        self.items.append(item)

    def __len__(self):
        return len(self.items)


class _Harness(CronMixin):
    """Concrete CronMixin with all external deps faked."""

    def __init__(self, is_running: bool = False):
        self._is_running = is_running
        self._compacting = False
        self._cwd = "/tmp"
        self._pending_queue = _FakeQueue()
        self.app = _FakeApp()
        self.injected_prompts: list[str] = []
        self.run_worker_calls: list[object] = []
        self.queue_display_updates = 0
        # CronMixin state (no __init__ on the mixin by design)
        self._cron_poll_timer = None
        self._cron_last_fired = {}
        self._cron_retry_timers = {}

    def query_one(self, selector, widget_type=None):
        # Return an object whose add_user_message swallows the call
        class _FakeChat:
            def add_user_message(self, content, **kw):
                pass

        return _FakeChat()

    def run_worker(self, coro, exclusive=False):
        self.run_worker_calls.append(coro)

    def _run_agent(self, prompt):
        # Record the prompt; return something awaitable-shaped for run_worker.
        self.injected_prompts.append(prompt)
        return _RecordedCoroutine(prompt)

    def _update_queue_display(self):
        self.queue_display_updates += 1

    # Standalone CronMixin harness — no LaterMixin composed.
    def _reset_later_budget(self):
        pass


class _RecordedCoroutine:
    """Minimal awaitable that captures the prompt for inspection."""

    def __init__(self, prompt):
        self.prompt = prompt

    def __await__(self):
        if False:
            yield  # pragma: no cover
        return self.prompt


def _make_job(required=False, cron_expr="* * * * *", prompt="hello", line_no=1):
    return CronJob(
        cron_expr=cron_expr,
        prompt=prompt,
        required=required,
        line_no=line_no,
        source_path="/tmp/CRON.md",
        key=f"{cron_expr}\n{prompt}",
    )


def _make_oneshot(
    line="2026-08-25-18-00-00 Remind the operator about the hosting dispute",
    required=False,
    path="/tmp/CRON.md",
    line_no=1,
):
    """Build a one-shot CronJob exactly the way the parser would."""
    jobs = parse_cron_content(line + (" REQ" if required else "") + "\n", path)
    assert len(jobs) == 1
    job = jobs[0]
    assert job.kind == "oneshot"
    return CronJob(
        cron_expr=job.cron_expr,
        prompt=job.prompt,
        required=required,
        line_no=line_no,
        source_path=path,
        key=job.key,
        kind="oneshot",
        run_at=job.run_at,
        raw_line=job.raw_line,
    )


# ---------------------------------------------------------------------
# _evaluate_job: due / not-due
# ---------------------------------------------------------------------


def test_first_sighting_seeds_baseline_does_not_fire():
    h = _Harness(is_running=False)
    job = _make_job()
    now = datetime(2026, 7, 10, 9, 0)

    h._evaluate_job(job, now)

    assert h.injected_prompts == []
    assert h._cron_last_fired[job.key] == now


def test_due_job_fires_when_idle():
    h = _Harness(is_running=False)
    job = _make_job()
    # Seed baseline a minute ago; "* * * * *" means next minute from baseline
    baseline = datetime(2026, 7, 10, 9, 0, 0)
    h._cron_last_fired[job.key] = baseline
    now = baseline + timedelta(seconds=90)

    h._evaluate_job(job, now)

    assert len(h.injected_prompts) == 1
    assert "hello" in h.injected_prompts[0]
    assert h._cron_last_fired[job.key] == now


def test_not_due_job_does_not_fire():
    h = _Harness(is_running=False)
    job = _make_job(cron_expr="0 0 * * *")  # daily at midnight
    baseline = datetime(2026, 7, 10, 9, 0, 0)
    h._cron_last_fired[job.key] = baseline
    now = baseline + timedelta(minutes=5)  # not midnight yet

    h._evaluate_job(job, now)

    assert h.injected_prompts == []


# ---------------------------------------------------------------------
# Skip on busy
# ---------------------------------------------------------------------


def test_non_req_busy_job_is_silently_skipped():
    h = _Harness(is_running=True)
    job = _make_job(required=False)
    baseline = datetime(2026, 7, 10, 9, 0)
    h._cron_last_fired[job.key] = baseline
    now = baseline + timedelta(seconds=90)

    h._evaluate_job(job, now)

    assert h.injected_prompts == []
    assert h._pending_queue.items == []
    # No retry timer scheduled
    assert h.app.timers_started == []


# ---------------------------------------------------------------------
# REQ retry path
# ---------------------------------------------------------------------


def test_req_busy_job_schedules_retry(monkeypatch):
    _set_test_cron_config(monkeypatch, attempts=2, delay=5.0)
    h = _Harness(is_running=True)
    job = _make_job(required=True)
    baseline = datetime(2026, 7, 10, 9, 0)
    h._cron_last_fired[job.key] = baseline
    now = baseline + timedelta(seconds=90)

    h._evaluate_job(job, now)

    assert h.injected_prompts == []
    assert len(h.app.timers_started) == 1
    delay, _ = h.app.timers_started[0]
    assert delay == 5.0


def test_req_retry_fires_when_idle_by_callback(monkeypatch):
    _set_test_cron_config(monkeypatch, attempts=2, delay=5.0)
    h = _Harness(is_running=True)
    job = _make_job(required=True)
    baseline = datetime(2026, 7, 10, 9, 0)
    h._cron_last_fired[job.key] = baseline
    now = baseline + timedelta(seconds=90)

    h._evaluate_job(job, now)
    assert len(h.app.timers_started) == 1
    _, retry_cb = h.app.timers_started[0]

    # Agent finishes before retry fires
    h._is_running = False
    retry_cb()

    assert len(h.injected_prompts) == 1


def test_req_retry_exhausting_attempts_force_enqueues(monkeypatch):
    """After N retries with agent still busy, the prompt is enqueued."""
    _set_test_cron_config(monkeypatch, attempts=2, delay=5.0)
    h = _Harness(is_running=True)
    job = _make_job(required=True)
    baseline = datetime(2026, 7, 10, 9, 0)
    h._cron_last_fired[job.key] = baseline
    now = baseline + timedelta(seconds=90)

    h._evaluate_job(job, now)

    # attempts_remaining starts at 2 (config). Drive callbacks until the
    # prompt lands in the pending queue. Agent stays busy throughout.
    fired_retries = 0
    while h.app.timers_started and not h._pending_queue.items:
        cb = h.app.timers_started.pop(0)[1]
        fired_retries += 1
        cb()  # agent still busy

    assert fired_retries == 2  # initial + 1 retry from attempts=2
    assert h.injected_prompts == []
    assert len(h._pending_queue.items) == 1
    display, prompt = h._pending_queue.items[0]
    assert "queued" in display
    assert "hello" in prompt
    assert h.queue_display_updates >= 1


# ---------------------------------------------------------------------
# Config defaults
# ---------------------------------------------------------------------


def test_cron_config_rejects_invalid_values():
    from pydantic import ValidationError

    from kon.config import CronConfig

    with pytest.raises(ValidationError):
        CronConfig(poll_interval_seconds=0)
    with pytest.raises(ValidationError):
        CronConfig(required_retry_attempts=0)
    with pytest.raises(ValidationError):
        CronConfig(required_retry_delay_seconds=0)


def test_cron_config_defaults():
    cfg = get_config()
    assert cfg.cron.enabled is False
    assert cfg.cron.filename == "CRON.md"
    assert cfg.cron.poll_interval_seconds == 60.0
    assert cfg.cron.required_retry_attempts == 3
    assert cfg.cron.required_retry_delay_seconds == 60.0


# ---------------------------------------------------------------------
# One-shot entries: due / not due
# ---------------------------------------------------------------------


_DUE_NOW = datetime(2026, 8, 25, 18, 1, 0)


def test_oneshot_not_yet_due_does_nothing(tmp_path):
    f = tmp_path / "CRON.md"
    f.write_text("2026-12-01-09-00-00 future task\n", encoding="utf-8")
    h = _Harness(is_running=False)
    job = _make_oneshot("2026-12-01-09-00-00 future task", path=str(f))

    h._evaluate_job(job, datetime(2026, 8, 25, 18, 0))

    assert h.injected_prompts == []
    assert job.key not in h._cron_last_fired
    assert f.read_text(encoding="utf-8") == "2026-12-01-09-00-00 future task\n"


def test_oneshot_due_fires_on_first_sighting(tmp_path):
    """Unlike recurring crons, one-shots do not seed a first-sighting baseline.

    An entry whose time already passed (e.g. Eva was offline) fires on the
    first poll that sees it due — archiving guarantees it only fires once.
    """
    f = tmp_path / "CRON.md"
    line = "2026-08-25-18-00-00 Remind the operator about the hosting dispute"
    f.write_text(line + "\n", encoding="utf-8")
    h = _Harness(is_running=False)
    job = _make_oneshot(line, path=str(f))

    h._evaluate_job(job, _DUE_NOW)

    assert len(h.injected_prompts) == 1
    assert 'kind="oneshot"' in h.injected_prompts[0]
    assert "Remind the operator" in h.injected_prompts[0]
    assert "one-shot cron job" in h.injected_prompts[0]


def test_oneshot_delivered_archive_written(tmp_path):
    f = tmp_path / "CRON.md"
    line = "2026-08-25-18-00-00 Remind the operator about the hosting dispute REQ"
    f.write_text("# header\n" + line + "\n", encoding="utf-8")
    h = _Harness(is_running=False)
    job = _make_oneshot(
        "2026-08-25-18-00-00 Remind the operator about the hosting dispute",
        required=True,
        path=str(f),
    )

    h._evaluate_job(job, _DUE_NOW)

    content = f.read_text(encoding="utf-8")
    assert f"# {line}" in content
    assert ", delivered)" in content
    assert "# header" in content


def test_oneshot_archived_entry_never_reruns(tmp_path):
    """After archiving, the file parses to zero one-shot jobs."""
    f = tmp_path / "CRON.md"
    line = "2026-08-25-18-00-00 Remind the operator about the hosting dispute"
    f.write_text(line + "\n", encoding="utf-8")
    h = _Harness(is_running=False)
    job = _make_oneshot(line, path=str(f))
    h._evaluate_job(job, _DUE_NOW)

    reparsed = parse_cron_content(f.read_text(encoding="utf-8"), str(f))
    assert reparsed == []

    # And even re-evaluating the stale job object does nothing (guard).
    h._evaluate_job(job, _DUE_NOW + timedelta(minutes=5))
    assert len(h.injected_prompts) == 1


# ---------------------------------------------------------------------
# One-shot entries: busy / REQ / skip
# ---------------------------------------------------------------------


def test_oneshot_non_req_busy_is_skipped_and_archived(tmp_path):
    f = tmp_path / "CRON.md"
    line = "2026-08-25-18-00-00 Remind the operator about the hosting dispute"
    f.write_text(line + "\n", encoding="utf-8")
    h = _Harness(is_running=True)
    job = _make_oneshot(line, path=str(f))

    h._evaluate_job(job, _DUE_NOW)

    assert h.injected_prompts == []
    assert h._pending_queue.items == []
    assert h.app.timers_started == []  # no retry for non-REQ
    content = f.read_text(encoding="utf-8")
    assert f"# {line}" in content
    assert "# (skipped: agent busy)" in content


def test_oneshot_req_busy_retries_and_archives_delivered(tmp_path, monkeypatch):
    _set_test_cron_config(monkeypatch, attempts=2, delay=5.0)
    f = tmp_path / "CRON.md"
    line = "2026-08-26-09-30-00 Send morning status"
    f.write_text(line + " REQ\n", encoding="utf-8")
    h = _Harness(is_running=True)
    job = _make_oneshot(line, required=True, path=str(f))

    h._evaluate_job(job, datetime(2026, 8, 26, 9, 30, 5))
    assert len(h.app.timers_started) == 1
    assert ", delivered)" not in f.read_text(encoding="utf-8")

    # Agent goes idle before the retry fires
    h._is_running = False
    h.app.timers_started.pop(0)[1]()

    assert len(h.injected_prompts) == 1
    assert ", delivered)" in f.read_text(encoding="utf-8")


def test_oneshot_req_busy_exhausts_retries_and_archives_queued(tmp_path, monkeypatch):
    _set_test_cron_config(monkeypatch, attempts=2, delay=5.0)
    f = tmp_path / "CRON.md"
    line = "2026-08-26-09-30-00 Send morning status"
    f.write_text(line + " REQ\n", encoding="utf-8")
    h = _Harness(is_running=True)
    job = _make_oneshot(line, required=True, path=str(f))

    h._evaluate_job(job, datetime(2026, 8, 26, 9, 30, 5))

    while h.app.timers_started and not h._pending_queue.items:
        h.app.timers_started.pop(0)[1]()  # agent stays busy

    assert h.injected_prompts == []
    assert len(h._pending_queue.items) == 1
    content = f.read_text(encoding="utf-8")
    assert f"# {line}" in content
    assert ", queued)" in content


def test_oneshot_deferred_while_compacting(tmp_path):
    f = tmp_path / "CRON.md"
    line = "2026-08-25-18-00-00 Remind the operator about the hosting dispute"
    f.write_text(line + "\n", encoding="utf-8")
    h = _Harness(is_running=False)
    h._compacting = True
    job = _make_oneshot(line, path=str(f))

    h._evaluate_job(job, _DUE_NOW)

    # Deferred: nothing fired, nothing archived, entry stays active
    assert h.injected_prompts == []
    assert job.key not in h._cron_last_fired
    assert f.read_text(encoding="utf-8") == line + "\n"

    # Compaction ends: the next poll resolves it normally
    h._compacting = False
    h._evaluate_job(job, _DUE_NOW)
    assert len(h.injected_prompts) == 1
    assert ", delivered)" in f.read_text(encoding="utf-8")


@pytest.mark.skipif(
    os.getuid() == 0, reason="chmod 0444 cannot stop root: precondition needs a non-root CI seat"
)
def test_oneshot_no_refire_within_session_when_archive_fails(tmp_path):
    """If the archive write fails, the in-memory guard prevents re-firing."""
    f = tmp_path / "CRON.md"
    line = "2026-08-25-18-00-00 Remind the operator about the hosting dispute"
    f.write_text(line + "\n", encoding="utf-8")
    f.chmod(0o444)
    h = _Harness(is_running=False)
    job = _make_oneshot(line, path=str(f))

    try:
        h._evaluate_job(job, _DUE_NOW)
        h._evaluate_job(job, _DUE_NOW + timedelta(minutes=1))
    finally:
        f.chmod(0o644)

    assert len(h.injected_prompts) == 1
    assert f.read_text(encoding="utf-8") == line + "\n"  # untouched
