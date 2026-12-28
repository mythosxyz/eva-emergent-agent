"""Tests for the decoupling of IPC 'later' messages from the heartbeat.

Later messages now live in INBOX.d/ (bounded filesystem storage) and are
announced by the LATER pulse — see test_later_system.py. The heartbeat must
not drain, inline, or otherwise attach them.
"""

from __future__ import annotations

import asyncio
from pathlib import Path


def _write_heartbeat(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


class _FakeChat:
    def add_user_message(self, content, **kw):
        pass


def _make_combined(tmp_path: Path):
    from kon.ui.heartbeat import HeartbeatMixin

    class _Combined(HeartbeatMixin):
        def __init__(self, is_running: bool = False):
            self._is_running = is_running
            self._compacting = False
            self._cwd = str(tmp_path)
            self.run_worker_calls = []
            self._prompt_capture: list[str] = []

        def query_one(self, *a, **kw):
            return _FakeChat()

        def run_worker(self, coro, exclusive=False):
            self.run_worker_calls.append(coro)

        async def _run_agent(self, prompt):
            self._prompt_capture.append(prompt)

        # Standalone HeartbeatMixin harness — no LaterMixin composed.
        def _reset_later_budget(self):
            pass

    return _Combined


def test_heartbeat_prompt_has_no_later_content(tmp_path, monkeypatch):
    """INBOX.d messages are NOT inlined into the heartbeat prompt."""
    monkeypatch.setenv("HOME", str(tmp_path))
    _write_heartbeat(tmp_path / "HEARTBEAT.md", "# Tasks\ndo thing\n")

    from kon.context import store_message
    from kon.ui.heartbeat import HeartbeatMixin

    store_message(str(tmp_path), "a secret later message")

    h = _make_combined(tmp_path)()
    HeartbeatMixin._fire_heartbeat_idle(h)

    assert len(h.run_worker_calls) == 1
    asyncio.run(h.run_worker_calls[0])
    prompt = h._prompt_capture[0]
    assert "<heartbeat" in prompt
    # The heartbeat carries only HEARTBEAT.md content — bounded by design.
    assert "a secret later message" not in prompt
    assert "INBOX.d" not in prompt
    assert "Buffered messages" not in prompt


def test_heartbeat_without_inbox_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    _write_heartbeat(tmp_path / "HEARTBEAT.md", "# Tasks\ndo thing\n")

    from kon.ui.heartbeat import HeartbeatMixin

    h = _make_combined(tmp_path)()
    HeartbeatMixin._fire_heartbeat_idle(h)

    asyncio.run(h.run_worker_calls[0])
    assert len(h._prompt_capture) == 1
    assert "Buffered messages" not in h._prompt_capture[0]


def test_heartbeat_skips_when_running(tmp_path, monkeypatch):
    """Heartbeat doesn't fire while the agent is busy; INBOX.d is untouched."""
    monkeypatch.setenv("HOME", str(tmp_path))
    _write_heartbeat(tmp_path / "HEARTBEAT.md", "# Tasks\n")

    from kon.context import count_messages, store_message
    from kon.ui.heartbeat import HeartbeatMixin

    store_message(str(tmp_path), "stays stored")

    class _Busy(HeartbeatMixin):
        _is_running = True
        _compacting = False

        def __init__(self, cwd: str):
            self._cwd = cwd
            self.run_worker_calls = []

        def query_one(self, *a, **kw):
            raise AssertionError("should not be called when running")

        def run_worker(self, coro, exclusive=False):
            raise AssertionError("should not run when busy")

    h = _Busy(str(tmp_path))
    HeartbeatMixin._fire_heartbeat_idle(h)

    # Storage is intact — the later pulse owns delivery, not the heartbeat.
    assert count_messages(str(tmp_path)) == 1
