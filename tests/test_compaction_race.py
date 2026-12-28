"""Regression tests for the compaction race condition.

Verifies that heartbeat/cron/ipc cannot interrupt or run concurrently with
either manual (/compact) or in-loop compaction. The original bug: manual
/compact used exclusive=False and didn't set _is_running or _compacting,
so heartbeat could fire its own exclusive worker, kill the compaction
worker, and interleave its prompt onto a different llama.cpp request.
"""

from __future__ import annotations

import asyncio
from collections import deque
from typing import Any
from unittest.mock import MagicMock

import pytest

from kon.context.cron import CronJob
from kon.ui.cron import CronMixin
from kon.ui.heartbeat import HeartbeatMixin
from kon.ui.ipc_mixin import IPCMixin
from kon.ui.widgets import QueueDisplay

# ---------------------------------------------------------------------
# Heartbeat regression
# ---------------------------------------------------------------------


def test_heartbeat_bails_during_manual_compaction(tmp_path, monkeypatch):
    """Heartbeat must not fire when _compacting=True (manual /compact path)."""
    monkeypatch.setenv("HOME", str(tmp_path))
    # Provide a HEARTBEAT.md so find_heartbeat would otherwise succeed
    (tmp_path / "HEARTBEAT.md").write_text("# tick\ndo thing\n", encoding="utf-8")

    fired: list[str] = []

    class _H(HeartbeatMixin):
        def __init__(self):
            self._is_running = False
            self._compacting = True  # the bug condition
            self._cwd = str(tmp_path)

        def query_one(self, *a, **kw):
            class _C:
                def add_user_message(self, *a, **kw):
                    fired.append("user_msg")

            return _C()

        def run_worker(self, coro, exclusive=False):
            fired.append("worker_started")

        async def _run_agent(self, prompt):
            fired.append("agent_run")

    h = _H()
    HeartbeatMixin._fire_heartbeat_idle(h)

    assert fired == [], f"heartbeat must not fire during compaction, got: {fired}"


# ---------------------------------------------------------------------
# Cron regression
# ---------------------------------------------------------------------


def _make_cron_job(required=False) -> CronJob:
    return CronJob(
        cron_expr="* * * * *",
        prompt="hello",
        required=required,
        line_no=1,
        source_path="/tmp/CRON.md",
        key="* * * * *\nhello",
    )


def test_cron_skips_when_compacting():
    """Cron must drop the tick (no enqueue, no inject) when _compacting=True."""

    class _FakeQueue:
        def __init__(self):
            self.items = []

        def append(self, item):
            self.items.append(item)

        def __len__(self):
            return len(self.items)

    class _H(CronMixin):
        def __init__(self):
            self._is_running = False
            self._compacting = True  # the bug condition
            self._cwd = "/tmp"
            self._pending_queue = _FakeQueue()
            self.injected_prompts: list[str] = []

        def run_worker(self, coro, exclusive=False):
            pass

        async def _run_agent(self, prompt):
            self.injected_prompts.append(prompt)

        def _update_queue_display(self):
            pass

        # Standalone IPCMixin/CronMixin harness — no LaterMixin composed.
        def _reset_later_budget(self):
            pass

    h = _H()
    job = _make_cron_job(required=False)
    h._fire_cron_job(job)

    assert h.injected_prompts == []
    assert h._pending_queue.items == []


def test_cron_req_also_skips_when_compacting():
    """REQ jobs must also skip when compacting — queueing into a state
    we're reshaping is unsafe."""

    class _FakeQueue:
        def __init__(self):
            self.items = []

        def append(self, item):
            self.items.append(item)

        def __len__(self):
            return len(self.items)

    class _H(CronMixin):
        def __init__(self):
            self._is_running = False
            self._compacting = True
            self._cwd = "/tmp"
            self._pending_queue = _FakeQueue()
            self.injected_prompts: list[str] = []
            # cron retry state
            self._cron_retry_timers = {}

        @property
        def app(self):
            class _A:
                def set_timer(self, delay, cb):
                    return MagicMock()

            return _A()

        def run_worker(self, coro, exclusive=False):
            pass

        async def _run_agent(self, prompt):
            self.injected_prompts.append(prompt)

        def _update_queue_display(self):
            pass

        # Standalone IPCMixin/CronMixin harness — no LaterMixin composed.
        def _reset_later_budget(self):
            pass

    h = _H()
    job = _make_cron_job(required=True)
    h._fire_cron_job(job)

    assert h.injected_prompts == []
    assert h._pending_queue.items == []


# ---------------------------------------------------------------------
# IPC regression
# ---------------------------------------------------------------------


class _FakeChat:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def add_user_message(self, content, **kw):
        self.messages.append(content)

    def add_info_message(self, message, error=False, warning=False):
        self.messages.append(message)


@pytest.mark.asyncio
async def test_ipc_pending_enqueues_but_does_not_run_during_compaction():
    """IPC pending during compaction must enqueue, not kick off a worker."""

    class _H(IPCMixin):
        def __init__(self):
            self._is_running = False
            self._compacting = True  # the bug condition
            self._pending_queue = deque(maxlen=QueueDisplay.MAX_QUEUE)
            self._steer_queue = deque(maxlen=QueueDisplay.MAX_QUEUE)
            self._steer_event = asyncio.Event()
            self.run_worker_calls: list[Any] = []
            self.queue_display_updates = 0
            self.chat = _FakeChat()

        def query_one(self, selector, widget_type=None):
            return self.chat

        def run_worker(self, coro, exclusive=False):
            self.run_worker_calls.append(coro)

        async def _run_agent(self, prompt):
            pass

        def _update_queue_display(self):
            self.queue_display_updates += 1

        # Standalone IPCMixin harness — no LaterMixin composed.
        def _reset_later_budget(self):
            pass

    from kon.ipc.protocol import IncomingMessage

    h = _H()
    msg = IncomingMessage(
        type="message",
        raw={"type": "message", "prompt": "during compact", "priority": "pending"},
        body=b"",
    )

    await h._handle_ipc_message(msg)

    # Enqueued for delivery after compaction
    assert len(h._pending_queue) == 1
    item = h._pending_queue[0]
    prompt = item[1]
    assert prompt == "during compact"
    # No worker started — critical assertion
    assert h.run_worker_calls == []


@pytest.mark.asyncio
async def test_ipc_steer_does_not_signal_event_during_compaction():
    """IPC steer during compaction must enqueue but NOT set _steer_event.

    Setting _steer_event would cause the loop's steer-break at loop.py:207
    to fire after compaction completes, killing the synthetic continue turn.
    """

    class _H(IPCMixin):
        def __init__(self):
            self._is_running = True
            self._compacting = True  # in-loop compaction
            self._pending_queue = deque(maxlen=QueueDisplay.MAX_QUEUE)
            self._steer_queue = deque(maxlen=QueueDisplay.MAX_QUEUE)
            self._steer_event = asyncio.Event()
            self.chat = _FakeChat()

        def query_one(self, selector, widget_type=None):
            return self.chat

        def run_worker(self, coro, exclusive=False):
            pass

        async def _run_agent(self, prompt):
            pass

        def _update_queue_display(self):
            pass

        # Standalone IPCMixin/CronMixin harness — no LaterMixin composed.
        def _reset_later_budget(self):
            pass

    from kon.ipc.protocol import IncomingMessage

    h = _H()
    msg = IncomingMessage(
        type="message",
        raw={"type": "message", "prompt": "interrupt!", "priority": "steer"},
        body=b"",
    )

    await h._handle_ipc_message(msg)

    # Queued for delivery after compaction completes
    assert len(h._steer_queue) == 1
    # Critical: event was NOT set
    assert h._steer_event is not None and h._steer_event.is_set() is False


@pytest.mark.asyncio
async def test_ipc_steer_signals_event_when_not_compacting():
    """Sanity: steer signals normally when not compacting."""
    from kon.ipc.protocol import IncomingMessage

    class _H(IPCMixin):
        def __init__(self):
            self._is_running = True
            self._compacting = False
            self._pending_queue = deque(maxlen=QueueDisplay.MAX_QUEUE)
            self._steer_queue = deque(maxlen=QueueDisplay.MAX_QUEUE)
            self._steer_event = asyncio.Event()
            self.chat = _FakeChat()

        def query_one(self, selector, widget_type=None):
            return self.chat

        def run_worker(self, coro, exclusive=False):
            pass

        async def _run_agent(self, prompt):
            pass

        def _update_queue_display(self):
            pass

        # Standalone IPCMixin/CronMixin harness — no LaterMixin composed.
        def _reset_later_budget(self):
            pass

    h = _H()
    msg = IncomingMessage(
        type="message",
        raw={"type": "message", "prompt": "interrupt!", "priority": "steer"},
        body=b"",
    )

    await h._handle_ipc_message(msg)

    assert len(h._steer_queue) == 1
    assert h._steer_event is not None and h._steer_event.is_set() is True
