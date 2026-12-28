"""Tests for IPCMixin: the bridge between the IPC server and Kon's queues."""

from __future__ import annotations

import asyncio
from collections import deque
from pathlib import Path
from typing import Any

import pytest

from kon.context import list_messages
from kon.ipc.protocol import IncomingMessage
from kon.ipc.server import IPCServer
from kon.ui.ipc_mixin import IPCMixin
from kon.ui.queue_ui import QueuedPrompt
from kon.ui.widgets import QueueDisplay


class _FakeChat:
    def __init__(self) -> None:
        self.messages: list[str] = []
        self.statuses: list[str] = []

    def add_user_message(self, content, **kw):
        self.messages.append(content)

    def add_info_message(self, message, error=False, warning=False):
        self.messages.append(message)

    def show_status(self, message: str) -> None:
        self.statuses.append(message)


class _Harness(IPCMixin):
    """Concrete IPCMixin with all dependencies faked."""

    def __init__(self, is_running: bool = False, cwd: str | None = None):
        self._is_running = is_running
        self._compacting = False
        self._cwd = cwd if cwd is not None else "/tmp/harness"
        self._pending_queue: deque[QueuedPrompt] = deque(maxlen=QueueDisplay.MAX_QUEUE)
        self._steer_queue: deque[QueuedPrompt] = deque(maxlen=QueueDisplay.MAX_QUEUE)
        self._ipc_server = None
        self._ipc_server_task = None
        self._steer_event: asyncio.Event | None = None
        self._cancel_event: asyncio.Event | None = None
        self._current_block_type: str | None = None
        self.chat = _FakeChat()
        self.run_worker_calls: list[Any] = []
        self.queue_display_updates = 0

    def query_one(self, selector, widget_type=None):
        return self.chat

    def run_worker(self, coro, exclusive=False):
        self.run_worker_calls.append(coro)

    def _run_agent(self, prompt):
        return _RecordedCoroutine(prompt)

    def _update_queue_display(self):
        self.queue_display_updates += 1

    # Standalone IPCMixin harness — no LaterMixin composed.
    def _reset_later_budget(self):
        pass


class _RecordedCoroutine:
    def __init__(self, prompt):
        self.prompt = prompt

    def __await__(self):
        if False:
            yield  # pragma: no cover
        return self.prompt


def _make_message(priority: str = "pending", prompt: str = "hello") -> IncomingMessage:
    return IncomingMessage(
        type="message",
        raw={"type": "message", "prompt": prompt, "priority": priority},
        body=b'{"type":"message"}',
    )


def _make_req_message(
    priority: str = "pending", prompt: str = "hello", timeout: float | None = None
) -> IncomingMessage:
    raw: dict[str, Any] = {"type": "message", "prompt": prompt, "priority": priority, "req": True}
    if timeout is not None:
        raw["timeout"] = timeout
    return IncomingMessage(type="message", raw=raw, body=b'{"type":"message"}')


pytestmark = pytest.mark.asyncio


async def test_pending_message_when_idle_kicks_off_run():
    h = _Harness(is_running=False)
    msg = _make_message(priority="pending", prompt="hello idle")

    response = await h._handle_ipc_message(msg)
    assert isinstance(response, dict)

    # _handle_ipc_message returns the handler payload (no "ok" key; that's
    # added by the server wrapper). Verify side-effects via the harness.
    assert response["running"] is True
    assert len(h.run_worker_calls) == 1  # _run_agent was called
    assert any("IPC" in m for m in h.chat.messages)  # display shown in chat


async def test_pending_message_when_busy_enqueues():
    h = _Harness(is_running=True)
    msg = _make_message(priority="pending", prompt="deferred")

    await h._handle_ipc_message(msg)

    assert len(h._pending_queue) == 1
    prompt = h._pending_queue[0][1]
    assert prompt == "deferred"
    assert h.queue_display_updates == 1
    assert len(h.run_worker_calls) == 0  # not started; agent is busy


async def test_steer_message_sets_steer_event():
    h = _Harness(is_running=True)
    h._steer_event = asyncio.Event()
    msg = _make_message(priority="steer", prompt="interrupt!")

    await h._handle_ipc_message(msg)

    assert len(h._steer_queue) == 1
    prompt = h._steer_queue[0][1]
    assert prompt == "interrupt!"
    assert h._steer_event.is_set()  # event was signaled
    assert h.queue_display_updates == 1


async def test_steer_message_when_idle_kicks_off_run():
    """Regression (wedged steer): a steer for an idle agent must DELIVER.

    Steer used to queue unconditionally, but nothing drains _steer_queue
    while the agent is idle — the message sat wedged until the next normal
    message started (and finished) a run, surfacing only after that
    unrelated message. Steering an idle agent is a no-op, so delivery is
    what matters: kick a fresh run, exactly like the REQ idle path and the
    pending idle path already did.
    """
    h = _Harness(is_running=False)
    h._steer_event = None  # idle: no run loop alive, no event exists
    msg = _make_message(priority="steer", prompt="idle steer")

    await h._handle_ipc_message(msg)

    # Delivered as a fresh run, not wedged in the queue.
    assert len(h._steer_queue) == 0
    assert len(h.run_worker_calls) == 1
    assert h.run_worker_calls[0].prompt == "idle steer"
    assert h._is_running is True


async def test_steer_message_when_compacting_still_queues():
    """Steer during compaction queues without signalling the event
    (the run loop drains it after compaction; signalling mid-compaction
    corrupts the post-compaction continue path)."""
    h = _Harness(is_running=True)
    h._compacting = True
    h._steer_event = asyncio.Event()
    msg = _make_message(priority="steer", prompt="wait for me")

    await h._handle_ipc_message(msg)

    assert len(h._steer_queue) == 1
    assert not h._steer_event.is_set()  # deliberately not signalled
    assert len(h.run_worker_calls) == 0


async def test_later_message_stored_in_inbox(tmp_path):
    from kon.context import count_messages

    h = _Harness(is_running=False, cwd=str(tmp_path))
    msg1 = _make_message(priority="later", prompt="first buffered")
    msg2 = _make_message(priority="later", prompt="second buffered")

    await h._handle_ipc_message(msg1)
    await h._handle_ipc_message(msg2)

    # One file per message in INBOX.d/, nothing queued, no run started.
    assert count_messages(str(tmp_path)) == 2
    contents = sorted(p.read_text(encoding="utf-8") for p in list_messages(str(tmp_path)))
    assert contents == ["first buffered\n", "second buffered\n"]
    assert len(h._pending_queue) == 0
    assert len(h.run_worker_calls) == 0
    assert any("INBOX.d" in m for m in h.chat.messages)


async def test_later_message_never_enters_context_even_when_busy(tmp_path):
    from kon.context import count_messages

    h = _Harness(is_running=True, cwd=str(tmp_path))
    msg = _make_message(priority="later", prompt="busy-time note")

    await h._handle_ipc_message(msg)

    assert count_messages(str(tmp_path)) == 1
    assert len(h._pending_queue) == 0
    assert len(h._steer_queue) == 0
    assert len(h.run_worker_calls) == 0


async def test_status_message_returns_running_state(tmp_path):
    from kon.context import store_message

    store_message(str(tmp_path), "x")
    store_message(str(tmp_path), "y")
    h = _Harness(is_running=True, cwd=str(tmp_path))
    h._pending_queue.append(("a", "b"))
    msg = IncomingMessage(type="status", raw={"type": "status"}, body=b"")

    response = await h._handle_ipc_message(msg)
    assert isinstance(response, dict)

    # Status handler payload (server wraps with ok_response); "later" is
    # the number of messages waiting in INBOX.d/.
    assert response["running"] is True
    assert response["queue"] == 1
    assert response["later"] == 2


async def test_pending_queue_overflow_drops_gracefully():
    h = _Harness(is_running=True)
    # Fill the queue
    for i in range(QueueDisplay.MAX_QUEUE):
        h._pending_queue.append((f"d{i}", f"p{i}"))

    msg = _make_message(priority="pending", prompt="overflow")
    await h._handle_ipc_message(msg)

    # Queue still at MAX, no growth
    assert len(h._pending_queue) == QueueDisplay.MAX_QUEUE
    # Last item is NOT our overflow
    last_prompt = h._pending_queue[-1][1]
    assert last_prompt != "overflow"


async def test_unknown_message_type_returns_ok_noop():
    """Forward-compat: unknown types ack but don't act."""
    h = _Harness(is_running=False)
    msg = IncomingMessage(
        type="future_thing", raw={"type": "future_thing"}, body=b'{"type":"future_thing"}'
    )

    # Handler returns empty dict (server wraps with ok_response)
    response = await h._handle_ipc_message(msg)

    assert response == {}  # no-op payload
    assert len(h.run_worker_calls) == 0
    assert len(h._pending_queue) == 0


# -----------------------------------------------------------------------
# REQ delivery semantics (PRD-001)
# -----------------------------------------------------------------------


async def test_req_message_when_idle_delivers_immediately():
    h = _Harness(is_running=False)
    msg = _make_req_message(priority="steer", prompt="must arrive")

    response = await h._handle_ipc_message(msg)
    assert isinstance(response, dict)

    # REQ + idle: delivered as a fresh run even for steer priority — steering
    # an idle agent is a no-op, delivery is what REQ guarantees.
    assert response["delivered"] is True
    assert response["forced"] is False
    assert response["waited"] == 0.0
    assert len(h.run_worker_calls) == 1
    assert len(h._steer_queue) == 0


async def test_req_message_waits_for_idle_then_delivers():
    h = _Harness(is_running=True)
    msg = _make_req_message(priority="pending", prompt="wait for me", timeout=2.0)

    async def _finish_run_soon() -> None:
        await asyncio.sleep(0.15)
        h._is_running = False

    finished = asyncio.create_task(_finish_run_soon())
    response = await h._handle_ipc_message(msg)
    await finished
    assert isinstance(response, dict)

    assert response["delivered"] is True
    assert response["forced"] is False
    assert response["waited"] > 0.0
    assert len(h.run_worker_calls) == 1  # kicked off after the wait
    assert len(h._pending_queue) == 0  # never queued


async def test_req_message_waits_through_compaction():
    h = _Harness(is_running=False)
    h._compacting = True
    msg = _make_req_message(priority="pending", prompt="wait", timeout=2.0)

    async def _finish_compaction_soon() -> None:
        await asyncio.sleep(0.15)
        h._compacting = False

    finished = asyncio.create_task(_finish_compaction_soon())
    response = await h._handle_ipc_message(msg)
    await finished
    assert isinstance(response, dict)

    assert response["delivered"] is True
    assert len(h.run_worker_calls) == 1


async def test_req_timeout_pending_force_enqueues():
    h = _Harness(is_running=True)
    msg = _make_req_message(priority="pending", prompt="too slow", timeout=0.1)

    response = await h._handle_ipc_message(msg)
    assert isinstance(response, dict)

    # Timeout while busy: pending delivers anyway (force-enqueue)
    assert response["delivered"] is True
    assert response["forced"] is True
    assert "force-enqueued" in response["reason"]
    assert len(h._pending_queue) == 1
    assert h._pending_queue[0][1] == "too slow"
    assert len(h.run_worker_calls) == 0


async def test_req_timeout_steer_force_steers():
    h = _Harness(is_running=True)
    h._steer_event = asyncio.Event()
    msg = _make_req_message(priority="steer", prompt="interrupt eventually", timeout=0.1)

    response = await h._handle_ipc_message(msg)
    assert isinstance(response, dict)

    assert response["delivered"] is True
    assert response["forced"] is True
    assert "force-steered" in response["reason"]
    assert len(h._steer_queue) == 1
    assert h._steer_event.is_set()  # interrupts the active run


async def test_req_later_stores_in_inbox_without_waiting(tmp_path):
    from kon.context import count_messages

    # REQ + later: storage is filesystem-based, so no idle wait and no
    # skip-on-timeout — the message lands in INBOX.d/ immediately.
    h = _Harness(is_running=True, cwd=str(tmp_path))
    msg = _make_req_message(priority="later", prompt="keep me", timeout=0.1)

    response = await h._handle_ipc_message(msg)
    assert isinstance(response, dict)

    assert response["delivered"] is True
    assert response["stored"] is True
    assert "INBOX.d" in response["reason"]
    assert count_messages(str(tmp_path)) == 1
    assert list_messages(str(tmp_path))[0].read_text(encoding="utf-8") == "keep me\n"
    assert len(h.run_worker_calls) == 0


async def test_req_timeout_when_queue_full_reports_drop():
    h = _Harness(is_running=True)
    for i in range(QueueDisplay.MAX_QUEUE):
        h._pending_queue.append((f"d{i}", f"p{i}"))
    msg = _make_req_message(priority="pending", prompt="no room", timeout=0.1)

    response = await h._handle_ipc_message(msg)
    assert isinstance(response, dict)

    assert response["delivered"] is False
    assert response["dropped"] is True
    assert "queue full" in response["reason"]
    assert len(h._pending_queue) == QueueDisplay.MAX_QUEUE


# -----------------------------------------------------------------------
# Subscriptions (PRD-001)
# -----------------------------------------------------------------------


class _FakeSubscriberServer(IPCServer):
    """Records published events; a real IPCServer with a stubbed publish."""

    def __init__(self) -> None:
        async def noop_handler(msg: IncomingMessage) -> dict[str, Any]:
            return {}

        super().__init__(noop_handler, Path("/dev/null"))
        self.published: list[tuple[str, dict[str, Any] | None]] = []

    def publish(self, event: str, payload: dict[str, Any] | None = None) -> int:
        self.published.append((event, payload))
        return 1


async def test_subscribe_returns_subscription_marker():
    from kon.ipc.protocol import Subscription

    h = _Harness()
    msg = IncomingMessage(type="subscribe", raw={"type": "subscribe"}, body=b"")

    result = await h._handle_ipc_message(msg)

    assert isinstance(result, Subscription)
    assert result.events is None  # no filter = all events


async def test_subscribe_with_filter_returns_frozen_event_set():
    from kon.ipc.protocol import Subscription

    h = _Harness()
    msg = IncomingMessage(
        type="subscribe",
        raw={"type": "subscribe", "events": ["agent_end", "agent_idle"]},
        body=b"",
    )

    result = await h._handle_ipc_message(msg)

    assert isinstance(result, Subscription)
    assert result.events == frozenset({"agent_end", "agent_idle"})


async def test_subscribe_rejected_when_events_disabled(monkeypatch):
    from kon import config

    monkeypatch.setattr(config.ipc, "events", False)
    h = _Harness()
    msg = IncomingMessage(type="subscribe", raw={"type": "subscribe"}, body=b"")

    with pytest.raises(Exception) as exc_info:
        await h._handle_ipc_message(msg)
    assert "disabled" in str(exc_info.value)


async def test_ipc_message_receipt_is_published():
    server = _FakeSubscriberServer()
    h = _Harness()
    h._ipc_server = server

    await h._handle_ipc_message(_make_message(priority="pending", prompt="hi"))

    # The idle-kick also publishes agent_busy; the receipt event must follow it.
    names = [e for e, _ in server.published]
    assert names == ["agent_busy", "ipc_message"]
    receipt = server.published[-1][1]
    assert receipt is not None
    assert receipt["priority"] == "pending"
    assert receipt["req"] is False
    assert receipt["cwd"] == "/tmp/harness"


async def test_publish_ipc_event_noops_without_server():
    h = _Harness()
    assert h._publish_ipc_event("agent_idle", {}) == 0  # no crash, no-op


async def test_publish_ipc_agent_event_serialises_and_pushes():
    from kon.core.types import StopReason
    from kon.events import AgentEndEvent

    server = _FakeSubscriberServer()
    h = _Harness()
    h._ipc_server = server

    h._publish_ipc_agent_event(AgentEndEvent(stop_reason=StopReason.STOP, total_turns=2))
    h._publish_ipc_agent_event("not an event")  # ignored

    assert len(server.published) == 1
    name, payload = server.published[0]
    assert name == "agent_end"
    assert payload is not None
    assert payload["stop_reason"] == "stop"
    assert payload["total_turns"] == 2


async def test_publish_ipc_state_event_reflects_running_state():
    server = _FakeSubscriberServer()
    h = _Harness(is_running=True)
    h._ipc_server = server

    h._publish_ipc_state_event()
    h._is_running = False
    h._publish_ipc_state_event()

    assert [e for e, _ in server.published] == ["agent_busy", "agent_idle"]


async def test_setup_ipc_threads_socket_mode_and_group(monkeypatch, tmp_path):
    """_setup_ipc passes ipc.socket_mode / ipc.socket_group into the IPCServer."""
    from kon import Config, set_config
    from kon.ipc.server import get_socket_path

    set_config(
        Config(
            {
                "ipc": {
                    "enabled": True,
                    "socket_mode": "0660",
                    # deliberately nonexistent: threading is what's under
                    # test here, and the fallback path must not raise either
                    "socket_group": "eva-no-such-group-xyz",
                }
            }
        )
    )
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))

    h = _Harness()
    h._setup_ipc()
    try:
        await asyncio.sleep(0.05)  # let the server task bind
        server = h._ipc_server
        assert server is not None
        assert server._mode == 0o660
        assert server._group == "eva-no-such-group-xyz"
        # Missing group → tolerant fallback: start() survives, chgrp is
        # skipped, and the explicitly configured mode still applies.
        socket_path = get_socket_path()
        assert socket_path.exists()
        assert socket_path.stat().st_mode & 0o777 == 0o660
    finally:
        await h._stop_ipc()


async def test_setup_ipc_default_mode_is_0600(monkeypatch, tmp_path):
    from kon import Config, set_config
    from kon.ipc.server import get_socket_path

    set_config(Config({"ipc": {"enabled": True}}))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))

    h = _Harness()
    h._setup_ipc()
    try:
        await asyncio.sleep(0.05)
        server = h._ipc_server
        assert server is not None
        assert server._mode == 0o600
        assert server._group is None
        assert get_socket_path().stat().st_mode & 0o777 == 0o600
    finally:
        await h._stop_ipc()


# -----------------------------------------------------------------------
# Interrupt (abort the running turn — the remote ESC)
# -----------------------------------------------------------------------


def _make_runtime(session) -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(
        session=session,
        agent=None,
        provider=None,
        model="mock",
        current_window_usage_tokens=lambda: 0,
    )


async def test_interrupt_sets_cancel_flag_and_notice(tmp_path):
    from kon.session import Session

    session = Session.in_memory()
    h = _Harness(is_running=True)
    h._cancel_event = asyncio.Event()
    h._runtime = _make_runtime(session)
    msg = IncomingMessage(
        type="interrupt",
        raw={"type": "interrupt", "principal": "lounge", "reason": "operator needs the agent"},
        body=b'{"type":"interrupt"}',
    )

    response = await h._handle_ipc_message(msg)
    assert isinstance(response, dict)

    assert response["interrupted"] is True
    assert response["principal"] == "lounge"
    assert h._cancel_event.is_set()  # the abort flag the turn loop races on
    assert h._interrupt_requested is True  # covers the between-turns race
    assert h._ipc_interrupt_notice == "[interrupted by lounge]"
    assert any("lounge" in s for s in h.chat.statuses)


async def test_interrupt_persists_audit_entry(tmp_path):
    from kon.session import CustomMessageEntry, Session

    session = Session.in_memory()
    h = _Harness(is_running=True)
    h._cancel_event = asyncio.Event()
    h._runtime = _make_runtime(session)
    h._current_block_type = "tool_call"
    msg = IncomingMessage(
        type="interrupt",
        raw={"type": "interrupt", "principal": "watchdog", "reason": "stalled"},
        body=b"",
    )

    await h._handle_ipc_message(msg)

    audits = [
        e
        for e in session.entries
        if isinstance(e, CustomMessageEntry) and e.custom_type == "ipc_interrupt"
    ]
    assert len(audits) == 1
    entry = audits[0]
    assert entry.details is not None
    assert entry.details["principal"] == "watchdog"
    assert entry.details["reason"] == "stalled"
    assert entry.details["in_flight"] == {"block": "tool_call"}
    assert entry.details["session_id"] == session.id
    assert not entry.display  # audit record, not chat content


async def test_interrupt_without_principal_falls_back_to_peer(tmp_path):
    from kon.session import Session

    session = Session.in_memory()
    h = _Harness(is_running=True)
    h._cancel_event = asyncio.Event()
    h._runtime = _make_runtime(session)
    msg = IncomingMessage(
        type="interrupt", raw={"type": "interrupt"}, body=b"", peer="alice (pid 4242)"
    )

    response = await h._handle_ipc_message(msg)
    assert isinstance(response, dict)

    assert response["principal"] == "alice (pid 4242)"
    assert h._ipc_interrupt_notice == "[interrupted by alice (pid 4242)]"


async def test_interrupt_when_idle_is_structured_error():
    h = _Harness(is_running=False)
    msg = IncomingMessage(type="interrupt", raw={"type": "interrupt"}, body=b"")

    from kon.ipc.protocol import IPCClientError

    with pytest.raises(IPCClientError) as exc_info:
        await h._handle_ipc_message(msg)
    assert "not running" in str(exc_info.value)


async def test_interrupt_publishes_ipc_interrupt_event():
    from kon.session import Session

    session = Session.in_memory()
    server = _FakeSubscriberServer()
    h = _Harness(is_running=True)
    h._cancel_event = asyncio.Event()
    h._runtime = _make_runtime(session)
    h._ipc_server = server
    msg = IncomingMessage(
        type="interrupt", raw={"type": "interrupt", "principal": "pulse"}, body=b""
    )

    await h._handle_ipc_message(msg)

    names = [e for e, _ in server.published]
    assert "ipc_interrupt" in names
    payload = server.published[-1][1]
    assert payload is not None
    assert payload["principal"] == "pulse"
    assert payload["cwd"] == "/tmp/harness"


async def test_interrupt_without_runtime_session_still_interrupts():
    """A harness without a runtime (or without a session) must still abort."""
    h = _Harness(is_running=True)
    h._cancel_event = asyncio.Event()
    h._runtime = _make_runtime(None)
    msg = IncomingMessage(type="interrupt", raw={"type": "interrupt"}, body=b"")

    response = await h._handle_ipc_message(msg)
    assert isinstance(response, dict)

    assert response["interrupted"] is True
    assert h._cancel_event.is_set()
