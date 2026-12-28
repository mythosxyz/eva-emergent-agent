"""Tests for IPC provenance: the receipts the TUI enjoyed but
the agent never got.

Three layers are pinned here:

- ``kon.ipc.provenance`` — the header grammar itself (who / where / kernel
  receipt, fallback rules, never an empty ritual).
- The wire — ``sender`` / ``room`` parse off ``message`` payloads and ride
  ``build_send_payload`` / ``eva ipc send``.
- The pathing — the mixin composes the agent-visible prompt (run, queue,
  INBOX.d store) with the header while the TUI-facing display stays raw,
  and ``ipc_message`` events carry ``sender``/``room`` when declared.
"""

from __future__ import annotations

import asyncio
import json
from collections import deque
from typing import Any

import pytest

from kon.context import list_messages
from kon.ipc.client import build_send_payload
from kon.ipc.protocol import IncomingMessage, parse_message
from kon.ipc.provenance import compose_agent_prompt, provenance_header
from kon.ui.ipc_mixin import IPCMixin
from kon.ui.queue_ui import QueuedPrompt
from kon.ui.widgets import QueueDisplay

# ---------------------------------------------------------------------------
# kon.ipc.provenance — the header grammar
# ---------------------------------------------------------------------------


def test_header_with_sender_only():
    assert provenance_header(sender="cron") == "[IPC from cron]"


def test_header_sender_and_room():
    assert provenance_header(sender="webui", room="lounge") == "[IPC from webui · room lounge]"


def test_header_display_is_the_fallback_identity():
    # Existing clients (the porch) name themselves via display only.
    assert provenance_header(display="Lounge") == "[IPC from Lounge]"


def test_header_sender_outranks_display():
    assert provenance_header(sender="webui", display="Lounge") == "[IPC from webui]"


def test_peer_rides_only_when_nothing_else_identifies_the_caller():
    # The kernel receipt is the fallback of last resort, never noise.
    assert provenance_header(peer="foundry (pid 42)") == "[IPC peer foundry (pid 42)]"
    assert provenance_header(sender="cron", peer="foundry (pid 42)") == "[IPC from cron]"


def test_blank_fields_collapse_to_none():
    assert provenance_header(sender="  ") is None
    assert provenance_header(sender="", room="  ") is None


def test_no_provenance_at_all_yields_no_header():
    assert provenance_header() is None


def test_compose_prepends_header_to_prompt():
    composed = compose_agent_prompt("hello", sender="webui", room="lounge")
    assert composed == "[IPC from webui · room lounge]\nhello"


def test_compose_without_provenance_returns_prompt_unchanged():
    assert compose_agent_prompt("hello") == "hello"


# ---------------------------------------------------------------------------
# The wire — parse_message / build_send_payload
# ---------------------------------------------------------------------------


def test_parse_message_reads_sender_and_room():
    msg = parse_message(
        json.dumps({"type": "message", "prompt": "hi", "sender": "webui", "room": "bedroom"})
    )
    assert isinstance(msg, IncomingMessage)
    assert msg.sender == "webui"
    assert msg.room == "bedroom"


def test_parse_message_provenance_defaults_to_none():
    msg = parse_message(json.dumps({"type": "message", "prompt": "hi"}))
    assert isinstance(msg, IncomingMessage)
    assert msg.sender is None
    assert msg.room is None


def test_parse_message_rejects_non_string_sender():
    result = parse_message(json.dumps({"type": "message", "prompt": "hi", "sender": 7}))
    assert not isinstance(result, IncomingMessage)
    assert "sender" in result.reason


def test_parse_message_rejects_non_string_room():
    result = parse_message(json.dumps({"type": "message", "prompt": "hi", "room": []}))
    assert not isinstance(result, IncomingMessage)
    assert "room" in result.reason


def test_parse_message_blank_sender_reads_as_none():
    msg = parse_message(json.dumps({"type": "message", "prompt": "hi", "sender": "   "}))
    assert isinstance(msg, IncomingMessage)
    assert msg.sender is None


def test_other_types_carry_no_provenance():
    msg = parse_message(json.dumps({"type": "interrupt", "principal": "x", "sender": "y"}))
    assert isinstance(msg, IncomingMessage)
    assert msg.sender is None


def test_build_send_payload_carries_sender_and_room():
    payload = build_send_payload("hi", "pending", None, sender="cron", room="lounge")
    assert payload["sender"] == "cron"
    assert payload["room"] == "lounge"


def test_build_send_payload_omits_absent_provenance():
    payload = build_send_payload("hi", "pending", None)
    assert "sender" not in payload
    assert "room" not in payload


# ---------------------------------------------------------------------------
# The pathing — IPCMixin composes the agent-visible prompt
# ---------------------------------------------------------------------------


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


class _RecordedCoroutine:
    def __init__(self, prompt):
        self.prompt = prompt

    def __await__(self):
        if False:
            yield  # pragma: no cover
        return self.prompt


class _Harness(IPCMixin):
    """Concrete IPCMixin with all dependencies faked (mirrors test_ipc_mixin)."""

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

    def _reset_later_budget(self):
        pass

    def publish_noop(self, event, payload=None):
        return 0


def _make_message(
    priority: str = "pending",
    prompt: str = "hello",
    sender: str | None = None,
    room: str | None = None,
    display: str | None = None,
) -> IncomingMessage:
    raw: dict[str, Any] = {"type": "message", "prompt": prompt, "priority": priority}
    if sender is not None:
        raw["sender"] = sender
    if room is not None:
        raw["room"] = room
    if display is not None:
        raw["display"] = display
    return IncomingMessage(type="message", raw=raw, body=b'{"type":"message"}')


@pytest.mark.asyncio
async def test_idle_run_prompt_carries_provenance_header():
    h = _Harness(is_running=False)
    msg = _make_message(prompt="set the table", sender="webui", room="lounge")

    await h._handle_ipc_message(msg)

    assert len(h.run_worker_calls) == 1
    assert h.run_worker_calls[0].prompt == "[IPC from webui · room lounge]\nset the table"


@pytest.mark.asyncio
async def test_idle_run_display_stays_raw_for_the_tui():
    h = _Harness(is_running=False)
    msg = _make_message(prompt="set the table", display="Lounge", room="lounge")

    await h._handle_ipc_message(msg)

    # Chat log shows the display verbatim — no header ritual there.
    assert h.chat.messages[-1] == "Lounge"


@pytest.mark.asyncio
async def test_display_alone_becomes_the_agent_visible_identity():
    h = _Harness(is_running=False)
    msg = _make_message(prompt="wake up", display="Office")

    await h._handle_ipc_message(msg)

    assert h.run_worker_calls[0].prompt == "[IPC from Office]\nwake up"


@pytest.mark.asyncio
async def test_plain_message_without_provenance_is_unchanged():
    h = _Harness(is_running=False)
    msg = _make_message(prompt="bare")

    await h._handle_ipc_message(msg)

    assert h.run_worker_calls[0].prompt == "bare"


@pytest.mark.asyncio
async def test_queued_pending_prompt_carries_header():
    h = _Harness(is_running=True)
    msg = _make_message(prompt="queued work", sender="cron", room="bedroom")

    await h._handle_ipc_message(msg)

    assert len(h._pending_queue) == 1
    item = h._pending_queue[0]
    assert item[0] == "◷ IPC (pending)"  # TUI-facing fallback, raw
    assert item[1] == "[IPC from cron · room bedroom]\nqueued work"


@pytest.mark.asyncio
async def test_queued_steer_prompt_carries_header():
    h = _Harness(is_running=True)
    msg = _make_message(priority="steer", prompt="stop", sender="pipeline")

    await h._handle_ipc_message(msg)

    _item = h._steer_queue[0]
    assert _item[0] == "◷ IPC (steer)"
    assert _item[1] == "[IPC from pipeline]\nstop"


@pytest.mark.asyncio
async def test_later_store_carries_header_so_the_inbox_cannot_lie(tmp_path):
    from kon.context import count_messages

    h = _Harness(is_running=False, cwd=str(tmp_path))
    msg = _make_message(priority="later", prompt="remember this", display="Lounge", room="lounge")

    await h._handle_ipc_message(msg)

    assert count_messages(str(tmp_path)) == 1
    stored = list_messages(str(tmp_path))[0].read_text(encoding="utf-8")
    assert stored == "[IPC from Lounge · room lounge]\nremember this\n"


@pytest.mark.asyncio
async def test_ipc_message_event_carries_provenance_fields():
    h = _Harness(is_running=False)
    published: list[tuple[str, dict[str, Any] | None]] = []
    h._publish_ipc_event = lambda event, payload=None: published.append((event, payload)) or 1
    msg = _make_message(prompt="hi", sender="webui", room="bedroom")

    await h._handle_ipc_message(msg)

    events = {name: payload for name, payload in published}
    assert "ipc_message" in events
    payload = events["ipc_message"]
    assert payload is not None
    assert payload["sender"] == "webui"
    assert payload["room"] == "bedroom"


@pytest.mark.asyncio
async def test_ipc_message_event_omits_absent_provenance():
    h = _Harness(is_running=False)
    published: list[tuple[str, dict[str, Any] | None]] = []
    h._publish_ipc_event = lambda event, payload=None: published.append((event, payload)) or 1
    msg = _make_message(prompt="hi")

    await h._handle_ipc_message(msg)

    events = {name: payload for name, payload in published}
    payload = events.get("ipc_message") or {}
    assert "sender" not in payload
    assert "room" not in payload


@pytest.mark.asyncio
async def test_req_delivered_prompt_carries_header():
    h = _Harness(is_running=False)
    msg = _make_message(prompt="req work", sender="webui", room="lounge")
    msg.raw["req"] = True

    await h._handle_ipc_message(msg)

    assert h.run_worker_calls[0].prompt == "[IPC from webui · room lounge]\nreq work"


@pytest.mark.asyncio
async def test_peer_only_message_uses_the_kernel_receipt():
    h = _Harness(is_running=False)
    msg = _make_message(prompt="who is this")
    msg = IncomingMessage(type="message", raw=msg.raw, body=msg.body, peer="foundry (pid 9)")

    await h._handle_ipc_message(msg)

    assert h.run_worker_calls[0].prompt == "[IPC peer foundry (pid 9)]\nwho is this"
