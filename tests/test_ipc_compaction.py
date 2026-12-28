"""IPC context awareness + compaction control (status fields, compact/newshard
commands, boundary transition events).

These tests exercise the IPCMixin layer against a real ConversationRuntime +
Session wherever possible: the IPC handlers must drive the exact boundary code
paths the TUI uses (``runtime.compact_now`` / ``runtime.rotate_now``) and
surface their refusals verbatim.
"""

from __future__ import annotations

import asyncio
import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from kon import Config, set_config
from kon.core.types import AssistantMessage, StopReason, TextContent, Usage, UserMessage
from kon.events import CompactionEndEvent, CompactionStartEvent, CompactionWarningEvent
from kon.ipc.protocol import IncomingMessage, IPCClientError, ParseError, parse_message
from kon.ipc.server import IPCServer
from kon.loop import AgentConfig
from kon.runtime import NEWSHARD_STUB_SUMMARY, ConversationRuntime
from kon.session import Session
from kon.ui.ipc_mixin import IPCMixin
from kon.ui.queue_ui import QueuedPrompt
from kon.ui.widgets import QueueDisplay

# =================================================================================================
# Harness
# =================================================================================================


class _FakeChat:
    def __init__(self) -> None:
        self.messages: list[str] = []
        self.spinner: str | None = None
        self.compactions: list[int] = []

    def add_info_message(self, message, error=False, warning=False):
        self.messages.append(message)

    def show_spinner_status(self, text):
        self.spinner = text

    def add_compaction_message(self, tokens_before):
        self.compactions.append(tokens_before)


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


class _Harness(IPCMixin):
    """Concrete IPCMixin with a real runtime/session and faked UI chrome."""

    def __init__(self, runtime: ConversationRuntime, is_running: bool = False):
        self._is_running = is_running
        self._compacting = False
        self._boundary_in_flight = False
        self._runtime = runtime
        self._cwd = runtime.cwd
        self._pending_queue: deque[QueuedPrompt] = deque(maxlen=QueueDisplay.MAX_QUEUE)
        self._steer_queue: deque[QueuedPrompt] = deque(maxlen=QueueDisplay.MAX_QUEUE)
        self._ipc_server = None
        self._ipc_server_task = None
        self._steer_event: asyncio.Event | None = None
        self._cancel_event: asyncio.Event | None = None
        self.chat = _FakeChat()

    def query_one(self, selector, widget_type=None):
        return self.chat


def _user(text):
    return UserMessage(content=text)


def _assistant(text, input_tokens=1200, output_tokens=300):
    return AssistantMessage(
        content=[TextContent(text=text)],
        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
        stop_reason=StopReason.STOP,
    )


def _turn(session, question, answer):
    session.append_message(_user(question))
    session.append_message(_assistant(answer))


def _runtime_with_session(cwd: str, session: Session | None) -> ConversationRuntime:
    runtime = ConversationRuntime(
        cwd=cwd,
        model="some-model",
        model_provider=None,
        api_key=None,
        base_url=None,
        thinking_level="high",
        tools=[],
    )
    if session is not None:
        runtime.session = session
        # The surfaces _context_status_fields reads; a stand-in for the real
        # Agent that prepare_for_run() would build before the first run.
        runtime.agent = SimpleNamespace(  # type: ignore[assignment]
            config=AgentConfig(context_window=100_000, max_output_tokens=8192),
            compaction_warning_fired=False,
        )
        # A stand-in provider so the compact gate ("Agent not initialized")
        # passes; max_tokens feeds the usable-window computation.
        runtime.provider = SimpleNamespace(config=SimpleNamespace(max_tokens=8192))  # type: ignore[assignment]
    return runtime


def _set_warning_fired(runtime: ConversationRuntime, value: bool) -> None:
    """Flip the stand-in agent's pending-boundary flag (what the loop sets on
    the real Agent when the warning threshold crosses)."""
    agent: Any = runtime.agent
    assert agent is not None
    agent.compaction_warning_fired = value


@pytest.fixture
def sessions_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(Session, "get_sessions_dir", staticmethod(lambda cwd: tmp_path))
    return tmp_path


@pytest.fixture
def warn_config():
    set_config(Config({"compaction": {"warning_threshold_percent": 80.0}}))


def _summary_text(messages) -> str:
    assert len(messages) >= 2
    assistant = messages[1]
    return "".join(part.text for part in assistant.content if isinstance(part, TextContent))


# =================================================================================================
# Status: context fields pre/post boundary
# =================================================================================================


@pytest.mark.asyncio
async def test_status_context_fields_pre_boundary(sessions_dir, warn_config):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session("/w", session)
    h = _Harness(runtime)

    fields = h._context_status_fields()

    # Last assistant usage: 1200 in + 300 out = 1500 context tokens.
    assert fields["context_used"] == 1500
    assert fields["context_window"] == 100_000
    # Usable window: 100000 - min(buffer 20000, max_output 8192) = 91808
    assert fields["context_pct"] == round(1500 / 91_808 * 100.0, 1)
    assert fields["warning_threshold_pct"] == 80.0
    assert fields["compaction_pending"] is False
    assert fields["session_id"] == session.id
    assert fields["model"] == "some-model"


@pytest.mark.asyncio
async def test_status_compaction_pending_when_warning_fired(sessions_dir, warn_config):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session("/w", session)
    h = _Harness(runtime)

    # Threshold crossed (the loop sets this on the agent): boundary imminent.
    _set_warning_fired(runtime, True)
    assert h._context_status_fields()["compaction_pending"] is True

    # Mid-flight manual compaction also counts as pending.
    _set_warning_fired(runtime, False)
    h._compacting = True
    assert h._context_status_fields()["compaction_pending"] is True

    # Auto boundary in flight (tracked from agent events) too.
    h._compacting = False
    h._track_boundary_state("compaction_start")
    assert h._context_status_fields()["compaction_pending"] is True
    h._track_boundary_state("compaction_complete")
    assert h._context_status_fields()["compaction_pending"] is False


@pytest.mark.asyncio
async def test_status_context_fields_post_boundary(sessions_dir, warn_config):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session("/w", session)
    h = _Harness(runtime)

    runtime.rotate_now("boundary summary")

    fields = h._context_status_fields()
    # The active window restarted at the boundary: no assistant usage in it.
    assert fields["context_used"] == 0
    assert fields["context_pct"] == 0.0
    assert fields["compaction_pending"] is False
    # Session identity survives the boundary.
    assert fields["session_id"] == session.id


@pytest.mark.asyncio
async def test_status_payload_merges_context_fields(sessions_dir, warn_config, tmp_path):
    from kon.context import store_message

    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session(str(tmp_path), session)
    h = _Harness(runtime)
    store_message(str(tmp_path), "note")

    payload = h._ipc_status_payload()

    assert payload["running"] is False
    assert payload["queue"] == 0
    assert payload["later"] == 1
    assert payload["context_used"] == 1500
    assert payload["context_window"] == 100_000
    assert payload["context_pct"] == round(1500 / 91_808 * 100.0, 1)
    assert payload["warning_threshold_pct"] == 80.0
    assert payload["compaction_pending"] is False
    assert payload["session_id"] == session.id
    assert payload["model"] == "some-model"


@pytest.mark.asyncio
async def test_status_context_fields_without_runtime(warn_config):
    """Partial harness (no runtime yet): fields degrade, never crash."""
    h = _Harness.__new__(_Harness)  # skip __init__ entirely
    h._compacting = False
    h._boundary_in_flight = False
    h.__dict__.pop("_runtime", None)

    fields = h._context_status_fields()
    assert fields["context_used"] == 0
    assert fields["context_window"] == 200_000  # config default
    assert fields["compaction_pending"] is False
    assert fields["session_id"] is None
    assert fields["model"] is None


# =================================================================================================
# compact: refusals verbatim, success drives compact_now
# =================================================================================================


@pytest.mark.asyncio
async def test_compact_refused_mid_turn(sessions_dir):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session("/w", session)
    h = _Harness(runtime, is_running=True)

    with pytest.raises(IPCClientError) as exc_info:
        await h._handle_ipc_compact()
    assert str(exc_info.value) == "Cannot compact while agent is running"


@pytest.mark.asyncio
async def test_compact_refused_while_compacting(sessions_dir):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session("/w", session)
    h = _Harness(runtime)
    h._compacting = True

    with pytest.raises(IPCClientError) as exc_info:
        await h._handle_ipc_compact()
    assert str(exc_info.value) == "Compaction already in progress"


@pytest.mark.asyncio
async def test_compact_refused_when_not_initialized(sessions_dir):
    runtime = _runtime_with_session("/w", None)  # no session, no provider, no agent
    h = _Harness(runtime)

    with pytest.raises(IPCClientError) as exc_info:
        await h._handle_ipc_compact()
    assert str(exc_info.value) == "Agent not initialized"


@pytest.mark.asyncio
async def test_compact_refused_without_conversation(sessions_dir):
    session = Session.create(cwd="/w", provider="p", model_id="m")  # no turns
    runtime = _runtime_with_session("/w", session)
    h = _Harness(runtime)

    with pytest.raises(IPCClientError) as exc_info:
        await h._handle_ipc_compact()
    assert str(exc_info.value) == "No conversation to compact"


@pytest.mark.asyncio
async def test_compact_drives_runtime_compact_now(sessions_dir):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session("/w", session)
    h = _Harness(runtime)

    calls: list[dict] = []

    async def fake_compact_now():
        calls.append({})
        from kon.runtime import CompactionResult

        session.append_compaction(
            summary="summary", first_kept_entry_id=session.leaf_id or "", tokens_before=1500
        )
        return CompactionResult(tokens_before=1500)

    runtime.compact_now = fake_compact_now  # type: ignore[method-assign]

    response = await h._handle_ipc_compact()

    assert len(calls) == 1  # the /compact code path was driven
    assert response["compacted"] is True
    assert response["tokens_before"] == 1500
    assert response["context_used"] == 0  # fresh window in the response snapshot
    assert response["context_pct"] == 0.0
    assert h._compacting is False  # flag released
    assert h.chat.compactions == [1500]  # TUI parity: chat shows the boundary


@pytest.mark.asyncio
async def test_compact_failure_surfaces_error_and_aborted_event(sessions_dir):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session("/w", session)
    server = _FakeSubscriberServer()
    h = _Harness(runtime)
    h._ipc_server = server

    async def failing_compact_now():
        raise RuntimeError("Summarisation stream failed: 402 credits")

    runtime.compact_now = failing_compact_now  # type: ignore[method-assign]

    with pytest.raises(IPCClientError) as exc_info:
        await h._handle_ipc_compact()
    assert "Compaction failed" in str(exc_info.value)
    assert "402 credits" in str(exc_info.value)

    names = [e for e, _ in server.published]
    assert names == ["compaction_start", "compaction_complete"]
    complete = server.published[1][1]
    assert complete is not None
    assert complete["aborted"] is True
    assert "402 credits" in complete["reason"]
    assert h._compacting is False


# =================================================================================================
# newshard: agent-authored summary, stub summary, refusals verbatim
# =================================================================================================


def _newshard_msg(summary: str | None = None) -> IncomingMessage:
    raw: dict[str, Any] = {"type": "newshard"}
    if summary is not None:
        raw["summary"] = summary
    return IncomingMessage(type="newshard", raw=raw, body=json.dumps(raw).encode())


@pytest.mark.asyncio
async def test_newshard_carries_agent_authored_summary(sessions_dir, warn_config):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session("/w", session)
    h = _Harness(runtime)

    authored = "The launcher refactor is half done: port layer landed, CLI still pending."
    response = await h._handle_ipc_newshard(_newshard_msg(authored))

    assert response["rotated"] is True
    assert response["tokens_before"] == 1500
    assert response["summary_authored"] is True
    # The agent's own words carried forward verbatim — no distillation.
    assert _summary_text(session.messages) == authored
    # Post-boundary context state in the same response.
    assert response["context_used"] == 0
    assert response["context_pct"] == 0.0
    assert response["compaction_pending"] is False


@pytest.mark.asyncio
async def test_newshard_without_summary_uses_stub(sessions_dir):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session("/w", session)
    h = _Harness(runtime)

    response = await h._handle_ipc_newshard(_newshard_msg())

    assert response["summary_authored"] is False
    assert _summary_text(session.messages) == NEWSHARD_STUB_SUMMARY


@pytest.mark.asyncio
async def test_newshard_refused_mid_turn(sessions_dir):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session("/w", session)
    h = _Harness(runtime, is_running=True)

    with pytest.raises(IPCClientError) as exc_info:
        await h._handle_ipc_newshard(_newshard_msg("summary"))
    assert str(exc_info.value) == "Cannot rotate while agent is running"


@pytest.mark.asyncio
async def test_newshard_refusal_surfaced_verbatim(sessions_dir):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session("/w", session)
    h = _Harness(runtime)

    await h._handle_ipc_newshard(_newshard_msg("first boundary"))

    # Second rotation: nothing new since the boundary — the boundary code
    # path's own refusal surfaces verbatim on the wire.
    with pytest.raises(IPCClientError) as exc_info:
        await h._handle_ipc_newshard(_newshard_msg("again"))
    assert str(exc_info.value) == "Nothing new since the last boundary"


@pytest.mark.asyncio
async def test_newshard_refused_without_session(sessions_dir):
    runtime = _runtime_with_session("/w", None)
    h = _Harness(runtime)

    with pytest.raises(IPCClientError) as exc_info:
        await h._handle_ipc_newshard(_newshard_msg("summary"))
    assert str(exc_info.value) == "No active session"


# =================================================================================================
# Boundary transition events (warning / start / complete)
# =================================================================================================


@pytest.mark.asyncio
async def test_newshard_publishes_start_and_complete_events(sessions_dir, warn_config):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session("/w", session)
    server = _FakeSubscriberServer()
    h = _Harness(runtime)
    h._ipc_server = server

    await h._handle_ipc_newshard(_newshard_msg("carried forward"))

    names = [e for e, _ in server.published]
    assert names == ["compaction_start", "compaction_complete"]

    start = server.published[0][1]
    assert start is not None
    assert start["boundary"] == "newshard"
    # Start carries the pre-boundary snapshot (context still full).
    assert start["context_used"] == 1500
    assert start["context_pct"] == round(1500 / 91_808 * 100.0, 1)
    assert start["compaction_pending"] is True  # in flight

    complete = server.published[1][1]
    assert complete is not None
    assert complete["boundary"] == "newshard"
    assert complete["tokens_before"] == 1500
    assert complete["context_used"] == 0
    assert complete["context_pct"] == 0.0
    assert complete["compaction_pending"] is False


@pytest.mark.asyncio
async def test_auto_compaction_events_enriched_with_context(sessions_dir, warn_config):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session("/w", session)
    server = _FakeSubscriberServer()
    h = _Harness(runtime)
    h._ipc_server = server

    h._publish_ipc_agent_event(CompactionWarningEvent(usage_percent=85.5))

    assert len(server.published) == 1
    name, payload = server.published[0]
    assert name == "compaction_warning"
    assert payload is not None
    assert payload["usage_percent"] == 85.5
    assert payload["boundary"] == "auto"
    assert payload["context_used"] == 1500
    assert payload["context_pct"] == round(1500 / 91_808 * 100.0, 1)
    assert payload["warning_threshold_pct"] == 80.0
    assert payload["session_id"] == session.id


@pytest.mark.asyncio
async def test_auto_boundary_start_complete_tracking(sessions_dir):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session("/w", session)
    server = _FakeSubscriberServer()
    h = _Harness(runtime)
    h._ipc_server = server

    h._publish_ipc_agent_event(CompactionStartEvent())
    assert h._boundary_in_flight is True
    assert h._context_status_fields()["compaction_pending"] is True

    h._publish_ipc_agent_event(CompactionEndEvent(tokens_before=1500, aborted=False, reason=""))

    assert h._boundary_in_flight is False
    assert h._context_status_fields()["compaction_pending"] is False

    names = [e for e, _ in server.published]
    assert names == ["compaction_start", "compaction_complete"]
    complete = server.published[1][1]
    assert complete is not None
    assert complete["boundary"] == "auto"
    assert complete["tokens_before"] == 1500
    assert complete["aborted"] is False
    # The agent-stream serialiser no longer emits the old compaction_end name.
    assert "compaction_end" not in names


@pytest.mark.asyncio
async def test_boundary_state_tracked_without_server(sessions_dir):
    """Event tracking works even when IPC is off — compaction_pending stays honest."""
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session("/w", session)
    h = _Harness(runtime)  # no _ipc_server

    h._publish_ipc_agent_event(CompactionStartEvent())
    assert h._context_status_fields()["compaction_pending"] is True


# =================================================================================================
# Protocol: compact / newshard parsing
# =================================================================================================


def test_parse_compact_message():
    result = parse_message('{"type": "compact"}')
    assert not isinstance(result, ParseError)
    assert result.type == "compact"


def test_parse_newshard_with_summary():
    result = parse_message('{"type": "newshard", "summary": "carry me"}')
    assert not isinstance(result, ParseError)
    assert result.type == "newshard"
    assert result.summary == "carry me"


def test_parse_newshard_without_summary():
    result = parse_message('{"type": "newshard"}')
    assert not isinstance(result, ParseError)
    assert result.summary is None


def test_parse_newshard_rejects_non_string_summary():
    result = parse_message('{"type": "newshard", "summary": 42}')
    assert isinstance(result, ParseError)
    assert "summary" in result.reason


@pytest.mark.asyncio
async def test_dispatch_routes_compact_and_newshard(sessions_dir):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session("/w", session)
    h = _Harness(runtime)

    response = await h._handle_ipc_message(_newshard_msg("dispatched"))
    assert isinstance(response, dict)
    assert response["rotated"] is True

    with pytest.raises(IPCClientError):
        compact_msg = IncomingMessage(type="compact", raw={"type": "compact"}, body=b"")
        await h._handle_ipc_message(compact_msg)  # nothing new since the boundary


# =================================================================================================
# End-to-end over a real socket: status fields + refusal on the wire
# =================================================================================================


@pytest.mark.asyncio
async def test_status_over_socket_includes_context_fields(sessions_dir, warn_config, tmp_path):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session(str(tmp_path), session)
    h = _Harness(runtime)

    socket_path = tmp_path / "eva.sock"
    server = IPCServer(h._handle_ipc_message, socket_path)
    await server.start()
    try:
        from kon.ipc.client import send_message

        response = await send_message(socket_path, {"type": "status"})
        assert response["ok"] is True
        assert response["context_used"] == 1500
        assert response["context_window"] == 100_000
        assert response["warning_threshold_pct"] == 80.0
        assert response["session_id"] == session.id
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_compact_refusal_over_socket_is_structured(sessions_dir, tmp_path):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session(str(tmp_path), session)
    h = _Harness(runtime, is_running=True)

    socket_path = tmp_path / "eva.sock"
    server = IPCServer(h._handle_ipc_message, socket_path)
    await server.start()
    try:
        from kon.ipc.client import send_message

        response = await send_message(socket_path, {"type": "compact"})
        assert response["ok"] is False
        assert response["error"] == "Cannot compact while agent is running"

        response = await send_message(socket_path, {"type": "newshard"})
        assert response["ok"] is False
        assert response["error"] == "Cannot rotate while agent is running"
    finally:
        await server.stop()


# =================================================================================================
# CLI: eva ipc compact / newshard / status rendering
# =================================================================================================


def _cli_namespace(**kw):
    import argparse

    return argparse.Namespace(**kw)


def _patch_transport(monkeypatch, responses: dict[str, Any], payloads: list[dict]):
    from kon.ipc import cli as ipc_cli

    async def fake_send_message(socket_path, payload, *, timeout=5.0):
        payloads.append(payload)
        return responses[payload["type"]]

    async def fake_send_status(socket_path, *, timeout=5.0):
        payloads.append({"type": "status"})
        return responses["status"]

    monkeypatch.setattr(ipc_cli, "send_message", fake_send_message)
    monkeypatch.setattr(ipc_cli, "send_status", fake_send_status)
    monkeypatch.setattr(
        ipc_cli, "resolve_send_socket", lambda explicit=None: Path("/fake/eva.sock")
    )


def test_cli_compact_success(monkeypatch, capsys):
    payloads: list[dict] = []
    _patch_transport(
        monkeypatch,
        {
            "compact": {
                "ok": True,
                "compacted": True,
                "tokens_before": 900_000,
                "context_pct": 0.0,
                "context_used": 0,
            }
        },
        payloads,
    )
    from kon.ipc.cli import run_ipc_cli

    rc = run_ipc_cli(_cli_namespace(ipc_action="compact", timeout=600.0, socket=None))
    out = capsys.readouterr().out
    assert rc == 0
    assert payloads == [{"type": "compact"}]
    assert "compaction complete" in out
    assert "900000" in out


def test_cli_compact_refusal(monkeypatch, capsys):
    _patch_transport(
        monkeypatch,
        {"compact": {"ok": False, "error": "Cannot compact while agent is running"}},
        [],
    )
    from kon.ipc.cli import run_ipc_cli

    rc = run_ipc_cli(_cli_namespace(ipc_action="compact", timeout=600.0, socket=None))
    captured = capsys.readouterr()
    assert rc == 1
    assert "Cannot compact while agent is running" in captured.err


def test_cli_newshard_passes_summary(monkeypatch, capsys):
    payloads: list[dict] = []
    _patch_transport(
        monkeypatch,
        {
            "newshard": {
                "ok": True,
                "rotated": True,
                "tokens_before": 1500,
                "summary_authored": True,
                "context_pct": 0.0,
            }
        },
        payloads,
    )
    from kon.ipc.cli import run_ipc_cli

    rc = run_ipc_cli(_cli_namespace(ipc_action="newshard", summary="my own words", socket=None))
    out = capsys.readouterr().out
    assert rc == 0
    assert payloads == [{"type": "newshard", "summary": "my own words"}]
    assert "rotated" in out
    assert "agent-authored summary" in out


def test_cli_newshard_without_summary_omits_field(monkeypatch):
    payloads: list[dict] = []
    _patch_transport(
        monkeypatch,
        {
            "newshard": {
                "ok": True,
                "rotated": True,
                "tokens_before": 1500,
                "summary_authored": False,
            }
        },
        payloads,
    )
    from kon.ipc.cli import run_ipc_cli

    rc = run_ipc_cli(_cli_namespace(ipc_action="newshard", summary=None, socket=None))
    assert rc == 0
    assert payloads == [{"type": "newshard"}]


def test_cli_status_prints_context_fields(monkeypatch, capsys):
    _patch_transport(
        monkeypatch,
        {
            "status": {
                "ok": True,
                "running": False,
                "queue": 0,
                "later": 0,
                "context_used": 840_000,
                "context_window": 1_000_000,
                "context_pct": 85.4,
                "warning_threshold_pct": 80.0,
                "compaction_pending": True,
                "session_id": "sess-123",
                "model": "glm-5.3",
            }
        },
        [],
    )
    from kon.ipc.cli import run_ipc_cli

    rc = run_ipc_cli(_cli_namespace(ipc_action="status", socket=None))
    out = capsys.readouterr().out
    assert rc == 0
    assert "context: 840k/1M (85.4%)" in out
    assert "compaction warning at: 80.0%" in out
    assert "PENDING" in out
    assert "model: glm-5.3" in out
    assert "session: sess-123" in out
