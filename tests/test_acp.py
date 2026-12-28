"""ACP — the Persona Delegate as an Agent Client Protocol agent.

JSON-RPC 2.0: initialize / session/new / session/prompt / session/cancel.
Every prompt is a stateless persona run; session continuity lives in the
adapter's transcript memory, replayed as seeded history.
"""

import asyncio
import json
from pathlib import Path

import pytest

from kon import reset_config
from kon.acp import ACPProtocol
from kon.llm.providers.mock import MockProvider


def _write_config(home: Path, body: str) -> None:
    config_dir = home / ".config" / "eva"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "config.toml").write_text(body, encoding="utf-8")
    reset_config()


PERSONAS = """
[llm]
default_provider = "mock"
default_model = "mock-model"

[personas.hermes]
prompt = "You are Hermes."
publish_acp = true
publish_openai = true

[personas.solo]
prompt = "Only ACP."
publish_acp = true

[personas.hidden]
prompt = "Not published at all."
"""


@pytest.fixture
def acp_home(tmp_path):
    home = tmp_path / "home"
    _write_config(home, PERSONAS)
    return home


@pytest.fixture
def mock_provider(monkeypatch):
    from kon.llm import ApiType

    monkeypatch.setattr(
        "kon.runtime.create_provider",
        lambda api_type, config: MockProvider(config, scenario="simple_text"),
    )
    monkeypatch.setattr("kon.runtime.get_model", lambda model, provider=None: None)
    monkeypatch.setattr(
        "kon.runtime.resolve_provider_api_type", lambda provider: ApiType.OPENAI_COMPLETIONS
    )
    return monkeypatch


class Sink:
    """Notification sink recording every emitted session/update."""

    def __init__(self):
        self.updates: list[dict] = []

    async def __call__(self, payload: dict) -> None:
        self.updates.append(payload)

    def chunks(self) -> list[str]:
        return [
            u["params"]["update"]["content"]["text"]
            for u in self.updates
            if u["params"]["update"]["sessionUpdate"] == "agent_message_chunk"
        ]


async def _rpc(protocol, sink, method, params, request_id=1):
    return await protocol.handle(
        {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}, emit=sink
    )


@pytest.mark.asyncio
async def test_initialize(acp_home):
    protocol = ACPProtocol()
    response = await _rpc(protocol, Sink(), "initialize", {"protocolVersion": 1})
    assert response["result"]["protocolVersion"] == 1
    assert "loadSession" in response["result"]["agentCapabilities"]
    assert response["result"]["authMethods"] == []


@pytest.mark.asyncio
async def test_unknown_method_is_jsonrpc_error(acp_home):
    protocol = ACPProtocol()
    response = await _rpc(protocol, Sink(), "session/fly", {})
    assert response["error"]["code"] == -32602


@pytest.mark.asyncio
async def test_session_new_and_prompt(acp_home, mock_provider, tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    protocol = ACPProtocol(cwd=str(ws))
    sink = Sink()

    created = await _rpc(
        protocol, sink, "session/new", {"cwd": str(ws), "_meta": {"eva_persona": "hermes"}}
    )
    session_id = created["result"]["sessionId"]
    assert session_id.startswith("eva-hermes-")

    response = await _rpc(
        protocol,
        sink,
        "session/prompt",
        {"sessionId": session_id, "prompt": [{"type": "text", "text": "hello"}]},
    )
    assert response["result"]["stopReason"] == "end_turn"
    assert any("hermes" in u["params"]["sessionId"] for u in sink.updates)
    joined = "".join(sink.chunks())
    assert joined  # the narrative streamed as agent_message_chunks


@pytest.mark.asyncio
async def test_prompt_unknown_session_errors(acp_home, mock_provider):
    protocol = ACPProtocol()
    response = await _rpc(
        protocol,
        Sink(),
        "session/prompt",
        {"sessionId": "nope", "prompt": [{"type": "text", "text": "hi"}]},
    )
    assert response["error"]["code"] == -32602


@pytest.mark.asyncio
async def test_prompt_carries_transcript_across_prompts(acp_home, mock_provider, tmp_path):
    """Adapter-side continuity: the second prompt's persona run sees the
    first exchange as seeded history."""
    from kon.core.types import AssistantMessage, TextContent, UserMessage

    ws = tmp_path / "ws"
    ws.mkdir()
    protocol = ACPProtocol(cwd=str(ws))

    captured: dict = {}
    original_stream = MockProvider._stream_impl

    async def fake_stream_impl(self, messages, **kwargs):
        captured.setdefault("runs", []).append(
            (
                [
                    m.content
                    for m in messages
                    if isinstance(m, UserMessage) and isinstance(m.content, str)
                ],
                [
                    p.text
                    for m in messages
                    if isinstance(m, AssistantMessage)
                    for p in m.content
                    if isinstance(p, TextContent)
                ],
            )
        )
        return await original_stream(self, messages, **kwargs)

    mock_provider.setattr(MockProvider, "_stream_impl", fake_stream_impl)

    created = await _rpc(
        protocol, Sink(), "session/new", {"cwd": str(ws), "_meta": {"eva_persona": "hermes"}}
    )
    session_id = created["result"]["sessionId"]

    await _rpc(
        protocol,
        Sink(),
        "session/prompt",
        {"sessionId": session_id, "prompt": [{"type": "text", "text": "first"}]},
    )
    await _rpc(
        protocol,
        Sink(),
        "session/prompt",
        {"sessionId": session_id, "prompt": [{"type": "text", "text": "second"}]},
    )

    first_users, _first_assistant = captured["runs"][0]
    second_users, _second_assistant = captured["runs"][1]
    assert first_users[-1] == "first"
    assert second_users[-1] == "second"
    # the first exchange was replayed into the second run
    assert "first" in second_users[:-1]
    assert len(_second_assistant) >= 1


@pytest.mark.asyncio
async def test_session_cancel_aborts_prompt(acp_home, mock_provider, tmp_path):
    """session/cancel raises the run's cancel flag: the prompt returns
    cancelled instead of running to completion."""
    ws = tmp_path / "ws"
    ws.mkdir()
    protocol = ACPProtocol(cwd=str(ws))

    async def slow_stream_impl(self, messages, **kwargs):
        await asyncio.sleep(60)
        raise AssertionError("should never get here")

    mock_provider.setattr(MockProvider, "_stream_impl", slow_stream_impl)

    created = await _rpc(
        protocol, Sink(), "session/new", {"cwd": str(ws), "_meta": {"eva_persona": "hermes"}}
    )
    session_id = created["result"]["sessionId"]

    async def cancel_later():
        await asyncio.sleep(0.2)
        await protocol.handle(
            {"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": session_id}}
        )

    async def prompt():
        return await _rpc(
            protocol,
            Sink(),
            "session/prompt",
            {"sessionId": session_id, "prompt": [{"type": "text", "text": "slow"}]},
        )

    cancel_task = asyncio.ensure_future(cancel_later())
    try:
        response = await asyncio.wait_for(prompt(), timeout=10)
        assert response["result"]["stopReason"] == "cancelled"
    finally:
        cancel_task.cancel()


@pytest.mark.asyncio
async def test_persona_selection_meta(acp_home, mock_provider, tmp_path):
    """_meta.eva_persona picks among ACP-published personas."""
    ws = tmp_path / "ws"
    ws.mkdir()
    protocol = ACPProtocol(cwd=str(ws))
    sink = Sink()
    created = await _rpc(
        protocol, sink, "session/new", {"cwd": str(ws), "_meta": {"eva_persona": "solo"}}
    )
    response = await _rpc(
        protocol,
        sink,
        "session/prompt",
        {"sessionId": created["result"]["sessionId"], "prompt": [{"type": "text", "text": "hi"}]},
    )
    assert response["result"]["stopReason"] == "end_turn"
    # updates name the solo persona's session
    assert all("solo" in u["params"]["sessionId"] for u in sink.updates)


@pytest.mark.asyncio
async def test_persona_selection_rejects_unpublished(acp_home):
    protocol = ACPProtocol(default_persona="hidden")
    response = await _rpc(protocol, Sink(), "session/new", {"cwd": "/tmp"})
    assert "not ACP-published" in response["error"]["message"]


@pytest.mark.asyncio
async def test_default_persona_required_when_ambiguous(acp_home):
    protocol = ACPProtocol()
    response = await _rpc(protocol, Sink(), "session/new", {"cwd": "/tmp"})
    assert response["error"]["code"] == -32602
    assert "no default" in response["error"]["message"]


@pytest.mark.asyncio
async def test_single_published_persona_needs_no_default(tmp_path):
    home = tmp_path / "home"
    _write_config(
        home,
        """
[llm]
default_provider = "mock"
default_model = "mock-model"

[personas.only]
prompt = "One."
publish_acp = true
""",
    )

    protocol = ACPProtocol()
    response = await _rpc(protocol, Sink(), "session/new", {"cwd": "/tmp"})
    assert response["result"]["sessionId"].startswith("eva-only-")


@pytest.mark.asyncio
async def test_notifications_need_no_response(acp_home):
    protocol = ACPProtocol()
    assert await protocol.handle({"jsonrpc": "2.0", "method": "initialized"}) is None
    assert (
        await protocol.handle({"jsonrpc": "2.0", "method": "session/cancel", "params": {}}) is None
    )


@pytest.mark.asyncio
async def test_stateless_contract_holds_across_the_stack(acp_home, mock_provider, tmp_path):
    """The ACP path rides run_persona_stateless: still no Library, no
    surviving session files, even across multiple adapter prompts."""
    ws = tmp_path / "ws"
    ws.mkdir()
    protocol = ACPProtocol(cwd=str(ws), default_persona="solo")
    created = await _rpc(protocol, Sink(), "session/new", {"cwd": str(ws)})
    session_id = created["result"]["sessionId"]
    for i in range(2):
        await _rpc(
            protocol,
            Sink(),
            "session/prompt",
            {"sessionId": session_id, "prompt": [{"type": "text", "text": f"p{i}"}]},
        )
    assert not (ws / "Library").exists()
    sessions = ws / ".eva" / "sessions"
    assert not sessions.exists() or not list(sessions.rglob("*.jsonl"))


def test_wire_message_is_one_line_json():
    """The stdio loop writes single-line JSON — protocol sanity for clients."""
    payload = {"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}
    line = json.dumps(payload, ensure_ascii=False)
    assert "\n" not in line
    assert json.loads(line) == payload
