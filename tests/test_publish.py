"""Persona publishing — stateless runs and the OpenAI-compatible endpoint.

The design point under test: a published persona run spawns a UNIQUE,
throwaway session per request, files NO Library entry, resumes no shard —
and still carries the persona's identity (soul + standing prompt) and
answers in OpenAI chat-completions shape, streaming and not.
"""

import json
from pathlib import Path

import pytest
import pytest_asyncio

from kon import reset_config
from kon.publish import PublishServer, run_persona_stateless, translate_messages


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
prompt = "You are Hermes, the outward-facing voice."
publish_openai = true
publish_acp = true

[personas.inner]
prompt = "You are Inner, unpublished."

[publish]
enabled = true
port = 8642
"""

AIPERSONAS_STREAM = PERSONAS  # same config; streaming tests just reuse it


@pytest.fixture
def persona_home(tmp_path):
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


from kon.llm.providers.mock import MockProvider  # noqa: E402

# ---------------------------------------------------------------------
# Message translation
# ---------------------------------------------------------------------


def test_translate_messages_roles():
    turns, system = translate_messages(
        [
            {"role": "system", "content": "be terse"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
            {"role": "tool", "name": "lookup", "content": "42"},
            {"role": "user", "content": "sum it up"},
        ]
    )
    assert system == ["be terse"]
    assert turns == [
        ("user", "hello"),
        ("assistant", "hi"),
        ("user", "[result of lookup]\n42"),
        ("user", "sum it up"),
    ]


def test_translate_messages_content_parts():
    turns, _ = translate_messages(
        [
            {
                "role": "user",
                "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
            }
        ]
    )
    assert turns == [("user", "a\nb")]


# ---------------------------------------------------------------------
# Stateless runs
# ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stateless_run_returns_narrative(persona_home, mock_provider, tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    result = await run_persona_stateless(
        "hermes", [{"role": "user", "content": "say hi"}], cwd=str(ws)
    )
    assert result.ok
    assert result.narrative  # MockProvider simple_text emits text


@pytest.mark.asyncio
async def test_stateless_run_writes_no_library(persona_home, mock_provider, tmp_path):
    """A stateless persona writes no narrative: the Library is for threads of
    life, not for API traffic."""
    ws = tmp_path / "ws"
    ws.mkdir()
    await run_persona_stateless("hermes", [{"role": "user", "content": "x"}], cwd=str(ws))
    assert not (ws / "Library").exists()
    assert not list(Path(tmp_path).rglob("LATEST.md"))


@pytest.mark.asyncio
async def test_stateless_run_uses_unique_temp_sessions(persona_home, mock_provider, tmp_path):
    """Unique session per request: two runs share nothing, and the temp
    sessions dirs are deleted after the response."""
    ws = tmp_path / "ws"
    ws.mkdir()
    r1 = await run_persona_stateless("hermes", [{"role": "user", "content": "one"}], cwd=str(ws))
    r2 = await run_persona_stateless("hermes", [{"role": "user", "content": "two"}], cwd=str(ws))
    assert r1.ok and r2.ok
    # no session files survive in the workspace or its sessions dir
    sessions = ws / ".eva" / "sessions"
    assert not sessions.exists() or not list(sessions.rglob("*.jsonl"))


@pytest.mark.asyncio
async def test_stateless_run_seeds_multi_turn_history(persona_home, mock_provider, tmp_path):
    """The request's message list IS the thread: prior turns are seeded as
    real history (the final user message is the run prompt)."""
    from kon.core.types import AssistantMessage, TextContent, UserMessage

    captured = {}
    original_stream = MockProvider._stream_impl

    async def fake_stream_impl(self, messages, **kwargs):
        captured["user_texts"] = [
            m.content
            for m in messages
            if isinstance(m, UserMessage) and isinstance(m.content, str)
        ]
        captured["assistant_texts"] = [
            p.text
            for m in messages
            if isinstance(m, AssistantMessage)
            for p in m.content
            if isinstance(p, TextContent)
        ]
        return await original_stream(self, messages, **kwargs)

    mock_provider.setattr(MockProvider, "_stream_impl", fake_stream_impl)
    ws = tmp_path / "ws"
    ws.mkdir()
    await run_persona_stateless(
        "hermes",
        [
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "second question"},
        ],
        cwd=str(ws),
    )
    assert captured["user_texts"][-2:] == ["first question", "second question"]
    assert "first answer" in captured["assistant_texts"]


@pytest.mark.asyncio
async def test_stateless_run_unknown_persona(persona_home, mock_provider, tmp_path):
    result = await run_persona_stateless(
        "ghost", [{"role": "user", "content": "x"}], cwd=str(tmp_path)
    )
    assert result.returncode == 127
    assert "no [personas.ghost]" in result.error


@pytest.mark.asyncio
async def test_stateless_run_unpublished_persona_still_runs_directly(
    persona_home, mock_provider, tmp_path
):
    """Statelessness is a property of the run, not of the publish flag: the
    endpoint filters by flag, but nothing stops a direct stateless call."""
    result = await run_persona_stateless(
        "inner", [{"role": "user", "content": "x"}], cwd=str(tmp_path)
    )
    assert result.ok


# ---------------------------------------------------------------------
# The HTTP server
# ---------------------------------------------------------------------


@pytest_asyncio.fixture
async def server(persona_home, mock_provider, tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    s = PublishServer(cwd=str(ws), host="127.0.0.1", port=0)
    await s.start()
    yield s
    await s.stop()


def _port(server) -> int:
    # TCPSite with port 0 binds an ephemeral port; read it back.
    for route in ("_site",):
        site = getattr(server, route)
        if site is not None:
            return site._server.sockets[0].getsockname()[1]
    raise AssertionError("no site")


async def _post(server, path, payload, headers=None):
    import aiohttp

    url = f"http://127.0.0.1:{_port(server)}{path}"
    async with (
        aiohttp.ClientSession() as session,
        session.post(url, json=payload, headers=headers or {}) as resp,
    ):
        return resp.status, await resp.read(), resp.headers


async def _get(server, path, headers=None):
    import aiohttp

    url = f"http://127.0.0.1:{_port(server)}{path}"
    async with aiohttp.ClientSession() as session, session.get(url, headers=headers or {}) as resp:
        return resp.status, await resp.json()


@pytest.mark.asyncio
async def test_healthz_lists_published(server):
    status, body = await _get(server, "/healthz")
    assert status == 200
    assert body["ok"] is True
    assert "hermes" in body["openai"]
    assert "inner" not in body["openai"]


@pytest.mark.asyncio
async def test_models_lists_only_openai_published(server):
    status, body = await _get(server, "/v1/models")
    assert status == 200
    ids = [m["id"] for m in body["data"]]
    assert ids == ["hermes"]


@pytest.mark.asyncio
async def test_chat_completions_non_streaming(server):
    status, raw, _ = await _post(
        server,
        "/v1/chat/completions",
        {"model": "hermes", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert status == 200
    body = json.loads(raw)
    assert body["object"] == "chat.completion"
    assert body["model"] == "hermes"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert isinstance(body["choices"][0]["message"]["content"], str)


@pytest.mark.asyncio
async def test_chat_completions_unknown_model_404(server):
    status, raw, _ = await _post(
        server,
        "/v1/chat/completions",
        {"model": "inner", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert status == 404
    assert json.loads(raw)["error"]["code"] == "model_not_found"


@pytest.mark.asyncio
async def test_chat_completions_streaming_sse(server):
    status, raw, headers = await _post(
        server,
        "/v1/chat/completions",
        {"model": "hermes", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    assert status == 200
    text = raw.decode("utf-8")
    assert "text/event-stream" in headers.get("Content-Type", "")
    chunks = [
        json.loads(line[len("data: ") :])
        for line in text.splitlines()
        if line.startswith("data: {")
    ]
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    content_joined = "".join(
        c["choices"][0]["delta"].get("content", "")
        for c in chunks
        if c["choices"][0]["delta"].get("content")
    )
    assert content_joined  # the narrative streamed through
    final = [c for c in chunks if c["choices"][0]["finish_reason"] is not None]
    assert final, "stream must terminate with a finish_reason chunk"
    assert text.rstrip().endswith("data: [DONE]")


@pytest.mark.asyncio
async def test_publish_server_bearer_auth(tmp_path, persona_home, mock_provider):
    config_dir = persona_home / ".config" / "eva"
    (config_dir / "config.toml").write_text(PERSONAS + '\napi_key = "sekrit"\n', encoding="utf-8")
    reset_config()
    ws = tmp_path / "ws"
    ws.mkdir()
    s = PublishServer(cwd=str(ws), host="127.0.0.1", port=0)
    await s.start()
    try:
        status, _ = await _get(s, "/v1/models")
        assert status == 401
        status, _ = await _get(s, "/v1/models", headers={"Authorization": "Bearer wrong"})
        assert status == 401
        status, _body = await _get(s, "/v1/models", headers={"Authorization": "Bearer sekrit"})
        assert status == 200
        health_status, _ = await _get(s, "/healthz")
        assert health_status == 200, "healthz stays open for probes"
    finally:
        await s.stop()


@pytest.mark.asyncio
async def test_publish_disabled_persona_not_served(persona_home, mock_provider, tmp_path):
    """publish_openai gates the endpoint: an unpublished persona is invisible
    even though the server is up."""
    ws = tmp_path / "ws2"
    ws.mkdir()
    s = PublishServer(cwd=str(ws), host="127.0.0.1", port=0)
    await s.start()
    try:
        _status, body = await _get(s, "/v1/models")
        assert "inner" not in [m["id"] for m in body["data"]]
    finally:
        await s.stop()
