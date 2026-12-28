"""MCP support — elective config.toml servers, direct tools, and the client.

The config side: `[mcp.<name>]` declares a server; electing `mcp.<server>`
or `mcp.<server>.<tool>` in `[tools].extra` exposes its tools one-for-one.
Declaring alone exposes nothing (the elective contract).

The client side: JSON-RPC over stdio against a real subprocess fake server,
plus the streamable-HTTP path against a fake aiohttp endpoint.
"""

import json
from pathlib import Path

import pytest

from kon import reset_config
from kon.mcp import MCPError, StdioConnection, parse_mcp_elective, sanitized_tool_name


def _write_config(home: Path, body: str) -> None:
    config_dir = home / ".config" / "eva"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "config.toml").write_text(body, encoding="utf-8")
    reset_config()


# A real MCP stdio server (fake): newline-delimited JSON-RPC with
# initialize / tools/list / tools/call.
FAKE_SERVER = """
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method", "")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": msg["id"], "result": {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "fake", "version": "1.0"},
        }}
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": msg["id"], "result": {"tools": [
            {"name": "echo", "description": "Echo the text back.",
             "inputSchema": {"type": "object",
                             "properties": {"text": {"type": "string",
                                                     "description": "Text to echo"}},
                             "required": ["text"]}},
            {"name": "add", "description": "Add two numbers.",
             "inputSchema": {"type": "object",
                             "properties": {"a": {"type": "integer"},
                                            "b": {"type": "integer"}},
                             "required": ["a", "b"]}},
        ]}}
    elif method == "tools/call":
        args = msg["params"].get("arguments", {})
        if msg["params"]["name"] == "echo":
            out = args.get("text", "")
        else:
            out = str(args.get("a", 0) + args.get("b", 0))
        resp = {"jsonrpc": "2.0", "id": msg["id"], "result": {
            "content": [{"type": "text", "text": out}], "isError": False}}
    elif method == "boom":
        resp = {"jsonrpc": "2.0", "id": msg["id"], "error":
                {"code": -32601, "message": "not found"}}
    else:
        continue
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
"""


@pytest.fixture
def fake_server_script(tmp_path: Path) -> Path:
    script = tmp_path / "fake_mcp_server.py"
    script.write_text(FAKE_SERVER, encoding="utf-8")
    return script


# ---------------------------------------------------------------------
# Elective naming
# ---------------------------------------------------------------------


def test_parse_mcp_elective():
    assert parse_mcp_elective("mcp.filesystem") == ("filesystem", None)
    assert parse_mcp_elective("mcp.fs.read_file") == ("fs", "read_file")
    assert parse_mcp_elective("mcp.") is None
    assert parse_mcp_elective("mcp") is None
    assert parse_mcp_elective("web_search") is None
    assert parse_mcp_elective("mcpx.foo") is None


def test_sanitized_tool_name():
    assert sanitized_tool_name("fs", "read_file") == "mcp_fs_read_file"
    # model-facing names must be [a-zA-Z0-9_-]
    weird = sanitized_tool_name("my server", "tool:with:colons")
    assert weird == "mcp_my_server_tool_with_colons"


# ---------------------------------------------------------------------
# Config parsing
# ---------------------------------------------------------------------


def test_mcp_server_config_parses(tmp_path):
    home = tmp_path / "home"
    _write_config(
        home,
        """
[mcp.fs]
command = "npx"
args = ["-y", "server"]
env = { KEY = "value" }

[mcp.remote]
url = "https://example.com/mcp"
headers = { Authorization = "Bearer x" }
timeout_seconds = 12
enabled = false

[mcp_pools.files]
servers = ["fs"]
description = "files"

[codemode]
pools = ["files"]
max_output_chars = 5000
""",
    )
    from kon import get_config

    cfg = get_config()
    fs = cfg.mcp["fs"]
    assert fs.command == "npx"
    assert fs.transport == "stdio"
    assert fs.enabled is True
    remote = cfg.mcp["remote"]
    assert remote.transport == "http"
    assert remote.enabled is False
    assert remote.timeout_seconds == 12
    pool = cfg.mcp_pools["files"]
    assert pool.servers == ["fs"]
    assert cfg.codemode.pools == ["files"]
    assert cfg.codemode.max_output_chars == 5000


def test_declaring_a_server_exposes_nothing_by_itself(tmp_path):
    """The elective contract: a declared-but-unelected MCP server contributes
    no tools and no warnings to the built-in resolve."""
    home = tmp_path / "home"
    _write_config(
        home,
        """
[mcp.fs]
command = "sleep"
args = ["1000"]
""",
    )
    from kon.tools import resolve_tools

    tools, warnings = resolve_tools()
    assert not any(t.name.startswith("mcp_") for t in tools)
    assert warnings == []


@pytest.mark.asyncio
async def test_resolve_tools_async_elects_direct_tools(tmp_path, fake_server_script):
    home = tmp_path / "home"
    python = Path(__import__("sys").executable)
    _write_config(
        home,
        f"""
[tools]
extra = ["mcp.fs.echo"]

[mcp.fs]
command = {json.dumps(str(python))}
args = [{json.dumps(str(fake_server_script))}]
""",
    )
    from kon.mcp import shutdown_mcp
    from kon.tools import resolve_tools_async

    try:
        tools, warnings = await resolve_tools_async()
        assert warnings == []
        names = [t.name for t in tools]
        assert "mcp_fs_echo" in names
        assert "mcp_fs_add" not in names, "electing one tool must not expose the rest"

        echo = next(t for t in tools if t.name == "mcp_fs_echo")
        result = await echo.execute(echo.params(text="hello"))
        assert result.success
        assert result.result == "hello"
    finally:
        await shutdown_mcp()


@pytest.mark.asyncio
async def test_resolve_tools_async_server_elects_all_tools(tmp_path, fake_server_script):
    home = tmp_path / "home"
    _write_config(
        home,
        f"""
[tools]
extra = ["mcp.fs"]

[mcp.fs]
command = {json.dumps(str(Path(__import__("sys").executable)))}
args = [{json.dumps(str(fake_server_script))}]
""",
    )
    from kon.mcp import shutdown_mcp
    from kon.tools import resolve_tools_async

    try:
        tools, warnings = await resolve_tools_async()
        assert warnings == []
        names = {t.name for t in tools}
        assert {"mcp_fs_echo", "mcp_fs_add"} <= names
    finally:
        await shutdown_mcp()


@pytest.mark.asyncio
async def test_unreachable_mcp_server_warns_not_fails(tmp_path):
    home = tmp_path / "home"
    _write_config(
        home,
        """
[tools]
extra = ["mcp.dead.echo"]

[mcp.dead]
command = "/nonexistent/binary/for/eva/test"
args = []
""",
    )
    from kon.mcp import shutdown_mcp
    from kon.tools import resolve_tools_async

    try:
        tools, warnings = await resolve_tools_async()
        assert not any(t.name.startswith("mcp_") for t in tools)
        assert any("mcp.dead" in w for w in warnings)
    finally:
        await shutdown_mcp()


@pytest.mark.asyncio
async def test_unknown_mcp_tool_in_election_warns(tmp_path, fake_server_script):
    home = tmp_path / "home"
    _write_config(
        home,
        f"""
[tools]
extra = ["mcp.fs.no_such_tool"]

[mcp.fs]
command = {json.dumps(str(Path(__import__("sys").executable)))}
args = [{json.dumps(str(fake_server_script))}]
""",
    )
    from kon.mcp import shutdown_mcp
    from kon.tools import resolve_tools_async

    try:
        tools, warnings = await resolve_tools_async()
        assert not any(t.name.startswith("mcp_") for t in tools)
        assert any("no_such_tool" in w for w in warnings)
    finally:
        await shutdown_mcp()


# ---------------------------------------------------------------------
# The stdio client against a real fake server
# ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stdio_connection_roundtrip(fake_server_script):
    conn = StdioConnection(
        str(Path(__import__("sys").executable)), [str(fake_server_script)], {}, 10
    )
    await conn.start()
    try:
        tools = await conn.list_tools()
        assert [t.name for t in tools] == ["echo", "add"]

        result = await conn.call_tool("add", {"a": 2, "b": 40})
        assert result["content"][0]["text"] == "42"

        # tools/list results are cached at the manager level, but the raw
        # connection answers again:
        again = await conn.list_tools()
        assert len(again) == 2
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_stdio_connection_jsonrpc_error(fake_server_script):
    conn = StdioConnection(
        str(Path(__import__("sys").executable)), [str(fake_server_script)], {}, 10
    )
    await conn.start()
    try:
        await conn.initialize()

        conn._id_counter[0] += 1
        message = {"jsonrpc": "2.0", "id": conn._id_counter[0], "method": "boom"}
        response = await conn._roundtrip(message, conn._id_counter[0])
        assert "error" in response
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_stdio_connection_closed_server_raises(monkeypatch, tmp_path):
    # A server that exits immediately: every request must fail cleanly.
    script = tmp_path / "exit_server.py"
    script.write_text("import sys; sys.exit(0)\n", encoding="utf-8")
    conn = StdioConnection(str(Path(__import__("sys").executable)), [str(script)], {}, 5)
    await conn.start()
    try:
        with pytest.raises(MCPError):
            await conn.list_tools()
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_http_connection_json_response(monkeypatch):
    """Streamable HTTP: JSON body response, session header carried."""
    from kon.mcp import HttpConnection

    response_headers = {"Content-Type": "application/json", "Mcp-Session-Id": "sess-1"}

    class FakeResponse:
        status = 200
        headers = response_headers

        async def text(self):
            return json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"ok": True}})

        async def json(self, content_type=None):
            return {"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

    headers_seen: dict = {}

    class FakeSession:
        def post(self, url, json=None, headers=None):
            headers_seen.update(headers or {})
            return FakeResponse()

        async def close(self):
            pass

    conn = HttpConnection("https://example.com/mcp", {}, 10)
    monkeypatch.setattr(conn, "_ensure_session", async_fn(FakeSession()))
    result = await conn.initialize()
    assert result == {"ok": True}
    assert conn._session_id == "sess-1"
    # The session id rides on the next request:
    headers_seen.clear()
    await conn.list_tools()
    assert headers_seen.get("Mcp-Session-Id") == "sess-1"
    await conn.close()


@pytest.mark.asyncio
async def test_http_connection_sse_response(monkeypatch):
    """Streamable HTTP: SSE response — read until the matching id arrives."""
    from kon.mcp import HttpConnection

    def fresh_lines(request_id):
        return [
            b'data: {"jsonrpc": "2.0", "method": "noise"}\n\n',
            b'data: {"jsonrpc": "2.0", "id": %d, "result": {"tools": []}}\n\n' % request_id,
        ]

    class FakeStream:
        def __init__(self, request_id):
            self._lines = fresh_lines(request_id)

        def __aiter__(self):
            return self

        async def __anext__(self):
            if not self._lines:
                raise StopAsyncIteration
            return self._lines.pop(0)

    sse_headers = {"Content-Type": "text/event-stream"}

    class FakeResponse:
        status = 200
        headers = sse_headers

        def __init__(self, request_id):
            self.content = FakeStream(request_id)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

    class FakeSession:
        def post(self, url, json=None, headers=None):
            assert json is not None
            return FakeResponse(json["id"])

        async def close(self):
            pass

    conn = HttpConnection("https://example.com/mcp", {}, 10)
    monkeypatch.setattr(conn, "_ensure_session", async_fn(FakeSession()))
    tools = await conn.list_tools()
    assert tools == []
    await conn.close()


def async_fn(value):
    async def _inner():
        return value

    return _inner
