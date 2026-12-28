"""Model Context Protocol client — the elective, freedom-preserving MCP support.

Eva recants the "no MCP" stance the way Pi did, but keeps the lesson of the
203K days: every tool schema injected into the system prompt replays in
every request until compaction. So MCP support here is **elective and
two-faced**:

- **Direct tools** — elect ``mcp.<server>`` / ``mcp.<server>.<tool>`` in
  ``[tools].extra`` and the server's tools are exposed one-for-one (schema
  cost per tool is yours to accept).
- **CodeMode pools** — group servers into ``[mcp_pools.<pool>]`` and reach
  them all through the single ``codemode`` tool: the model writes Python
  against an ``mcp.call()`` bridge and the schemas never enter the window.

Transport coverage is the two that matter in practice:

- **stdio** — spawn ``command`` and speak newline-delimited JSON-RPC over
  stdin/stdout (the classic local MCP server).
- **streamable HTTP** — POST JSON-RPC to ``url``, accepting either a plain
  JSON response or an SSE stream (the modern remote server; the
  ``Mcp-Session-Id`` response header is carried on subsequent requests).

Protocol surface used: ``initialize`` → ``notifications/initialized`` →
``tools/list`` / ``tools/call``. That is deliberately all: Eva is a tool
*consumer* here, not a resource or sampling host.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from .version import VERSION

# The newest protocol version this client speaks. Servers respond with their
# own (often older) version; per spec we work with theirs.
PROTOCOL_VERSION = "2025-06-18"

_CLIENT_INFO = {"name": "eva", "version": VERSION}


class MCPError(Exception):
    """A JSON-RPC error response from the server (or a transport failure)."""


@dataclass(frozen=True)
class MCPToolInfo:
    """One tool advertised by a server's ``tools/list``."""

    name: str
    description: str = ""
    input_schema: dict[str, Any] = field(default_factory=dict)


def _next_id(counter: list[int]) -> int:
    counter[0] += 1
    return counter[0]


class BaseConnection(ABC):
    """One live MCP server connection (JSON-RPC peer)."""

    def __init__(self, timeout_seconds: float) -> None:
        self.timeout_seconds = timeout_seconds
        self._id_counter = [0]
        self._initialized = False

    async def _request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        request_id = _next_id(self._id_counter)
        message: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params:
            message["params"] = params
        response = await self._roundtrip(message, request_id)
        if isinstance(response, dict) and "error" in response:
            error = response["error"]
            raise MCPError(
                f"{method}: {error.get('message', 'unknown error')}"
                + (f" (code {error.get('code')})" if error.get("code") is not None else "")
            )
        return response.get("result") if isinstance(response, dict) else None

    async def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params:
            message["params"] = params
        await self._send(message)

    @abstractmethod
    async def _send(self, message: dict[str, Any]) -> None: ...

    @abstractmethod
    async def _roundtrip(self, message: dict[str, Any], request_id: int) -> dict[str, Any]: ...

    async def initialize(self) -> dict[str, Any]:
        result = await self._request(
            "initialize",
            {"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": _CLIENT_INFO},
        )
        await self._notify("notifications/initialized")
        self._initialized = True
        return result if isinstance(result, dict) else {}

    async def start(self) -> None:
        """Transport setup before the first request. Default: nothing."""
        return None

    async def list_tools(self) -> list[MCPToolInfo]:
        if not self._initialized:
            await self.initialize()
        tools: list[MCPToolInfo] = []
        cursor: str | None = None
        while True:
            params: dict[str, Any] = {}
            if cursor:
                params["cursor"] = cursor
            result = await self._request("tools/list", params)
            for raw in (result or {}).get("tools", []):
                tools.append(
                    MCPToolInfo(
                        name=str(raw.get("name", "")),
                        description=str(raw.get("description", "") or ""),
                        input_schema=raw.get("inputSchema") or {},
                    )
                )
            cursor = (result or {}).get("nextCursor")
            if not cursor:
                break
        return tools

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Call a tool, returning the raw result envelope.

        ``isError`` results are returned, not raised — the caller (tool or
        codemode bridge) decides how to surface tool-level failures.
        """
        if not self._initialized:
            await self.initialize()
        result = await self._request("tools/call", {"name": name, "arguments": arguments})
        return result if isinstance(result, dict) else {}

    @abstractmethod
    async def close(self) -> None: ...


def _extract_text(result: dict[str, Any]) -> str:
    """Flatten an MCP tool result envelope to text (the content items we use)."""
    parts: list[str] = []
    for item in result.get("content", []) or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "text" and isinstance(item.get("text"), str):
            parts.append(item["text"])
        elif item.get("type") == "resource" and isinstance(item.get("resource"), dict):
            text = item["resource"].get("text")
            if isinstance(text, str):
                parts.append(text)
        else:
            parts.append(json.dumps(item, ensure_ascii=False))
    text = "\n".join(parts)
    if result.get("isError"):
        text = f"MCP tool error:\n{text}"
    return text


class StdioConnection(BaseConnection):
    """MCP over a spawned subprocess: newline-delimited JSON-RPC on stdio.

    A dedicated reader task consumes stdout so server-initiated messages
    (logging notifications, progress) never wedge the request/response
    pairing; responses are matched by id through a futures map.
    """

    def __init__(
        self, command: str, args: list[str], env: dict[str, str], timeout_seconds: float
    ) -> None:
        super().__init__(timeout_seconds)
        self._command = command
        self._args = args
        self._env = env
        self._process: asyncio.subprocess.Process | None = None
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._reader_task: asyncio.Task[None] | None = None
        self._send_lock = asyncio.Lock()

    async def start(self) -> None:
        import os

        merged_env = {**os.environ, **self._env}
        self._process = await asyncio.create_subprocess_exec(
            self._command,
            *self._args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env=merged_env,
        )
        self._reader_task = asyncio.create_task(self._read_loop())

    async def _read_loop(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        try:
            while True:
                line = await self._process.stdout.readline()
                if not line:
                    break
                self._dispatch(line)
        except asyncio.CancelledError:
            pass
        finally:
            # Fail everything still waiting — no response will ever come.
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(MCPError("MCP server closed the connection"))
            self._pending.clear()

    def _dispatch(self, line: bytes) -> None:
        try:
            message = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return  # not wire traffic (banner noise etc.) — ignore
        if not isinstance(message, dict) or "id" not in message:
            return  # server-initiated request/notification — out of scope
        request_id = message["id"]
        if not isinstance(request_id, int):
            return
        future = self._pending.pop(request_id, None)
        if future is not None and not future.done():
            future.set_result(message)

    async def _send(self, message: dict[str, Any]) -> None:
        if self._process is None or self._process.stdin is None:
            raise MCPError("stdio MCP server not started")
        line = json.dumps(message, ensure_ascii=False) + "\n"
        async with self._send_lock:
            self._process.stdin.write(line.encode("utf-8"))
            await self._process.stdin.drain()

    async def _roundtrip(self, message: dict[str, Any], request_id: int) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[request_id] = future
        try:
            await self._send(message)
            return await asyncio.wait_for(future, timeout=self.timeout_seconds)
        except TimeoutError as exc:
            self._pending.pop(request_id, None)
            raise MCPError(
                f"{message.get('method')}: timed out after {self.timeout_seconds}s"
            ) from exc
        except (MCPError, ConnectionError, OSError):
            self._pending.pop(request_id, None)
            raise

    async def close(self) -> None:
        if self._reader_task is not None:
            self._reader_task.cancel()
            self._reader_task = None
        if self._process is not None:
            try:
                if self._process.stdin is not None:
                    self._process.stdin.close()
            except Exception:
                pass
            try:
                await asyncio.wait_for(self._process.wait(), timeout=5)
            except (TimeoutError, ProcessLookupError):
                self._process.kill()
            self._process = None


class HttpConnection(BaseConnection):
    """MCP over streamable HTTP: JSON-RPC POST, JSON or SSE response.

    Uses aiohttp (already a kon dependency). The ``Mcp-Session-Id`` header
    from the initialize response is attached to every later request, per the
    streamable-HTTP transport spec. Server→client SSE requests (GET stream)
    are not consumed: Eva is a pure client here.
    """

    def __init__(self, url: str, headers: dict[str, str], timeout_seconds: float) -> None:
        super().__init__(timeout_seconds)
        self._url = url
        self._headers = {"Accept": "application/json, text/event-stream", **headers}
        self._session_id: str | None = None
        self._aio: Any = None

    async def _ensure_session(self) -> Any:
        if self._aio is None:
            import aiohttp

            timeout = aiohttp.ClientTimeout(total=self.timeout_seconds)
            self._aio = aiohttp.ClientSession(timeout=timeout)
        return self._aio

    async def _send(self, message: dict[str, Any]) -> None:  # pragma: no cover
        # HTTP has no push channel for notifications; they are folded into
        # the next POST (the spec's "MAY be batched" is honoured trivially by
        # simply not sending notifications at all).
        return

    async def _roundtrip(self, message: dict[str, Any], request_id: int) -> dict[str, Any]:
        aio = await self._ensure_session()
        headers = dict(self._headers)
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        try:
            async with aio.post(self._url, json=message, headers=headers) as resp:
                session_header = resp.headers.get("Mcp-Session-Id")
                if session_header and self._session_id is None:
                    self._session_id = session_header
                if resp.status >= 400:
                    body = (await resp.text())[:500]
                    raise MCPError(f"HTTP {resp.status} from MCP server: {body}")
                content_type = resp.headers.get("Content-Type", "")
                if "text/event-stream" in content_type:
                    return await self._read_sse_response(resp, request_id)
                payload = await resp.json(content_type=None)
                if isinstance(payload, list):
                    payload = next((item for item in payload if item.get("id") == request_id), {})
                return payload if isinstance(payload, dict) else {}
        except TimeoutError as exc:
            raise MCPError(
                f"{message.get('method')}: timed out after {self.timeout_seconds}s"
            ) from exc

    async def _read_sse_response(self, resp: Any, request_id: int) -> dict[str, Any]:
        """Read an SSE stream until the JSON-RPC response with our id arrives."""
        buffer: dict[str, Any] | None = None
        async for raw in resp.content:
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line.startswith("data:"):
                continue
            data = line[len("data:") :].strip()
            if not data or data == "[DONE]":
                continue
            try:
                message = json.loads(data)
            except json.JSONDecodeError:
                continue
            if isinstance(message, dict) and message.get("id") == request_id:
                buffer = message
                break
        if buffer is None:
            raise MCPError("SSE stream ended without a JSON-RPC response")
        return buffer

    async def close(self) -> None:
        if self._aio is not None:
            with contextlib.suppress(Exception):
                await self._aio.close()
            self._aio = None


# =================================================================================================
# Connection manager (per-process cache)
# =================================================================================================


class MCPManager:
    """Owns one connection per configured MCP server, lazily connected.

    Connections live for the process (the TUI / ``eva serve`` lifetime): a
    stdio server is spawned once and reused for every call. ``shutdown()``
    closes everything (called at app exit; also safe to call repeatedly).
    """

    def __init__(self) -> None:
        self._connections: dict[str, BaseConnection] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._tools_cache: dict[str, list[MCPToolInfo]] = {}

    def _lock(self, name: str) -> asyncio.Lock:
        if name not in self._locks:
            self._locks[name] = asyncio.Lock()
        return self._locks[name]

    def _build_connection(self, name: str) -> BaseConnection:
        from .config import get_config

        servers = get_config().mcp
        if name not in servers:
            raise MCPError(f"no [mcp.{name}] section in config.toml")
        spec = servers[name]
        if spec.transport == "http":
            return HttpConnection(spec.url.strip(), spec.headers, spec.timeout_seconds)
        if not spec.command.strip():
            raise MCPError(f"[mcp.{name}] defines neither url nor command")
        return StdioConnection(spec.command.strip(), spec.args, spec.env, spec.timeout_seconds)

    async def connection(self, name: str) -> BaseConnection:
        async with self._lock(name):
            conn = self._connections.get(name)
            if conn is None:
                conn = self._build_connection(name)
                try:
                    await conn.start()
                    await conn.initialize()
                except Exception:
                    await conn.close()
                    raise
                self._connections[name] = conn
            return conn

    async def tools(self, name: str) -> list[MCPToolInfo]:
        """List tools for a server (cached per process; MCP toolsets are
        static for our use). Connects on first call."""
        async with self._lock(name):
            cached = self._tools_cache.get(name)
        if cached is not None:
            return cached
        conn = await self.connection(name)
        tools = await conn.list_tools()
        async with self._lock(name):
            self._tools_cache[name] = tools
        return tools

    async def call(self, server: str, tool: str, arguments: dict[str, Any]) -> str:
        """Call ``<server>.<tool>`` and return the flattened text result."""
        conn = await self.connection(server)
        result = await conn.call_tool(tool, arguments)
        return _extract_text(result)

    async def shutdown(self) -> None:
        for name, conn in list(self._connections.items()):
            with contextlib.suppress(Exception):
                await conn.close()
            self._connections.pop(name, None)
        self._tools_cache.clear()


_manager: MCPManager | None = None


def get_mcp_manager() -> MCPManager:
    global _manager
    if _manager is None:
        _manager = MCPManager()
    return _manager


async def shutdown_mcp() -> None:
    global _manager
    if _manager is not None:
        await _manager.shutdown()
        _manager = None


# =================================================================================================
# Elective naming: mcp.<server>[.<tool>]
# =================================================================================================

MCP_PREFIX = "mcp."


def parse_mcp_elective(name: str) -> tuple[str, str | None] | None:
    """Parse an elective tool name into ``(server, tool_or_None)``.

    ``mcp.filesystem`` → ``("filesystem", None)``; ``mcp.fs.read_file`` →
    ``("fs", "read_file")``. None for non-MCP names.
    """
    if not name.startswith(MCP_PREFIX):
        return None
    rest = name[len(MCP_PREFIX) :]
    if not rest:
        return None
    server, _, tool = rest.partition(".")
    return (server, tool or None)


def sanitized_tool_name(server: str, tool: str) -> str:
    """The exposed tool name for an MCP tool: ``mcp_<server>_<tool>``.

    Model-facing names must match ``[a-zA-Z0-9_-]`` (OpenAI/Anthropic both
    enforce that pattern), so everything else becomes ``_``.
    """

    def keep(part: str) -> str:
        return "".join(c if c.isalnum() or c in "_-" else "_" for c in part)

    return f"mcp_{keep(server)}_{keep(tool)}"


async def collect_mcp_tools(electives: list[str]) -> tuple[list[Any], list[str]]:
    """Build BaseTool instances for the elected MCP tools.

    ``electives`` carries the MCP-prefixed entries of ``[tools].extra`` (plus
    any CLI extras): ``mcp.<server>`` exposes every tool the server lists,
    ``mcp.<server>.<tool>`` exposes exactly one. Returns ``(tools,
    warnings)`` — a server that cannot be reached yields a warning, never an
    exception: elective tools must not take the session down.
    """
    from .tools.mcp import MCPTool

    tools: list[Any] = []
    warnings: list[str] = []
    wanted: dict[str, set[str | None]] = {}
    for elective in electives:
        parsed = parse_mcp_elective(elective)
        if parsed is None:
            continue
        server, tool = parsed
        wanted.setdefault(server, set()).add(tool)

    manager = get_mcp_manager()
    for server, tool_names in wanted.items():
        try:
            available = await manager.tools(server)
        except Exception as e:
            warnings.append(f"mcp.{server}: unreachable ({e})")
            continue
        if tool_names is None or None in tool_names:
            selected = available
        else:
            elected = {name for name in tool_names if name is not None}
            known = {t.name for t in available}
            selected = [t for t in available if t.name in elected]
            for missing in sorted(elected - known):
                warnings.append(f"mcp.{server}: unknown tool {missing!r}")
        for info in selected:
            tools.append(MCPTool(server=server, info=info))
    return tools, warnings


def log(message: str) -> None:  # pragma: no cover - tiny debug helper
    print(message, file=sys.stderr)
