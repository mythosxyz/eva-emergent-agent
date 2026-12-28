"""The ``codemode`` tool — CodeMode for pools of MCP servers.

The Pi thesis (and the 203K-days lesson in one shape): injecting every MCP
tool's JSON schema into the context is the bloat — a pool of thirty servers
can eat half a small window before the first real token. CodeMode flips it:
the model gets **one** tool that runs a Python snippet with an injected
``mcp`` bridge, and the schemas stay on disk, reachable by code.

    await mcp.call("fs.read_file", {"path": "/tmp/x"})
    rows = await mcp.call("gh.search_issues", {"q": "window"}, limit=5)

The snippet is compiled into an async function (top-level ``await`` works),
runs in-process with the caller's permissions, and everything it ``print``s
comes back as the tool result — truncated to ``[codemode].max_output_chars``
because a result replays in every request until compaction.

Pools are declared in ``[mcp_pools.<name>]`` (groups of ``[mcp.*]``
servers); the tool description lists only names and one-line summaries. The
model discovers exact arguments with ``mcp.describe("<server>.<tool>")``
from inside a snippet — pull, not push.

This is not a security boundary. The snippet runs with the agent's own
powers (the ``bash`` tool already grants that much); the point is context
economy and batch composition, not sandboxing.
"""

from __future__ import annotations

import asyncio
import json
import textwrap
import traceback
from typing import Any

from pydantic import BaseModel, Field

from ..config import get_config
from ..core.types import ToolResult
from ..mcp import get_mcp_manager
from ._tool_utils import ToolCancelledError, await_task_or_cancel
from .base import BaseTool


class CodeModeParams(BaseModel):
    code: str = Field(description="Python source. Top-level await is allowed.")


class _MCPBridge:
    """The ``mcp`` object injected into codemode snippets."""

    def __init__(self, servers: dict[str, list[str]], max_tool_output_chars: int) -> None:
        # server -> allowed tool names ([] = everything)
        self._servers = servers
        self._max_chars = max_tool_output_chars

    def _check(self, server: str, tool: str | None) -> None:
        if server not in self._servers:
            raise ValueError(
                f"server {server!r} is not in this codemode pool "
                f"(available: {', '.join(sorted(self._servers)) or 'none'})"
            )
        allowed = self._servers[server]
        if tool and allowed and tool not in allowed:
            raise ValueError(f"tool {tool!r} is not elected for server {server!r}")

    async def call(self, target: str, arguments: dict[str, Any] | None = None) -> str:
        """Call ``"<server>.<tool>"`` and return the text result.

        MCP tool errors are returned as text (prefixed ``MCP tool error:``)
        rather than raised: batch code should decide what a partial failure
        means instead of dying on the first one.
        """
        server, _, tool = target.partition(".")
        if not tool:
            raise ValueError(f"target must be '<server>.<tool>', got {target!r}")
        self._check(server, tool)
        text = await get_mcp_manager().call(server, tool, dict(arguments or {}))
        if self._max_chars and len(text) > self._max_chars:
            text = (
                text[: self._max_chars]
                + f"\n[codemode: tool output truncated at {self._max_chars} chars]"
            )
        return text

    async def describe(self, target: str) -> str:
        """The full JSON schema for ``"<server>.<tool>"`` — argument discovery
        from inside a snippet, without ever putting it in the system prompt."""
        server, _, tool = target.partition(".")
        if not tool:
            raise ValueError(f"target must be '<server>.<tool>', got {target!r}")
        self._check(server, tool)
        for info in await get_mcp_manager().tools(server):
            if info.name == tool:
                return json.dumps(
                    {
                        "name": info.name,
                        "description": info.description,
                        "input": info.input_schema,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
        raise ValueError(f"server {server!r} does not list tool {tool!r}")

    async def targets(self) -> list[str]:
        """Every ``"<server>.<tool>"`` reachable from this pool."""
        manager = get_mcp_manager()
        result: list[str] = []
        for server in self._servers:
            try:
                for info in await manager.tools(server):
                    result.append(f"{server}.{info.name}")
            except Exception as e:
                result.append(f"{server}.<unreachable: {e}>")
        return result


class CodeModeTool(BaseTool):
    """One tool, whole pools of MCP servers behind it."""

    def __init__(self) -> None:
        self.name = "codemode"
        self.params = CodeModeParams
        self.mutating = True  # pool tools may mutate; gate behind approvals
        self.tool_icon = "⌨"
        self.prompt_guidelines = (
            "Prefer codemode over calling mcp_* tools one at a time when a task "
            "needs several MCP calls: batch them in one snippet.",
        )
        cfg = get_config()
        self._cfg = cfg.codemode
        self.description = self._build_description(cfg)

    def _build_description(self, cfg: Any) -> str:
        pools = self._resolve_pools(cfg)
        lines = [
            "Run a Python snippet with an injected `mcp` bridge to reach pools of MCP"
            " servers in batch. Top-level `await` works. Everything you print() is"
            ' returned as the result. API: `await mcp.call("<server>.<tool>", args)`'
            " (tool errors come back as text, not exceptions),"
            ' `await mcp.describe("<server>.<tool>")` (full argument schema),'
            " `await mcp.targets()` (all reachable targets). Use describe() first when"
            " unsure of a tool's arguments.",
            "",
            "Reachable servers:",
        ]
        if not pools:
            lines.append(
                "  (no pools configured — declare [mcp.*] servers and [mcp_pools.*] groups)"
            )
        for pool_name, servers in pools.items():
            pool_cfg = get_config().mcp_pools.get(pool_name)
            label = f"  {pool_name}:"
            if pool_cfg and pool_cfg.description.strip():
                label += f" {pool_cfg.description.strip()}"
            lines.append(label)
            for server, tools in servers.items():
                if tools:
                    lines.append(f"    {server}: {', '.join(tools)}")
                else:
                    lines.append(f"    {server}")
        return "\n".join(lines)

    def _resolve_pools(self, cfg: Any) -> dict[str, dict[str, list[str]]]:
        """pool name -> {server: [tool names]} for the configured election.

        ``[codemode].pools`` restricts which pools are visible (empty = all).
        A pool server entry may be ``"gh"`` (whole server) or ``"gh:issue_a,
        issue_b"`` (elected tools only — the schema discipline applies to
        pools too).
        """
        pools_cfg = cfg.mcp_pools
        selected = cfg.codemode.pools or list(pools_cfg.keys())
        resolved: dict[str, dict[str, list[str]]] = {}
        for pool_name in selected:
            pool = pools_cfg.get(pool_name)
            if pool is None:
                continue
            servers: dict[str, list[str]] = {}
            for entry in pool.servers:
                server, _, raw_tools = entry.partition(":")
                server = server.strip()
                if not server:
                    continue
                tools = [t.strip() for t in raw_tools.split(",") if t.strip()]
                servers[server] = tools
            resolved[pool_name] = servers
        return resolved

    def format_call(self, params: CodeModeParams) -> str:
        first = params.code.strip().splitlines()[0][:100] if params.code.strip() else ""
        return first

    async def execute(
        self, params: CodeModeParams, cancel_event: asyncio.Event | None = None
    ) -> ToolResult:
        cfg = self._cfg
        pools = self._resolve_pools(get_config())
        servers: dict[str, list[str]] = {}
        for pool_servers in pools.values():
            for server, tools in pool_servers.items():
                # A server reachable from two pools gets the union of its elections.
                existing = set(servers.get(server, []))
                existing.update(tools)
                servers[server] = sorted(existing)

        bridge = _MCPBridge(servers, cfg.max_tool_output_chars)
        output: list[str] = []

        def _print(*args: Any, sep: str = " ", **_: Any) -> None:
            output.append(sep.join(str(a) for a in args))

        glb: dict[str, Any] = {"print": _print, "mcp": bridge, "asyncio": asyncio, "json": json}
        source = textwrap.indent(textwrap.dedent(params.code).strip("\n"), "    ")
        wrapper = f"async def __codemode__():\n{source}\n"
        try:
            exec(compile(wrapper, "<codemode>", "exec"), glb)
            work = asyncio.ensure_future(glb["__codemode__"]())
            try:
                # wait_for cancellation propagates into the inner await and
                # so into `work`; await_task_or_cancel races the user's ESC.
                await asyncio.wait_for(
                    await_task_or_cancel(work, cancel_event), timeout=cfg.timeout_seconds
                )
            except TimeoutError:
                return ToolResult(
                    success=False,
                    result=(
                        f"codemode: snippet exceeded timeout_seconds "
                        f"({cfg.timeout_seconds}s) and was cancelled"
                    ),
                    ui_summary=f"timeout after {cfg.timeout_seconds}s",
                )
        except ToolCancelledError:
            raise
        except SyntaxError as e:
            return ToolResult(
                success=False,
                result=f"codemode syntax error: {e}",
                ui_summary=f"syntax error line {e.lineno}",
            )
        except Exception as e:
            tb = traceback.format_exc(limit=6)
            return ToolResult(
                success=False,
                result=f"codemode error: {type(e).__name__}: {e}\n\n{tb}",
                ui_summary=f"{type(e).__name__}: {e}"[:120],
            )

        text = "\n".join(output)
        if cfg.max_output_chars and len(text) > cfg.max_output_chars:
            notice = (
                f"\n[codemode: output truncated at {cfg.max_output_chars} chars — "
                "print less, or filter in the snippet]"
            )
            text = text[: cfg.max_output_chars] + notice
        summary = (
            text.strip().splitlines()[0][:120]
            if text.strip()
            else "(no output — print() something)"
        )
        return ToolResult(
            success=True, result=text or "(no output — print() something)", ui_summary=summary
        )
