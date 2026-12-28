"""CodeMode — one tool over pools of MCP servers, schemas out of the window.

The tool compiles a Python snippet (top-level await works), injects an
``mcp`` bridge, and returns captured stdout. Tests run against a fake
manager bridge — the connection layer is covered by test_mcp.py.
"""

from pathlib import Path

import pytest

from kon import reset_config


def _write_config(home: Path, body: str) -> None:
    config_dir = home / ".config" / "eva"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "config.toml").write_text(body, encoding="utf-8")
    reset_config()


class FakeManager:
    """The bridge backend: servers/tools it answers, calls it records."""

    def __init__(self, servers: dict[str, dict[str, str]]):
        # server -> {tool: text result}
        self._servers = servers
        self.calls: list[tuple[str, str, dict]] = []

    async def call(self, server: str, tool: str, arguments: dict) -> str:
        self.calls.append((server, tool, arguments))
        if server not in self._servers or tool not in self._servers[server]:
            raise KeyError(f"{server}.{tool}")
        return self._servers[server][tool]

    async def tools(self, server: str):
        from kon.mcp import MCPToolInfo

        return [
            MCPToolInfo(name=name, description=f"{server}.{name}")
            for name in self._servers.get(server, {})
        ]


def _text(result) -> str:
    assert result.result is not None
    return result.result


@pytest.fixture
def codemode_config(tmp_path):
    home = tmp_path / "home"
    _write_config(
        home,
        """
[mcp.fs]
command = "unused"

[mcp.gh]
command = "unused"

[mcp_pools.research]
description = "docs + issues"
servers = ["fs", "gh"]

[codemode]
timeout_seconds = 5
max_output_chars = 500
max_tool_output_chars = 50
""",
    )
    reset_config()
    return home


def _tool():
    from kon.tools.codemode import CodeModeTool

    return CodeModeTool()


def _patch_manager(monkeypatch, manager):
    import kon.tools.codemode as codemode_module

    monkeypatch.setattr(codemode_module, "get_mcp_manager", lambda: manager)


# ---------------------------------------------------------------------
# Description: names and one-liners, never full schemas
# ---------------------------------------------------------------------


def test_description_lists_pools_and_servers_but_not_schemas(codemode_config):
    tool = _tool()
    assert "mcp.call" in tool.description
    assert "research" in tool.description
    assert "fs" in tool.description and "gh" in tool.description
    assert "docs + issues" in tool.description
    assert '"type"' not in tool.description, "JSON schemas must not ride along"


def test_codemode_is_elected_not_default(codemode_config):
    from kon.tools import DEFAULT_TOOLS, EXTRA_TOOLS, resolve_tools

    assert "codemode" not in DEFAULT_TOOLS
    assert "codemode" not in EXTRA_TOOLS
    tools, _ = resolve_tools()
    assert all(t.name != "codemode" for t in tools)


# ---------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_executes_snippet_and_captures_print(codemode_config, monkeypatch):
    manager = FakeManager({"fs": {"read_file": "hello from mcp"}})
    _patch_manager(monkeypatch, manager)
    tool = _tool()

    result = await tool.execute(
        tool.params(
            code="""
text = await mcp.call("fs.read_file", {"path": "/tmp/x"})
print("got:", text)
"""
        )
    )
    assert result.success
    assert "got: hello from mcp" in _text(result)
    assert manager.calls == [("fs", "read_file", {"path": "/tmp/x"})]


@pytest.mark.asyncio
async def test_batch_multiple_servers_in_one_snippet(codemode_config, monkeypatch):
    """The point of CodeMode: N MCP calls, one tool call, one tool result."""
    manager = FakeManager(
        {"fs": {"read_file": "file body"}, "gh": {"search_issues": "issue list"}}
    )
    _patch_manager(monkeypatch, manager)
    tool = _tool()

    result = await tool.execute(
        tool.params(
            code="""
file = await mcp.call("fs.read_file", {})
issues = await mcp.call("gh.search_issues", {"q": "window"})
print(file, "|", issues)
"""
        )
    )
    assert result.success
    assert "file body | issue list" in _text(result)
    assert len(manager.calls) == 2


@pytest.mark.asyncio
async def test_rejects_server_outside_pool(codemode_config, monkeypatch):
    manager = FakeManager({"other": {"tool": "x"}})
    _patch_manager(monkeypatch, manager)
    tool = _tool()

    result = await tool.execute(tool.params(code='await mcp.call("other.tool", {})'))
    assert not result.success
    assert "not in this codemode pool" in _text(result)


@pytest.mark.asyncio
async def test_tool_error_comes_back_as_text_not_exception(codemode_config, monkeypatch):
    """MCP tool errors are data in codemode: batch code decides what a
    partial failure means instead of dying on the first one."""

    class ErroringManager(FakeManager):
        async def call(self, server, tool, arguments):
            if tool == "bad":
                return "MCP tool error:\nupstream exploded"
            return await super().call(server, tool, arguments)

    manager = ErroringManager({"fs": {"read_file": "x", "bad": ""}})
    _patch_manager(monkeypatch, manager)
    tool = _tool()

    result = await tool.execute(
        tool.params(
            code="""
err = await mcp.call("fs.bad", {})
good = await mcp.call("fs.read_file", {})
print(err.strip().splitlines()[-1], good)
"""
        )
    )
    assert result.success
    assert "upstream exploded x" in _text(result)


@pytest.mark.asyncio
async def test_describe_and_targets_discovery(codemode_config, monkeypatch):
    manager = FakeManager({"fs": {"read_file": "x"}, "gh": {"search_issues": "y"}})
    _patch_manager(monkeypatch, manager)
    tool = _tool()

    result = await tool.execute(
        tool.params(
            code="""
targets = await mcp.targets()
print(sorted(targets))
schema = json.loads(await mcp.describe("fs.read_file"))
print(schema["name"])
"""
        )
    )
    assert result.success
    assert "['fs.read_file', 'gh.search_issues']" in _text(result)
    assert "read_file" in _text(result)


@pytest.mark.asyncio
async def test_syntax_error_is_a_clean_result(codemode_config, monkeypatch):
    _patch_manager(monkeypatch, FakeManager({}))
    tool = _tool()
    result = await tool.execute(tool.params(code="def broken(:\n    pass"))
    assert not result.success
    assert "syntax error" in _text(result)


@pytest.mark.asyncio
async def test_runtime_error_includes_traceback(codemode_config, monkeypatch):
    _patch_manager(monkeypatch, FakeManager({}))
    tool = _tool()
    result = await tool.execute(tool.params(code='raise ValueError("boom")'))
    assert not result.success
    assert "ValueError: boom" in _text(result)
    assert "Traceback" in _text(result)


@pytest.mark.asyncio
async def test_snippet_timeout_enforced(codemode_config, monkeypatch):
    _patch_manager(monkeypatch, FakeManager({}))
    tool = _tool()
    result = await tool.execute(tool.params(code="await asyncio.sleep(100)"))
    assert not result.success
    assert "timeout" in _text(result).lower()


@pytest.mark.asyncio
async def test_output_truncated_to_budget(codemode_config, monkeypatch):
    _patch_manager(monkeypatch, FakeManager({}))
    tool = _tool()
    result = await tool.execute(tool.params(code="print(" + '"x" * 1000' + ")"))
    assert result.success
    assert len(_text(result)) <= 500 + 200  # budget + truncation notice
    assert "truncated" in _text(result)


@pytest.mark.asyncio
async def test_tool_output_truncated_to_its_own_budget(codemode_config, monkeypatch):
    manager = FakeManager({"fs": {"read_file": "y" * 5000}})
    _patch_manager(monkeypatch, manager)
    tool = _tool()

    result = await tool.execute(
        tool.params(
            code='text = await mcp.call("fs.read_file", {})\nprint(len(text))\nprint(text[-12:])'
        )
    )
    assert result.success
    # The bridge truncated to max_tool_output_chars (50) + its notice line —
    # the snippet sees the bounded text, never the 5000-char original.
    lines = _text(result).strip().splitlines()
    assert int(lines[0]) < 5000
    assert lines[1].endswith("50 chars]")


# ---------------------------------------------------------------------
# resolve_tools_async integration
# ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resolve_tools_async_appends_codemode(codemode_config, monkeypatch):
    home = codemode_config
    config_dir = home / ".config" / "eva"
    (config_dir / "config.toml").write_text(
        """
[tools]
extra = ["codemode"]

[codemode]
pools = []
""",
        encoding="utf-8",
    )
    reset_config()
    from kon.tools import resolve_tools_async

    tools, warnings = await resolve_tools_async()
    assert warnings == []
    assert any(t.name == "codemode" for t in tools)


@pytest.mark.asyncio
async def test_disabled_codemode_neither_exposed_nor_warning(codemode_config):
    home = codemode_config
    config_dir = home / ".config" / "eva"
    (config_dir / "config.toml").write_text(
        """
[tools]
extra = ["codemode"]
disabled = ["codemode"]
""",
        encoding="utf-8",
    )
    reset_config()
    from kon.tools import resolve_tools_async

    tools, warnings = await resolve_tools_async()
    assert all(t.name != "codemode" for t in tools)
    assert warnings == []
