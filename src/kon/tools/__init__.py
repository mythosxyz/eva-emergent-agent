from ..core.types import ToolDefinition
from .base import BaseTool
from .bash import BashTool
from .edit import EditTool
from .find import FindTool
from .grep import GrepTool
from .read import ReadTool
from .web_fetch import WebFetchTool
from .web_search import WebSearchTool
from .write import WriteTool

CODENAME_TOOL_NAME = "codemode"

__all__ = [
    "CODENAME_TOOL_NAME",
    "DEFAULT_TOOLS",
    "EXTRA_TOOLS",
    "BaseTool",
    "BashTool",
    "EditTool",
    "FindTool",
    "GrepTool",
    "ReadTool",
    "WebFetchTool",
    "WebSearchTool",
    "WriteTool",
    "apply_tool_overrides",
    "get_tool",
    "get_tool_definitions",
    "get_tools",
    "reset_tool_overrides",
    "resolve_dynamic_tools",
    "resolve_tools",
    "resolve_tools_async",
    "tools_by_name",
]

all_tools = [
    ReadTool(),
    EditTool(),
    WriteTool(),
    BashTool(),
    GrepTool(),
    FindTool(),
    WebSearchTool(),
    WebFetchTool(),
]

tools_by_name: dict[str, BaseTool] = {tool.name: tool for tool in all_tools}
DEFAULT_TOOLS: list[str] = ["read", "edit", "write", "bash", "grep", "find"]
EXTRA_TOOLS: list[str] = ["web_search", "web_fetch"]

# Built-in description/guidelines per tool, captured before any config override
# is applied. Used to restore defaults on re-resolution instead of poking at
# instance __dict__ internals.
_BUILTIN_PROSE: dict[str, tuple[str, tuple[str, ...]]] = {
    tool.name: (tool.description, tool.prompt_guidelines) for tool in all_tools
}


def get_tools(names: list[str]) -> list[BaseTool]:
    return [tool for tool in all_tools if tool.name in names]


def get_tool(tool_name: str) -> BaseTool | None:
    return tools_by_name.get(tool_name)


def apply_tool_overrides(tools: list[BaseTool] | None = None) -> None:
    """Apply [tools.overrides] description/guideline overrides from config.

    Tool instances are process-wide singletons, so this mutates them in place.
    Instance-level values are cleared first so re-resolution after a config
    reload never stacks overrides on top of earlier ones.
    """
    from ..config import get_config

    overrides = get_config().tools.overrides
    for tool in tools if tools is not None else all_tools:
        tool.description, tool.prompt_guidelines = _BUILTIN_PROSE[tool.name]
        override = overrides.get(tool.name)
        if override is None:
            continue
        if override.description.strip():
            tool.description = override.description
        guidelines = tuple(g for g in override.prompt_guidelines if g.strip())
        if guidelines:
            tool.prompt_guidelines = guidelines


def reset_tool_overrides() -> None:
    """Reset all tools to their built-in descriptions and guidelines."""
    for tool in all_tools:
        tool.description, tool.prompt_guidelines = _BUILTIN_PROSE[tool.name]


def resolve_tools(*, extra_tools: list[str] | None = None) -> tuple[list[BaseTool], list[str]]:
    """Resolve the active tool set from config plus CLI extras.

    Combines [tools].extra with any CLI-provided extras, removes tools listed
    in [tools].disabled (any tool can be disabled, not just extras), and
    applies [tools.overrides]. Returns (tools, warnings); warnings describe
    unknown names so callers can surface them (launch warnings in the TUI,
    stderr in headless mode).

    MCP electives (``mcp.<server>`` / ``mcp.<server>.<tool>``) are validated
    here but not connected — listing an MCP server's tools needs ``tools/list``
    round trips, so async callers use :func:`resolve_tools_async`, which runs
    this first and then appends the live MCP tools.
    """
    from ..config import get_config

    cfg = get_config().tools
    warnings: list[str] = []

    merged = list(dict.fromkeys(cfg.extra + (extra_tools or [])))
    extras = [n for n in merged if n in EXTRA_TOOLS]
    for name in merged:
        if name not in EXTRA_TOOLS and name != CODENAME_TOOL_NAME:
            warnings.append(f"unknown extra tool: {name!r}")

    for name in cfg.disabled:
        if name not in tools_by_name and name != CODENAME_TOOL_NAME:
            warnings.append(f"unknown disabled tool: {name!r}")

    names = [n for n in DEFAULT_TOOLS + extras if n not in cfg.disabled]
    tools = get_tools(names)
    apply_tool_overrides(tools)
    return tools, warnings


async def resolve_dynamic_tools(
    *, extra_tools: list[str] | None = None
) -> tuple[list[BaseTool], list[str]]:
    """The dynamic (connection-needing) additions: elected MCP tools + codemode.

    Called by :func:`resolve_tools_async` and by the TUI, which resolves its
    built-ins synchronously at construction (no event loop yet) and appends
    these once mounted. ``extra_tools`` carries every elective name — MCP
    ones are matched here, ``codemode`` is honoured as a plain name.
    """
    from ..config import get_config
    from ..mcp import MCP_PREFIX, collect_mcp_tools, parse_mcp_elective
    from .codemode import CodeModeTool

    cfg = get_config().tools
    merged = list(dict.fromkeys(cfg.extra + (extra_tools or [])))
    warnings: list[str] = []

    mcp_electives = [
        n for n in merged if n.startswith(MCP_PREFIX) and parse_mcp_elective(n) is not None
    ]
    disabled = set(cfg.disabled)
    tools: list[BaseTool] = []
    if CODENAME_TOOL_NAME in merged and CODENAME_TOOL_NAME not in disabled:
        tools.append(CodeModeTool())
    mcp_tools, mcp_warnings = await collect_mcp_tools(
        [n for n in mcp_electives if n not in disabled]
    )
    tools.extend(mcp_tools)
    warnings.extend(mcp_warnings)
    return tools, warnings


async def resolve_tools_async(
    *, extra_tools: list[str] | None = None
) -> tuple[list[BaseTool], list[str]]:
    """The async resolve: built-ins first, then elected MCP tools + codemode.

    MCP electives need ``tools/list`` round trips against the configured
    servers, so the MCP-prefixed names are pulled out of the generic "unknown
    extra tool" warning and resolved through :mod:`kon.mcp` — an unreachable
    server becomes a targeted warning, never a session failure (elective
    tools must not take the agent down). ``codemode`` is a normal extra
    whose single instance carries the whole configured pool set.
    """
    from ..config import get_config
    from ..mcp import MCP_PREFIX, parse_mcp_elective

    cfg = get_config().tools
    merged = list(dict.fromkeys(cfg.extra + (extra_tools or [])))

    builtin_electives = [
        n for n in merged if not (n.startswith(MCP_PREFIX) and parse_mcp_elective(n) is not None)
    ]
    base_tools, base_warnings = resolve_tools(extra_tools=builtin_electives)
    warnings = [
        w
        for w in base_warnings
        if not (
            w.startswith("unknown extra tool: 'mcp.")
            or (
                w == f"unknown disabled tool: {CODENAME_TOOL_NAME!r}"
                and CODENAME_TOOL_NAME in merged
            )
        )
    ]

    dynamic_tools, dynamic_warnings = await resolve_dynamic_tools(extra_tools=extra_tools)
    base_tools.extend(dynamic_tools)
    warnings.extend(dynamic_warnings)
    return base_tools, warnings


def get_tool_definitions(tools: list[BaseTool]) -> list[ToolDefinition]:
    return [
        ToolDefinition(
            name=tool.name,
            description=tool.description,
            parameters=tool.params.model_json_schema(),
        )
        for tool in tools
    ]
