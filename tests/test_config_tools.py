"""Tests for [tools] config safety: disabling tools and overriding prose.

Incident background: a seat (a GLM-5 Eva agent with no vision support) used
the read tool on a PNG; the base64 image in the tool result was rejected at
the API level and the whole session broke until the offending turns were
removed from current.jsonl by hand. Operators need config-level control over
which tools exist at all and what the model is told about them — not just
over the extra tools.
"""

from __future__ import annotations

import pytest

from kon import Config, get_config, reset_config
from kon.tools import DEFAULT_TOOLS, get_tools, reset_tool_overrides, resolve_tools, tools_by_name


@pytest.fixture(autouse=True)
def _clean_tool_overrides():
    reset_tool_overrides()
    yield
    reset_tool_overrides()


def _set_tools_config(monkeypatch, *, extra=None, disabled=None, overrides=None) -> None:
    from kon.config import ToolOverrideConfig

    cfg = get_config()
    monkeypatch.setattr(cfg.tools, "extra", extra or [])
    monkeypatch.setattr(cfg.tools, "disabled", disabled or [])
    monkeypatch.setattr(
        cfg.tools,
        "overrides",
        {
            name: ToolOverrideConfig(**fields) if isinstance(fields, dict) else fields
            for name, fields in (overrides or {}).items()
        },
    )


# ---------------------------------------------------------------------------
# Config schema
# ---------------------------------------------------------------------------


def test_tools_config_defaults():
    reset_config()
    cfg = get_config()
    assert cfg.tools.extra == ["web_search", "web_fetch"]  # shipped default
    assert cfg.tools.disabled == []
    assert cfg.tools.overrides == {}


def test_config_schema_parses_disabled_and_overrides():
    config = Config(
        {
            "llm": {
                "default_provider": "openai",
                "default_model": "gpt-5.5",
                "default_thinking_level": "low",
                "system_prompt": {"content": "x"},
            },
            "tools": {
                "disabled": ["bash", "read"],
                "overrides": {
                    "read": {
                        "description": "Text files only.",
                        "prompt_guidelines": ["Never read images."],
                    }
                },
            },
        }
    )
    assert config.tools.disabled == ["bash", "read"]
    assert config.tools.overrides["read"].description == "Text files only."
    assert config.tools.overrides["read"].prompt_guidelines == ["Never read images."]


# ---------------------------------------------------------------------------
# resolve_tools: disabling + extras + warnings
# ---------------------------------------------------------------------------


def test_resolve_tools_default_set(monkeypatch):
    reset_config()
    _set_tools_config(monkeypatch, extra=[])
    tools, warnings = resolve_tools()
    assert [t.name for t in tools] == DEFAULT_TOOLS
    assert warnings == []


def test_resolve_tools_extras_from_config_and_cli(monkeypatch):
    reset_config()
    _set_tools_config(monkeypatch, extra=["web_search"])
    tools, warnings = resolve_tools(extra_tools=["web_fetch"])
    names = [t.name for t in tools]
    assert names == [*DEFAULT_TOOLS, "web_search", "web_fetch"]
    assert warnings == []


def test_resolve_tools_can_disable_default_tools(monkeypatch):
    """Any tool can be disabled — not just the extra ones."""
    reset_config()
    _set_tools_config(monkeypatch, extra=["web_search"], disabled=["bash", "web_search"])
    tools, warnings = resolve_tools()
    names = [t.name for t in tools]
    assert "bash" not in names
    assert "web_search" not in names
    assert "read" in names  # siblings survive
    assert warnings == []


def test_resolve_tools_disabling_everything_yields_empty(monkeypatch):
    reset_config()
    _set_tools_config(monkeypatch, extra=[], disabled=list(DEFAULT_TOOLS))
    tools, warnings = resolve_tools()
    assert tools == []
    assert warnings == []


def test_resolve_tools_warns_on_unknown_names(monkeypatch):
    reset_config()
    _set_tools_config(monkeypatch, extra=["bogus_extra"], disabled=["bogus_disabled"])
    _tools, warnings = resolve_tools()
    assert "unknown extra tool: 'bogus_extra'" in warnings
    assert "unknown disabled tool: 'bogus_disabled'" in warnings


# ---------------------------------------------------------------------------
# resolve_tools: description / prompt guideline overrides
# ---------------------------------------------------------------------------


def test_resolve_tools_applies_overrides(monkeypatch):
    reset_config()
    _set_tools_config(
        monkeypatch,
        overrides={
            "read": {
                "description": "Read text files only. No image support.",
                "prompt_guidelines": ["Use read for text files", "Never read images"],
            }
        },
    )
    tools, _warnings = resolve_tools()
    read_tool = next(t for t in tools if t.name == "read")
    assert read_tool.description == "Read text files only. No image support."
    assert read_tool.prompt_guidelines == ("Use read for text files", "Never read images")
    # Untouched tools keep their built-in prose
    bash_tool = next(t for t in tools if t.name == "bash")
    assert bash_tool.description == tools_by_name["bash"].__class__.description


def test_override_empty_values_keep_defaults(monkeypatch):
    reset_config()
    _set_tools_config(
        monkeypatch, overrides={"read": {"description": "", "prompt_guidelines": []}}
    )
    tools, _warnings = resolve_tools()
    read_tool = next(t for t in tools if t.name == "read")
    assert read_tool.description == type(read_tool).description
    assert read_tool.prompt_guidelines == type(read_tool).prompt_guidelines


def test_override_blank_guidelines_are_dropped(monkeypatch):
    reset_config()
    _set_tools_config(
        monkeypatch, overrides={"read": {"prompt_guidelines": ["keep me", "  ", ""]}}
    )
    tools, _warnings = resolve_tools()
    read_tool = next(t for t in tools if t.name == "read")
    assert read_tool.prompt_guidelines == ("keep me",)


def test_apply_tool_overrides_reapplication_does_not_stack(monkeypatch):
    """Re-resolving after a config reload replaces, not stacks, overrides."""
    reset_config()
    _set_tools_config(monkeypatch, overrides={"read": {"description": "first override"}})
    resolve_tools()
    read_tool = tools_by_name["read"]
    assert read_tool.description == "first override"

    _set_tools_config(monkeypatch, overrides={"read": {"description": "second override"}})
    resolve_tools()
    assert read_tool.description == "second override"

    _set_tools_config(monkeypatch, overrides={})
    resolve_tools()
    # Falls back to the class-level built-in after overrides are removed
    assert read_tool.description == type(read_tool).description


def test_reset_tool_overrides_restores_builtins(monkeypatch):
    reset_config()
    _set_tools_config(monkeypatch, overrides={"read": {"description": "custom"}})
    resolve_tools()
    assert tools_by_name["read"].description == "custom"
    reset_tool_overrides()
    assert tools_by_name["read"].description == type(tools_by_name["read"]).description


def test_overridden_guidelines_reach_system_prompt(monkeypatch):
    """[tools.overrides].prompt_guidelines must land in the system prompt."""
    reset_config()
    _set_tools_config(
        monkeypatch, overrides={"read": {"prompt_guidelines": ["NEVER read image files"]}}
    )
    tools, _warnings = resolve_tools()

    from kon.loop import build_system_prompt

    prompt = build_system_prompt("/tmp", context=None, tools=tools)
    assert "NEVER read image files" in prompt
    assert "Use read to view files (NOT cat/head/tail)" not in prompt


# ---------------------------------------------------------------------------
# Disabled tools refuse execution at the turn level
# ---------------------------------------------------------------------------


def test_finalize_tool_call_resolves_from_active_tools():
    """A tool missing from the active list (disabled) must not execute, even
    though it still exists in the global registry."""
    from kon.turn import _finalize_tool_call_data

    active_tools = get_tools([n for n in DEFAULT_TOOLS if n != "bash"])

    tool_data = {
        "id": "call-1",
        "name": "bash",
        "arguments": '{"command": "ls"}',
        "initial_arguments": None,
        "stalled": False,
    }
    pending = _finalize_tool_call_data(tool_data, active_tools)

    assert pending.tool is None
    assert pending.preflight_error is not None
    assert "disabled by config" in pending.preflight_error


def test_finalize_unknown_tool_has_no_disabled_error():
    from kon.turn import _finalize_tool_call_data

    active_tools = get_tools(DEFAULT_TOOLS)

    tool_data = {
        "id": "call-1",
        "name": "not_a_tool_at_all",
        "arguments": "{}",
        "initial_arguments": None,
        "stalled": False,
    }
    pending = _finalize_tool_call_data(tool_data, active_tools)

    assert pending.tool is None
    # Unknown tools keep the plain "Unknown tool" failure, not the disabled message
    assert pending.preflight_error is None


@pytest.mark.asyncio
async def test_run_single_turn_refuses_disabled_tool(monkeypatch):
    """End to end: the model calls a disabled tool and gets an error result,
    never an execution."""
    reset_config()
    from kon.core.types import StopReason, StreamDone, ToolCallDelta, ToolCallStart
    from kon.events import ToolResultEvent
    from kon.llm.providers.mock import MockProvider
    from kon.tools import get_tools
    from kon.turn import run_single_turn

    class _BashCallProvider(MockProvider):
        def _get_iterator(self):
            async def iter_():
                yield ToolCallStart(id="call-1", name="bash", index=0, arguments={})
                yield ToolCallDelta(index=0, arguments_delta='{"command": "ls"}')
                yield StreamDone(stop_reason=StopReason.TOOL_USE)

            return iter_()

    tools = get_tools([n for n in DEFAULT_TOOLS if n != "bash"])
    provider = _BashCallProvider(scenario="default")

    tool_results = []
    async for event in run_single_turn(
        provider=provider, messages=[], tools=tools, system_prompt="sys", turn=1
    ):
        if isinstance(event, ToolResultEvent) and event.result is not None:
            tool_results.append(event.result)

    assert len(tool_results) == 1
    result = tool_results[0]
    assert result.is_error
    assert "disabled by config" in result.content[0].text
