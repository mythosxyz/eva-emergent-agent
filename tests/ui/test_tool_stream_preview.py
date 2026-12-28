import os
from unittest.mock import Mock, call

import pytest
from rich.text import Text
from textual.app import App, ComposeResult
from textual.widgets import Label

from kon import Config, set_config
from kon.events import ToolArgsDeltaEvent, ToolEndEvent, ToolStartEvent
from kon.ui.agent_runner import AgentRunnerMixin, _preview_from_partial_args
from kon.ui.chat import ChatLog
from kon.ui.styles import get_styles

HOME = os.path.expanduser("~")


class _PreviewApp(App):
    CSS = get_styles()

    def compose(self) -> ComposeResult:
        yield ChatLog(id="chat-log")


class _RunnerHarness(AgentRunnerMixin):
    def __init__(self) -> None:
        self._stream_started = False
        self._current_block_type = None
        self._hide_thinking = False
        self._tool_args_buffers = {}
        self._tool_args_preview_counts = {}
        self._tool_args_previews = {}


async def _feed(runner, chat, events):
    for event in events:
        await runner._render_agent_event(event, chat, Mock(), Mock())


# -- _preview_from_partial_args -------------------------------------------------


def test_preview_none_before_first_value_completes():
    assert _preview_from_partial_args('{"path": "/home/u/docs/prd') is None
    assert _preview_from_partial_args('{"con') is None


def test_preview_prefers_identity_key_over_first_value():
    args = '{"content": "# PRD\\nIntro text\\nMore", "path": "' + HOME + '/docs/prd.md"}'
    assert _preview_from_partial_args(args) == "~/docs/prd.md · 2 lines"


def test_preview_falls_back_to_first_value_without_identity_key():
    args = '{"snippet": "await mcp.call(\\n  \\"srv.tool\\"\\n)"}'
    preview = _preview_from_partial_args(args)
    assert preview is not None
    assert preview.startswith("await mcp.call(")


def test_preview_decodes_escaped_quotes():
    args = '{"command": "echo \\"hi\\" there"}'
    assert _preview_from_partial_args(args) == 'echo "hi" there'


def test_preview_multiline_value_uses_first_nonempty_line():
    args = '{"command": "\\n\\ngit status --short"}'
    assert _preview_from_partial_args(args) == "git status --short · 2 lines"


def test_preview_truncates_long_values():
    args = '{"command": "' + "x" * 200 + '"}'
    preview = _preview_from_partial_args(args)
    assert preview is not None
    assert len(preview) == 64
    assert preview.endswith("…")


def test_preview_counts_lines_from_streamed_content():
    args = '{"path": "/x.md", "content": "# Title\\n\\nBody line\\nlast"}'
    assert _preview_from_partial_args(args) == "/x.md · 3 lines"


def test_preview_empty_value_yields_none():
    assert _preview_from_partial_args('{"path": ""}') is None


# -- AgentRunnerMixin wiring ----------------------------------------------------


# -- ToolBlock rendering --------------------------------------------------------


@pytest.mark.asyncio
async def test_block_header_shows_preview_then_final_call():
    set_config(Config({"ui": {"theme": "gruvbox-dark"}}))
    async with _PreviewApp().run_test() as pilot:
        chat = pilot.app.query_one("#chat-log", ChatLog)
        chat.start_tool("write", "call-1")
        await pilot.pause()
        block = chat._tool_blocks["call-1"]
        header = block.query_one("#tool-header", Label)

        rendered = header.content
        assert isinstance(rendered, Text)
        assert rendered.plain.endswith("...")

        block.update_stream_preview("~/docs/prd.md · 42 lines")
        await pilot.pause()
        rendered = header.content
        assert isinstance(rendered, Text)
        assert rendered.plain.endswith("~/docs/prd.md · 42 lines")
        # preview renders dim, unlike the running-colored tool name
        assert rendered.spans[-1].style != rendered.spans[0].style

        chat.update_tool_call_msg("call-1", "~/docs/prd.md")
        await pilot.pause()
        rendered = header.content
        assert isinstance(rendered, Text)
        assert "· 42 lines" not in rendered.plain
        assert rendered.plain.strip().endswith("~/docs/prd.md")


@pytest.mark.asyncio
async def test_stream_deltas_render_live_preview():
    runner = _RunnerHarness()
    chat = Mock()

    await _feed(
        runner,
        chat,
        [
            ToolStartEvent(tool_call_id="call-1", tool_name="write"),
            ToolArgsDeltaEvent(tool_call_id="call-1", delta='{"path": "/x/prd.md", '),
            ToolArgsDeltaEvent(tool_call_id="call-1", delta='"content": "# PRD\\n\\nIntro'),
        ],
    )

    chat.update_tool_stream_preview.assert_called_once_with("call-1", "/x/prd.md")


@pytest.mark.asyncio
async def test_preview_refresh_throttles_after_first_hit():
    runner = _RunnerHarness()
    chat = Mock()

    await _feed(
        runner,
        chat,
        [
            ToolStartEvent(tool_call_id="call-1", tool_name="write"),
            ToolArgsDeltaEvent(tool_call_id="call-1", delta='{"path": "/x/prd.md", "content": "'),
            ToolArgsDeltaEvent(tool_call_id="call-1", delta="alpha"),
            ToolArgsDeltaEvent(tool_call_id="call-1", delta="beta"),
        ],
    )
    assert chat.update_tool_stream_preview.call_count == 1

    # 4th delta crosses the refresh cadence; the line count grows
    await _feed(runner, chat, [ToolArgsDeltaEvent(tool_call_id="call-1", delta="gam\\nma\\nho")])
    assert chat.update_tool_stream_preview.call_count == 2
    chat.update_tool_stream_preview.assert_called_with("call-1", "/x/prd.md · 2 lines")


@pytest.mark.asyncio
async def test_tool_end_clears_stream_preview_state():
    runner = _RunnerHarness()
    chat = Mock()

    await _feed(
        runner,
        chat,
        [
            ToolStartEvent(tool_call_id="call-1", tool_name="write"),
            ToolArgsDeltaEvent(tool_call_id="call-1", delta='{"path": "/x/prd.md"}'),
            ToolEndEvent(tool_call_id="call-1", tool_name="write", display="/x/prd.md"),
        ],
    )

    assert runner._tool_args_buffers == {}
    assert runner._tool_args_preview_counts == {}
    assert runner._tool_args_previews == {}
    chat.update_tool_call_msg.assert_called_once_with("call-1", "/x/prd.md")


@pytest.mark.asyncio
async def test_delta_after_tool_end_reaccumulates_from_scratch():
    runner = _RunnerHarness()
    chat = Mock()

    await _feed(
        runner,
        chat,
        [
            ToolStartEvent(tool_call_id="call-1", tool_name="bash"),
            ToolArgsDeltaEvent(tool_call_id="call-1", delta='{"command": "git status"}'),
            ToolEndEvent(tool_call_id="call-1", tool_name="bash", display="git status"),
            ToolStartEvent(tool_call_id="call-2", tool_name="bash"),
            ToolArgsDeltaEvent(tool_call_id="call-2", delta='{"command": "ls -la"}'),
        ],
    )

    assert chat.update_tool_stream_preview.call_args_list == [
        call("call-1", "git status"),
        call("call-2", "ls -la"),
    ]
