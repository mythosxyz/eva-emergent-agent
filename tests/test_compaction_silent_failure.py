"""Tests for the silent-failure fix in generate_summary.

Previously, if the LLM stream errored (e.g. DeepInfra 400) or produced no
text, generate_summary returned an empty string. The caller treated that as
a valid summary and stored it — compaction "succeeded" but the session lost
all real context. These tests verify the failure now propagates loudly.
"""

from __future__ import annotations

from typing import Any

import pytest

from kon.core.compaction import generate_summary
from kon.core.types import StreamError, TextPart, UserMessage
from kon.llm.base import BaseProvider, LLMStream, ProviderConfig


class _ScriptedStream(LLMStream):
    def __init__(self, parts: list[Any]):
        super().__init__()
        self._parts = parts
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._parts:
            raise StopAsyncIteration
        return self._parts.pop(0)

    async def aclose(self):
        self.closed = True


class _ScriptedProvider(BaseProvider):
    name = "test"

    def __init__(self, parts: list[Any]):
        super().__init__(ProviderConfig(model="test"))
        self._parts = parts
        self.stream_calls: list[dict[str, Any]] = []

    async def _stream_impl(
        self, messages, *, system_prompt=None, tools=None, temperature=None, max_tokens=None
    ):
        self.stream_calls.append(
            {"messages": list(messages), "system_prompt": system_prompt, "tools": tools}
        )
        return _ScriptedStream(list(self._parts))

    def should_retry_for_error(self, error: Exception) -> bool:
        return False


@pytest.mark.asyncio
async def test_generate_summary_returns_text_on_success():
    provider = _ScriptedProvider([TextPart(text="hello "), TextPart(text="world")])
    summary = await generate_summary([UserMessage(content="hi")], provider)
    assert summary == "hello world"


@pytest.mark.asyncio
async def test_generate_summary_raises_on_stream_error():
    """A StreamError during streaming must raise, not silently return empty."""
    provider = _ScriptedProvider([StreamError(error="HTTP 400: invalid model")])
    with pytest.raises(RuntimeError, match="Summarisation stream failed"):
        await generate_summary([UserMessage(content="hi")], provider)


@pytest.mark.asyncio
async def test_generate_summary_raises_on_no_text():
    """Stream completing with no TextParts must raise."""
    provider = _ScriptedProvider([])  # no parts at all
    with pytest.raises(RuntimeError, match="produced no text"):
        await generate_summary([UserMessage(content="hi")], provider)


@pytest.mark.asyncio
async def test_generate_summary_raises_on_only_whitespace():
    """Stream of all-whitespace text is also treated as empty."""
    provider = _ScriptedProvider([TextPart(text="   \n\n\t  ")])
    with pytest.raises(RuntimeError, match="produced no text"):
        await generate_summary([UserMessage(content="hi")], provider)


# -----------------------------------------------------------------------
# Tool machinery stripping
# -----------------------------------------------------------------------


def test_strip_tool_machinery_removes_tool_calls_from_assistant():
    """Assistant messages with tool_calls get them stripped, text preserved."""
    from kon.core.compaction import _strip_tool_machinery
    from kon.core.types import AssistantMessage, StopReason, TextContent, ToolCall

    msg = AssistantMessage(
        content=[
            TextContent(text="Let me check"),
            ToolCall(id="t1", name="bash", arguments={"cmd": "ls"}),
        ],
        stop_reason=StopReason.TOOL_USE,
    )
    result = _strip_tool_machinery([msg])
    assert len(result) == 1
    assert isinstance(result[0], AssistantMessage)
    assert len(result[0].content) == 1
    assert isinstance(result[0].content[0], TextContent)
    assert result[0].content[0].text == "Let me check"


def test_strip_tool_machinery_replaces_tool_only_assistant_with_stub():
    """Assistant messages that contained only tool_calls get a stub."""
    from kon.core.compaction import _strip_tool_machinery
    from kon.core.types import AssistantMessage, StopReason, TextContent, ToolCall

    msg = AssistantMessage(
        content=[ToolCall(id="t1", name="bash", arguments={"cmd": "ls"})],
        stop_reason=StopReason.TOOL_USE,
    )
    result = _strip_tool_machinery([msg])
    assert len(result) == 1
    assert isinstance(result[0], AssistantMessage)
    stub_text = result[0].content[0]
    assert isinstance(stub_text, TextContent)
    assert "bash" in stub_text.text


def test_strip_tool_machinery_converts_tool_result_to_user_message():
    """ToolResultMessage becomes a UserMessage so summarisation models that
    reject the `tool` role can still see the tool's output."""
    from kon.core.compaction import _strip_tool_machinery
    from kon.core.types import TextContent, ToolResultMessage

    msg = ToolResultMessage(
        tool_call_id="t1", tool_name="bash", content=[TextContent(text="file1\nfile2")]
    )
    result = _strip_tool_machinery([msg])
    assert len(result) == 1
    assert isinstance(result[0], UserMessage)
    assert "file1" in str(result[0].content)
    assert "Tool result" in str(result[0].content)


def test_strip_tool_machinery_passes_through_plain_user_messages():
    from kon.core.compaction import _strip_tool_machinery

    msg = UserMessage(content="hello")
    result = _strip_tool_machinery([msg])
    assert len(result) == 1
    assert result[0] is msg


def test_strip_tool_machinery_does_not_mutate_input():
    """The input list must not be modified."""
    from kon.core.compaction import _strip_tool_machinery
    from kon.core.types import AssistantMessage, StopReason, TextContent, ToolCall

    original_call = ToolCall(id="t1", name="bash", arguments={"cmd": "ls"})
    msg = AssistantMessage(
        content=[TextContent(text="hello"), original_call], stop_reason=StopReason.TOOL_USE
    )
    original_messages = [msg]
    _strip_tool_machinery(original_messages)

    # Original message still has the ToolCall
    assert original_call in original_messages[0].content


@pytest.mark.asyncio
async def test_generate_summary_strips_tool_machinery_before_sending():
    """End-to-end: when input has ToolResultMessage, the provider receives
    a UserMessage instead."""
    from kon.core.types import TextContent, ToolResultMessage

    provider = _ScriptedProvider([TextPart(text="summary text")])
    tool_msg = ToolResultMessage(
        tool_call_id="t1", tool_name="bash", content=[TextContent(text="output")]
    )

    await generate_summary([tool_msg], provider)

    assert len(provider.stream_calls) == 1
    sent_messages = provider.stream_calls[0]["messages"]
    # No ToolResultMessage in what was actually sent
    assert not any(isinstance(m, ToolResultMessage) for m in sent_messages)
    # The converted UserMessage IS there
    assert any(isinstance(m, UserMessage) and "output" in str(m.content) for m in sent_messages)
