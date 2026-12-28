"""The length-truncation guard: a response cut off by the output-token cap
mid-tool-call must NOT silently end the run.

The failure this pins: a seat's night-72 sleep-cycle curate streamed a
whole-file MEMORY.md write; the response ended at exactly the output cap
(``stop_reason=length``) mid-arguments; the arguments could not parse; the
write was skipped with a generic invalid-JSON error — and because the stop
reason read LENGTH (not TOOL_USE), the agent loop treated the turn as
final and broke. The curation was silently lost; the scheduled compaction
20 minutes later buried the evidence.

Three behaviors under test:

1. a truncated tool call is SKIPPED (never executed with partial args)
   with an instructive reason naming the cap and the recovery;
2. the turn reads TOOL_USE when pending tool calls exist, so the results
   reach the model and the next turn can recover;
3. LENGTH with no pending tool calls still ends the run (nothing to
   react to).
"""

import asyncio
import json
from collections.abc import AsyncIterator

import pytest
from pydantic import BaseModel

from kon.core.types import (
    Message,
    StopReason,
    StreamDone,
    StreamPart,
    TextContent,
    TextPart,
    ToolCallDelta,
    ToolCallStart,
    ToolDefinition,
    ToolResult,
    UserMessage,
)
from kon.events import AgentEndEvent, ToolEndEvent, ToolResultEvent, TurnEndEvent, WarningEvent
from kon.llm.base import BaseProvider, LLMStream, ProviderConfig
from kon.loop import Agent
from kon.session import Session
from kon.tools import BashTool
from kon.tools.base import BaseTool
from kon.turn import run_single_turn


class CurateWriteParams(BaseModel):
    content: str


class CurateWriteTool(BaseTool):
    """A non-mutating stand-in for the write tool (approval-free execution)."""

    name = "write"
    mutating = False
    params = CurateWriteParams
    description = "write stub"

    async def execute(
        self, params: CurateWriteParams, cancel_event: asyncio.Event | None = None
    ) -> ToolResult:
        return ToolResult(success=True, result=f"wrote {len(params.content)} chars")


class LengthTruncatedProvider(BaseProvider):
    """Streams a tool call whose arguments never complete, then ends on LENGTH."""

    name = "length-truncated"

    def __init__(
        self,
        name: str = "write",
        args_prefix: str = '{"content": "curated memory',
        stop_reason: StopReason = StopReason.LENGTH,
    ):
        super().__init__(ProviderConfig(model="length-truncated", max_tokens=16384))
        self._name = name
        self._args_prefix = args_prefix
        self._stop_reason = stop_reason

    async def _stream_impl(
        self,
        messages: list[Message],
        *,
        system_prompt: str | None = None,
        tools: list[ToolDefinition] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMStream:
        async def iterator() -> AsyncIterator[StreamPart]:
            yield TextPart(text="Now the curate:")
            yield ToolCallStart(id="call-1", name=self._name, index=0, arguments={})
            yield ToolCallDelta(index=0, arguments_delta=self._args_prefix)
            yield StreamDone(stop_reason=self._stop_reason)

        stream = LLMStream()
        stream.set_iterator(iterator())
        return stream

    def should_retry_for_error(self, error: Exception) -> bool:
        return False


class RecoveryProvider(BaseProvider):
    """Attempt 1: length-truncated write. Attempt 2: a small valid write.
    Attempt 3: plain text, ending the run."""

    name = "recovery"

    def __init__(self):
        super().__init__(ProviderConfig(model="recovery", max_tokens=16384))
        self.attempts = 0

    async def _stream_impl(
        self,
        messages: list[Message],
        *,
        system_prompt: str | None = None,
        tools: list[ToolDefinition] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMStream:
        self.attempts += 1

        async def iterator() -> AsyncIterator[StreamPart]:
            if self.attempts == 1:
                yield TextPart(text="Now the curate:")
                yield ToolCallStart(id="call-1", name="write", index=0, arguments={})
                yield ToolCallDelta(index=0, arguments_delta='{"content": "whole file')
                yield StreamDone(stop_reason=StopReason.LENGTH)
            elif self.attempts == 2:
                yield ToolCallStart(id="call-2", name="write", index=0, arguments={})
                yield ToolCallDelta(
                    index=0, arguments_delta=json.dumps({"content": "small chunk"})
                )
                yield StreamDone(stop_reason=StopReason.TOOL_USE)
            else:
                yield TextPart(text="Curation landed.")
                yield StreamDone(stop_reason=StopReason.STOP)

        stream = LLMStream()
        stream.set_iterator(iterator())
        return stream

    def should_retry_for_error(self, error: Exception) -> bool:
        return False


@pytest.mark.asyncio
async def test_truncated_tool_call_is_skipped_with_instructive_reason():
    provider = LengthTruncatedProvider()
    events = []
    async for event in run_single_turn(
        provider=provider, messages=[UserMessage(content="curate")], tools=[BashTool()]
    ):
        events.append(event)

    # The truncation warning names the situation up front.
    warnings = [e for e in events if isinstance(e, WarningEvent)]
    assert any("output-token cap" in (w.warning or "") for w in warnings)
    assert any("16384" in (w.warning or "") for w in warnings), "warning should name the cap"

    # The skip reason tells the model what happened and how to recover.
    results = [e for e in events if isinstance(e, ToolResultEvent)]
    assert len(results) == 1
    assert results[0].result is not None
    contents = results[0].result.content
    assert all(isinstance(c, TextContent) for c in contents)
    text = "".join(c.text for c in contents if isinstance(c, TextContent))
    assert results[0].result.is_error is True
    assert "max output-token cap" in text
    assert "16384" in text
    assert "SMALLER" in text
    # The generic invalid-JSON reason must NOT be the one shown — the model
    # did not make a JSON mistake; the cap cut the stream.
    assert "incomplete or invalid JSON" not in text


@pytest.mark.asyncio
async def test_length_truncated_turn_reads_tool_use_so_the_loop_continues():
    provider = LengthTruncatedProvider()
    events = []
    async for event in run_single_turn(
        provider=provider, messages=[UserMessage(content="curate")], tools=[BashTool()]
    ):
        events.append(event)

    turn_end = next(e for e in events if isinstance(e, TurnEndEvent))
    assert turn_end.stop_reason == StopReason.TOOL_USE


@pytest.mark.asyncio
async def test_length_without_pending_tools_still_ends_the_run():
    # Text-only response cut off by the cap: no pending tool calls, so the
    # run ends on LENGTH — nothing can react to it.
    provider_no_tools = LengthTruncatedProviderNoTools()
    events = []
    async for event in run_single_turn(
        provider=provider_no_tools,
        messages=[UserMessage(content="write prose")],
        tools=[BashTool()],
    ):
        events.append(event)

    turn_end = next(e for e in events if isinstance(e, TurnEndEvent))
    assert turn_end.stop_reason == StopReason.LENGTH


class LengthTruncatedProviderNoTools(LengthTruncatedProvider):
    """Text-only response cut off by the cap — nothing pending."""

    async def _stream_impl(
        self,
        messages: list[Message],
        *,
        system_prompt: str | None = None,
        tools: list[ToolDefinition] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMStream:
        async def iterator() -> AsyncIterator[StreamPart]:
            yield TextPart(text="Partial prose cut off by the cap")
            yield StreamDone(stop_reason=StopReason.LENGTH)

        stream = LLMStream()
        stream.set_iterator(iterator())
        return stream


@pytest.mark.asyncio
async def test_valid_tool_call_under_length_still_executes():
    # A complete tool call that merely ended on LENGTH (cap hit during
    # trailing text) must still run — the arguments parse fine. `pwd` is a
    # SAFE_COMMANDS entry, so no approval prompt blocks the run.
    provider = LengthTruncatedProvider(
        name="bash", args_prefix='{"command": "pwd"}', stop_reason=StopReason.LENGTH
    )
    events = []
    async for event in run_single_turn(
        provider=provider, messages=[UserMessage(content="run")], tools=[BashTool()]
    ):
        events.append(event)

    results = [e for e in events if isinstance(e, ToolResultEvent)]
    assert len(results) == 1
    assert results[0].result is not None
    assert results[0].result.is_error is False
    turn_end = next(e for e in events if isinstance(e, TurnEndEvent))
    assert turn_end.stop_reason == StopReason.TOOL_USE


@pytest.mark.asyncio
async def test_agent_recovers_by_reissuing_smaller_call():
    # The end-to-end contract: attempt 1 truncates (skip + TOOL_USE), the
    # model sees the instructive result, re-issues smaller (attempt 2),
    # finishes in prose (attempt 3) — the run completes instead of dying
    # at the cap with the curation lost.
    provider = RecoveryProvider()
    session = Session.in_memory()
    # The stub write tool is non-mutating, so the recovery call executes
    # without an approval prompt; a real run rides the user's approval flow.
    agent = Agent(provider, [CurateWriteTool()], session)
    events = []
    async for event in agent.run("curate"):
        events.append(event)

    end = next(e for e in events if isinstance(e, AgentEndEvent))
    assert end.stop_reason == StopReason.STOP
    assert provider.attempts == 3
    ends = [e for e in events if isinstance(e, ToolEndEvent)]
    assert len(ends) == 2
    # The truncated call skipped; the smaller call executed for real.
    results = [e for e in events if isinstance(e, ToolResultEvent)]
    assert len(results) == 2
    assert results[0].result is not None
    assert results[-1].result is not None
    assert results[0].result.is_error is True
    assert results[-1].result.is_error is False
    # No loop detection fired — the re-issue had different arguments.
    from kon.events import LoopDetectedEvent

    assert not [e for e in events if isinstance(e, LoopDetectedEvent)]
