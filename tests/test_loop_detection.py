"""Loop detection — stopping agents that are genuinely stuck.

Covers the LoopDetector unit behaviour (streaks, nudges, stops, resets) and
its integration into Agent.run(): a synthetic provider that repeats the same
tool call every turn must be nudged once and then stopped with
StopReason.LOOP well before max_turns, while varied calls run to
max_turns/LENGTH as before.
"""

import asyncio
from collections.abc import AsyncIterator

import pytest
from pydantic import BaseModel

from kon import Config, reset_config, set_config
from kon.core.types import (
    Message,
    StopReason,
    StreamDone,
    StreamPart,
    ToolCall,
    ToolCallDelta,
    ToolCallStart,
    ToolDefinition,
    ToolResult,
    UserMessage,
)
from kon.events import AgentEndEvent, Event, LoopDetectedEvent
from kon.llm.base import BaseProvider, LLMStream, ProviderConfig
from kon.loop import Agent
from kon.loop_detection import (
    DEFAULT_LOOP_NUDGE_PROMPT,
    LoopAction,
    LoopDetector,
    fingerprint_tool_call,
)
from kon.session import Session
from kon.tools.base import BaseTool


class EchoParams(BaseModel):
    value: str = ""


class EchoTool(BaseTool):
    name = "echo"
    params = EchoParams
    description = "Echo the value back."
    mutating = False

    async def execute(
        self, params: EchoParams, cancel_event: asyncio.Event | None = None
    ) -> ToolResult:
        return ToolResult(success=True, result=f"echo: {params.value}")


class ScriptedProvider(BaseProvider):
    """Replays one list of (tool_name, args_json) per turn, forever."""

    name = "scripted"

    def __init__(self, turn_specs: list[list[tuple[str, str]]]):
        super().__init__(ProviderConfig(model="scripted"))
        self._turn_specs = turn_specs
        self.turns_served = 0

    async def _stream_impl(
        self,
        messages: list[Message],
        *,
        system_prompt: str | None = None,
        tools: list[ToolDefinition] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMStream:
        spec = self._turn_specs[min(self.turns_served, len(self._turn_specs) - 1)]
        self.turns_served += 1
        turn_no = self.turns_served

        async def iterator() -> AsyncIterator[StreamPart]:
            for i, (tool_name, args_json) in enumerate(spec):
                yield ToolCallStart(
                    id=f"call-{turn_no}-{i}", name=tool_name, index=i, arguments={}
                )
                yield ToolCallDelta(index=i, arguments_delta=args_json)
            yield StreamDone(stop_reason=StopReason.TOOL_USE if spec else StopReason.STOP)

        stream = LLMStream()
        stream.set_iterator(iterator())
        return stream

    def should_retry_for_error(self, error: Exception) -> bool:
        return False


@pytest.fixture
def echo_tool():
    return EchoTool()


def agent_config(**overrides) -> dict:
    agent_section = {
        "max_turns": 50,
        "loop_nudge_repetitions": 3,
        "loop_stop_repetitions": 6,
        **overrides,
    }
    return {"agent": agent_section}


@pytest.fixture
def default_detection():
    set_config(Config(agent_config()))
    try:
        yield
    finally:
        reset_config()


async def collect_events(agent: Agent, prompt: str = "go") -> list[Event]:
    events = []
    async for event in agent.run(prompt):
        events.append(event)
    return events


def loop_events(events: list[Event]) -> list[LoopDetectedEvent]:
    return [e for e in events if isinstance(e, LoopDetectedEvent)]


# ============================================================================
# LoopDetector unit behaviour
# ============================================================================


def call(value: str, name: str = "echo") -> ToolCall:
    return ToolCall(id="c", name=name, arguments={"value": value})


def test_streak_counts_and_resets():
    detector = LoopDetector(nudge_repetitions=3, stop_repetitions=5)
    assert detector.observe([]).action is LoopAction.NONE

    assert detector.observe([call("a")]).action is LoopAction.NONE
    assert detector.observe([call("a")]).action is LoopAction.NONE
    decision = detector.observe([call("a")])
    assert decision.action is LoopAction.NUDGE
    assert decision.tool_name == "echo"
    assert decision.repetitions == 3

    # Nudge fires only once per streak
    assert detector.observe([call("a")]).action is LoopAction.NONE

    # A different call resets the streak (and re-arms the nudge)
    assert detector.observe([call("b")]).action is LoopAction.NONE
    assert detector.observe([call("b")]).action is LoopAction.NONE
    assert detector.observe([call("b")]).action is LoopAction.NUDGE

    decision = detector.observe([call("b"), call("b")])
    assert decision.action is LoopAction.STOP
    assert decision.repetitions == 5


def test_identical_calls_within_one_turn_count():
    detector = LoopDetector(nudge_repetitions=2, stop_repetitions=3)
    decision = detector.observe([call("a"), call("a"), call("a")])
    assert decision.action is LoopAction.STOP
    assert decision.repetitions == 3


def test_stop_wins_when_nudge_threshold_equal_or_higher():
    detector = LoopDetector(nudge_repetitions=5, stop_repetitions=3)
    decision = detector.observe([call("a"), call("a"), call("a")])
    assert decision.action is LoopAction.STOP


def test_zero_disables_stages():
    detector = LoopDetector(nudge_repetitions=0, stop_repetitions=0)
    for _ in range(10):
        assert detector.observe([call("a")]).action is LoopAction.NONE

    nudge_only = LoopDetector(nudge_repetitions=2, stop_repetitions=0)
    assert nudge_only.observe([call("a"), call("a")]).action is LoopAction.NUDGE
    assert nudge_only.observe([call("a")]).action is LoopAction.NONE


def test_fingerprint_ignores_key_order():
    left = ToolCall(id="1", name="bash", arguments={"command": "ls", "timeout": 5})
    right = ToolCall(id="2", name="bash", arguments={"timeout": 5, "command": "ls"})
    assert fingerprint_tool_call(left) == fingerprint_tool_call(right)

    other = ToolCall(id="3", name="bash", arguments={"command": "ls -la"})
    assert fingerprint_tool_call(left) != fingerprint_tool_call(other)


def test_reset_forgets_the_streak():
    detector = LoopDetector(nudge_repetitions=2, stop_repetitions=3)
    detector.observe([call("a"), call("a")])
    detector.reset()
    assert detector.current_repetitions == 0
    assert detector.observe([call("a")]).action is LoopAction.NONE


# ============================================================================
# Agent.run() integration
# ============================================================================


@pytest.mark.asyncio
async def test_stuck_agent_is_nudged_then_stopped(echo_tool, default_detection):
    provider = ScriptedProvider([[("echo", '{"value": "same"}')]])  # every turn: same call
    session = Session.in_memory()
    agent = Agent(provider, [echo_tool], session)

    events = await collect_events(agent)

    agent_end = events[-1]
    assert isinstance(agent_end, AgentEndEvent)
    assert agent_end.stop_reason is StopReason.LOOP
    assert agent_end.total_turns == 6  # stopped at the stop threshold, not max_turns=50

    nudges = [e for e in loop_events(events) if not e.stopped]
    stops = [e for e in loop_events(events) if e.stopped]
    assert len(nudges) == 1
    assert len(stops) == 1
    assert nudges[0].tool_name == "echo"
    assert nudges[0].repetitions == 3
    assert stops[0].repetitions == 6

    # The nudge was injected into the context as a synthetic user message
    nudges_in_session = [
        m.content
        for m in session.messages
        if isinstance(m, UserMessage)
        and isinstance(m.content, str)
        and "appear to be stuck in a loop" in m.content
    ]
    assert len(nudges_in_session) == 1
    assert "echo" in nudges_in_session[0]
    assert "3 times" in nudges_in_session[0]


@pytest.mark.asyncio
async def test_recovery_after_nudge_runs_to_completion(echo_tool, default_detection):
    # Stuck twice, then the nudge lands and the agent changes approach and
    # finishes with text only.
    provider = ScriptedProvider(
        [
            [("echo", '{"value": "x"}')],
            [("echo", '{"value": "x"}')],
            [("echo", '{"value": "x"}')],
            [("echo", '{"value": "y"}')],
            [],
        ]
    )
    session = Session.in_memory()
    agent = Agent(provider, [echo_tool], session)

    events = await collect_events(agent)

    agent_end = events[-1]
    assert isinstance(agent_end, AgentEndEvent)
    assert agent_end.stop_reason is StopReason.STOP
    assert not any(e.stopped for e in loop_events(events))
    assert len([e for e in loop_events(events) if not e.stopped]) == 1


@pytest.mark.asyncio
async def test_varied_calls_never_trigger(echo_tool, default_detection):
    provider = ScriptedProvider([[("echo", '{"value": "a"}'), ("echo", '{"value": "b"}')]])
    session = Session.in_memory()
    agent = Agent(provider, [echo_tool], session)

    events = await collect_events(agent)

    agent_end = events[-1]
    assert isinstance(agent_end, AgentEndEvent)
    assert agent_end.stop_reason is StopReason.LENGTH
    assert agent_end.total_turns == 50
    assert loop_events(events) == []


@pytest.mark.asyncio
async def test_detection_disabled_runs_to_max_turns(echo_tool):
    set_config(Config(agent_config(loop_nudge_repetitions=0, loop_stop_repetitions=0)))
    try:
        provider = ScriptedProvider([[("echo", '{"value": "same"}')]])
        agent = Agent(provider, [echo_tool], Session.in_memory())

        events = await collect_events(agent)

        agent_end = events[-1]
        assert isinstance(agent_end, AgentEndEvent)
        assert agent_end.stop_reason is StopReason.LENGTH
        assert loop_events(events) == []
    finally:
        reset_config()


@pytest.mark.asyncio
async def test_custom_nudge_prompt_used(echo_tool, default_detection):
    set_config(
        Config(
            agent_config(
                loop_nudge_prompt="HALT {tool} after {count} repeats; try something else."
            )
        )
    )
    try:
        provider = ScriptedProvider([[("echo", '{"value": "same"}')]])
        session = Session.in_memory()
        agent = Agent(provider, [echo_tool], session)

        await collect_events(agent)

        nudges = [
            m.content
            for m in session.messages
            if isinstance(m, UserMessage) and isinstance(m.content, str) and "HALT" in m.content
        ]
        assert nudges == ["HALT echo after 3 repeats; try something else."]
    finally:
        reset_config()


@pytest.mark.asyncio
async def test_burst_of_identical_calls_in_one_turn_stops_immediately(
    echo_tool, default_detection
):
    # Six identical calls emitted in a single assistant turn: the streak
    # crosses the stop threshold at that turn's end.
    provider = ScriptedProvider([[("echo", '{"value": "z"}')] * 6])
    agent = Agent(provider, [echo_tool], Session.in_memory())

    events = await collect_events(agent)

    agent_end = events[-1]
    assert isinstance(agent_end, AgentEndEvent)
    assert agent_end.stop_reason is StopReason.LOOP
    assert agent_end.total_turns == 1
    stops = [e for e in loop_events(events) if e.stopped]
    assert len(stops) == 1
    assert stops[0].repetitions == 6


def test_config_defaults():
    cfg = Config({})
    assert cfg.agent.loop_nudge_repetitions == 3
    assert cfg.agent.loop_stop_repetitions == 6
    assert cfg.agent.loop_nudge_prompt == ""


def test_default_nudge_prompt_placeholders():
    rendered = DEFAULT_LOOP_NUDGE_PROMPT.format(tool="bash", count=4)
    assert "bash" in rendered
    assert "4 times" in rendered
