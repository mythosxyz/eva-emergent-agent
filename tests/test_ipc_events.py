"""Tests for agent-event serialisation onto the IPC event stream (PRD-001)."""

from __future__ import annotations

import json

import kon.events as ev
from kon.core.types import (
    AssistantMessage,
    FileChanges,
    StopReason,
    TextContent,
    ToolResultMessage,
    Usage,
)
from kon.ipc.events import (
    AGENT_EVENT_NAMES,
    ALL_EVENT_NAMES,
    SERVER_EVENT_NAMES,
    serialise_agent_event,
)


def _roundtrip(event: object) -> dict:
    serialised = serialise_agent_event(event)
    assert serialised is not None, f"event {event!r} should be serialisable"
    name, payload = serialised
    json.dumps(payload)  # must be JSON-serialisable
    return {"event": name, **payload}


def test_agent_end_event():
    payload = _roundtrip(
        ev.AgentEndEvent(
            stop_reason=StopReason.STOP,
            total_turns=3,
            total_usage=Usage(input_tokens=100, output_tokens=50),
        )
    )
    assert payload["event"] == "agent_end"
    assert payload["stop_reason"] == "stop"
    assert payload["total_turns"] == 3
    assert payload["usage"]["input_tokens"] == 100
    assert payload["usage"]["output_tokens"] == 50


def test_turn_end_event_includes_text_and_usage():
    message = AssistantMessage(
        content=[TextContent(text="hello world")], usage=Usage(input_tokens=10, output_tokens=5)
    )
    payload = _roundtrip(ev.TurnEndEvent(turn=2, assistant_message=message, tool_call_count=1))
    assert payload["event"] == "turn_end"
    assert payload["turn"] == 2
    assert payload["text"] == "hello world"
    assert payload["usage"]["input_tokens"] == 10


def test_turn_end_event_without_message():
    payload = _roundtrip(ev.TurnEndEvent(turn=1))
    assert payload["text"] == ""
    assert payload["usage"] is None


def test_tool_lifecycle_events():
    start = _roundtrip(ev.ToolStartEvent(tool_call_id="t1", tool_name="bash"))
    assert start == {"event": "tool_start", "tool_call_id": "t1", "tool_name": "bash"}

    end = _roundtrip(ev.ToolEndEvent(tool_call_id="t1", tool_name="bash", display="$ ls"))
    assert end["display"] == "$ ls"

    result_msg = ToolResultMessage(
        tool_call_id="t1", tool_name="bash", content=[], ui_summary="3 files", is_error=False
    )
    result = _roundtrip(
        ev.ToolResultEvent(
            tool_call_id="t1",
            tool_name="bash",
            result=result_msg,
            file_changes=FileChanges(path="src/x.py", added=2, removed=1),
        )
    )
    assert result["ui_summary"] == "3 files"
    assert result["is_error"] is False
    assert result["file_changes"] == {"path": "src/x.py", "added": 2, "removed": 1}


def test_streaming_delta_events():
    assert _roundtrip(ev.TextDeltaEvent(delta="he")) == {"event": "text_delta", "delta": "he"}
    assert _roundtrip(ev.ThinkingDeltaEvent(delta="hm")) == {
        "event": "thinking_delta",
        "delta": "hm",
    }
    assert _roundtrip(ev.TextStartEvent())["event"] == "text_start"


def test_compaction_events():
    warning = _roundtrip(ev.CompactionWarningEvent(usage_percent=85.5))
    assert warning == {"event": "compaction_warning", "usage_percent": 85.5}

    complete = _roundtrip(ev.CompactionEndEvent(tokens_before=10_000, aborted=True, reason="boom"))
    assert complete["event"] == "compaction_complete"
    assert complete["aborted"] is True
    assert complete["reason"] == "boom"
    assert complete["tokens_before"] == 10_000


def test_tool_approval_excludes_future():
    import asyncio

    loop = asyncio.new_event_loop()
    try:
        future = loop.create_future()
    finally:
        loop.close()

    payload = _roundtrip(
        ev.ToolApprovalEvent(
            tool_call_id="t9", tool_name="write", display="write file", future=future
        )
    )
    assert payload == {
        "event": "tool_approval",
        "tool_call_id": "t9",
        "tool_name": "write",
        "display": "write file",
    }
    assert "future" not in payload


def test_unknown_event_returns_none():
    class MysteryEvent:
        pass

    assert serialise_agent_event(MysteryEvent()) is None


def test_loop_detected_event_serialises():
    payload = _roundtrip(ev.LoopDetectedEvent(tool_name="bash", repetitions=6, stopped=True))
    assert payload == {
        "event": "loop_detected",
        "tool_name": "bash",
        "repetitions": 6,
        "stopped": True,
    }

    payload = _roundtrip(ev.LoopDetectedEvent(tool_name="read", repetitions=3, stopped=False))
    assert payload == {
        "event": "loop_detected",
        "tool_name": "read",
        "repetitions": 3,
        "stopped": False,
    }


def test_event_name_catalogues_are_consistent():
    # Every agent event dataclass in kon.events must have a serialiser entry.
    serialisable_names = set(AGENT_EVENT_NAMES)
    for name in (
        "agent_start",
        "agent_end",
        "turn_start",
        "turn_end",
        "thinking_start",
        "thinking_delta",
        "thinking_end",
        "text_start",
        "text_delta",
        "text_end",
        "tool_start",
        "tool_args_token_update",
        "tool_end",
        "tool_result",
        "tool_approval",
        "compaction_start",
        "compaction_warning",
        "compaction_complete",
        "retry",
        "error",
        "warning",
        "interrupted",
        "loop_detected",
    ):
        assert name in serialisable_names

    assert {"agent_busy", "agent_idle", "ipc_message", "ipc_interrupt"} == SERVER_EVENT_NAMES
    assert ALL_EVENT_NAMES == AGENT_EVENT_NAMES | SERVER_EVENT_NAMES
