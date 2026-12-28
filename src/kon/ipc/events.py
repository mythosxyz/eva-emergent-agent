"""Serialise agent lifecycle events into IPC wire payloads.

Subscribers (see the ``subscribe`` message type) receive every event the agent
loop yields, translated to flat JSON-serialisable dicts. High-volume streaming
deltas (``text_delta``, ``thinking_delta``) are included so a WebUI can render
live output; subscribers that don't want them can filter with ``events``.

Events that carry non-serialisable payloads (futures, full tool results) are
reduced to their identifying fields — the wire stream is observational, never
a control channel.
"""

from __future__ import annotations

from typing import Any

from ..core.types import AssistantMessage, TextContent, Usage
from ..events import (
    AgentEndEvent,
    AgentStartEvent,
    CompactionEndEvent,
    CompactionStartEvent,
    CompactionWarningEvent,
    ErrorEvent,
    InterruptedEvent,
    LoopDetectedEvent,
    RetryEvent,
    TextDeltaEvent,
    TextEndEvent,
    TextStartEvent,
    ThinkingDeltaEvent,
    ThinkingEndEvent,
    ThinkingStartEvent,
    ToolApprovalEvent,
    ToolArgsTokenUpdateEvent,
    ToolCompactedEvent,
    ToolEndEvent,
    ToolResultEvent,
    ToolStartEvent,
    TurnEndEvent,
    TurnStartEvent,
    VisionCompactedEvent,
    WarningEvent,
)


def _usage_payload(usage: Usage | None) -> dict[str, int] | None:
    if usage is None:
        return None
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cache_read_tokens": usage.cache_read_tokens,
        "cache_write_tokens": usage.cache_write_tokens,
    }


def _message_text(message: AssistantMessage | None) -> str:
    if message is None:
        return ""
    return "\n".join(part.text for part in message.content if isinstance(part, TextContent))


def serialise_agent_event(event: object) -> tuple[str, dict[str, Any]] | None:
    """Return ``(event_name, payload)`` for a wire-publishable event, else None."""
    if isinstance(event, AgentStartEvent):
        return "agent_start", {}

    if isinstance(event, AgentEndEvent):
        return (
            "agent_end",
            {
                "stop_reason": str(event.stop_reason),
                "total_turns": event.total_turns,
                "usage": _usage_payload(event.total_usage),
            },
        )

    if isinstance(event, TurnStartEvent):
        return "turn_start", {"turn": event.turn}

    if isinstance(event, TurnEndEvent):
        assistant = event.assistant_message
        return (
            "turn_end",
            {
                "turn": event.turn,
                "text": _message_text(assistant),
                "stop_reason": str(event.stop_reason),
                "tool_call_count": event.tool_call_count,
                "usage": _usage_payload(assistant.usage if assistant else None),
            },
        )

    if isinstance(event, ThinkingStartEvent):
        return "thinking_start", {}

    if isinstance(event, ThinkingDeltaEvent):
        return "thinking_delta", {"delta": event.delta}

    if isinstance(event, ThinkingEndEvent):
        return "thinking_end", {}

    if isinstance(event, TextStartEvent):
        return "text_start", {}

    if isinstance(event, TextDeltaEvent):
        return "text_delta", {"delta": event.delta}

    if isinstance(event, TextEndEvent):
        return "text_end", {}

    if isinstance(event, ToolStartEvent):
        return "tool_start", {"tool_call_id": event.tool_call_id, "tool_name": event.tool_name}

    if isinstance(event, ToolArgsTokenUpdateEvent):
        return "tool_args_token_update", {
            "tool_call_id": event.tool_call_id,
            "token_count": event.token_count,
        }

    if isinstance(event, ToolEndEvent):
        return "tool_end", {
            "tool_call_id": event.tool_call_id,
            "tool_name": event.tool_name,
            "display": event.display,
        }

    if isinstance(event, ToolResultEvent):
        result = event.result
        return (
            "tool_result",
            {
                "tool_call_id": event.tool_call_id,
                "tool_name": event.tool_name,
                "is_error": bool(result.is_error) if result else False,
                "ui_summary": result.ui_summary if result else None,
                "file_changes": (
                    {
                        "path": event.file_changes.path,
                        "added": event.file_changes.added,
                        "removed": event.file_changes.removed,
                    }
                    if event.file_changes
                    else None
                ),
            },
        )

    # ToolApprovalEvent carries an asyncio.Future — deliberately not on the wire.
    if isinstance(event, ToolApprovalEvent):
        return (
            "tool_approval",
            {
                "tool_call_id": event.tool_call_id,
                "tool_name": event.tool_name,
                "display": event.display,
            },
        )

    if isinstance(event, CompactionStartEvent):
        return "compaction_start", {}

    if isinstance(event, CompactionWarningEvent):
        return "compaction_warning", {"usage_percent": event.usage_percent}

    if isinstance(event, CompactionEndEvent):
        return (
            "compaction_complete",
            {
                "tokens_before": event.tokens_before,
                "aborted": event.aborted,
                "reason": event.reason,
            },
        )

    if isinstance(event, VisionCompactedEvent):
        return (
            "vision_compacted",
            {
                "redacted": event.redacted,
                "kept": event.kept,
                "limit": event.limit,
                "reason": event.reason,
            },
        )

    if isinstance(event, ToolCompactedEvent):
        return (
            "tool_compacted",
            {
                "redacted": event.redacted,
                "kept": event.kept,
                "limit": event.limit,
                "chars_redacted": event.chars_redacted,
                "reason": event.reason,
            },
        )

    if isinstance(event, RetryEvent):
        return (
            "retry",
            {
                "attempt": event.attempt,
                "total_attempts": event.total_attempts,
                "delay": event.delay,
                "error": event.error,
            },
        )

    if isinstance(event, ErrorEvent):
        return "error", {"error": event.error}

    if isinstance(event, WarningEvent):
        return "warning", {"warning": event.warning}

    if isinstance(event, InterruptedEvent):
        return "interrupted", {"message": event.message}

    if isinstance(event, LoopDetectedEvent):
        return (
            "loop_detected",
            {
                "tool_name": event.tool_name,
                "repetitions": event.repetitions,
                "stopped": event.stopped,
            },
        )

    return None


#: Every event name this module can emit (useful for client filters and docs).
AGENT_EVENT_NAMES: frozenset[str] = frozenset(
    {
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
        "vision_compacted",
        "tool_compacted",
        "retry",
        "error",
        "warning",
        "interrupted",
        "loop_detected",
    }
)

#: Eva-side lifecycle events published outside the agent event stream.
SERVER_EVENT_NAMES: frozenset[str] = frozenset(
    {"agent_busy", "agent_idle", "ipc_message", "ipc_interrupt"}
)

ALL_EVENT_NAMES: frozenset[str] = AGENT_EVENT_NAMES | SERVER_EVENT_NAMES
