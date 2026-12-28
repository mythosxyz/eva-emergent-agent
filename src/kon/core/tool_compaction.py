"""Tool call compaction — in-window tool output redaction.

Tool outputs are the text equivalent of base64 images: huge, replayed in
every request until the next text compaction, and mostly needed exactly
once. A ``read`` of a 3K-line file or a chatty ``bash`` run costs its tokens
again on *every* turn while it sits in the window, so a long-running agent's
context fills with stale tool output long before the conversation itself
warrants a summary. Text compaction is the sledgehammer (it discards the
conversation too, and spends an LLM call); tool call compaction is the
targeted escape: once the active window carries more live tool-result text
than ``[tool_compaction].max_chars``, the oldest tool results are replaced
in the LLM context view by the loud pointer below until only
``[tool_compaction].keep_last`` remain live. Results below ``min_chars``
are never redacted — placeholders for trivial outputs cost more than the
output. The session file (and shards) keep the verbatim output — only what
the model sees shrinks, so redacted output is still reviewable on demand
(``/export``, session history, or a transcript tap such as a transcript tap).
"""

from collections.abc import Sequence

from ..config import get_config
from ..core.types import Message, TextContent, ToolResultMessage

DEFAULT_TOOL_REDACTION_NOTICE = """\
[TOOL OUTPUT REDACTED: {tool} result, {chars} chars removed]
This tool output was removed from the conversation context by tool call \
compaction to keep the context small. It is preserved verbatim in the \
session transcript. Do NOT guess at what it contained — if you need it \
again, re-run the call (re-read the file, re-run the command) or consult \
the session history."""


class _PlaceholderFields(dict[str, str]):
    """Format map that leaves unknown ``{placeholders}`` intact."""

    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def _format_chars(chars: int) -> str:
    return f"~{chars:,}"


def build_tool_redaction_notice(
    tool_name: str, chars: int, notice_override: str | None = None
) -> str:
    """The pointer text substituted for a redacted tool result.

    ``notice_override`` carries the ``[tool_compaction].redaction_notice``
    override; empty/None means the built-in default. Both support the
    ``{tool}`` (tool name) and ``{chars}`` (rough size removed) placeholders
    — unknown placeholders in an override are left verbatim so prose is never
    silently mangled.
    """
    fields = _PlaceholderFields(tool=tool_name or "tool", chars=_format_chars(chars))
    template = (
        notice_override
        if notice_override and notice_override.strip()
        else DEFAULT_TOOL_REDACTION_NOTICE
    )
    try:
        return template.format_map(fields)
    except (ValueError, KeyError):
        return template


def tool_result_chars(message: Message) -> int:
    """Chars of text content one tool result carries (images excluded —
    those are vision compaction's problem)."""
    if not isinstance(message, ToolResultMessage):
        return 0
    return sum(len(item.text) for item in message.content if isinstance(item, TextContent))


def count_tool_chars(messages: Sequence[Message]) -> int:
    """Total live tool-result text in the (already-redacted) message view."""
    return sum(tool_result_chars(message) for message in messages)


# Rough per-image token cost used when estimating how much context a vision
# compaction frees. Providers bill images in the low thousands of tokens
# (Anthropic-style (w*h)/750 ≈ 1.5K for a megapixel image) — never the base64
# character count, which would overestimate ~200x.
IMAGE_TOKEN_ESTIMATE = 1600


def estimate_redaction_tokens(chars_redacted: int, images_redacted: int) -> int:
    """Approximate context-token reduction from one in-window redaction pass.

    Tool text uses the same ~4 chars/token heuristic as
    ``core.compaction.estimate_tokens``; each redacted image counts as
    ``IMAGE_TOKEN_ESTIMATE``. Used to project the context fill after a
    warning-threshold compaction (and to keep fill estimates honest until
    the next provider measurement catches up)."""
    return chars_redacted // 4 + images_redacted * IMAGE_TOKEN_ESTIMATE


def redacted_tool_notice(message: ToolResultMessage, notice_override: str | None = None) -> str:
    """The notice for one concrete tool result, honouring the config override.

    Reads ``[tool_compaction].redaction_notice`` when ``notice_override`` is
    None (and config is reachable); failures fall back to the built-in
    default so the view never breaks on config problems.
    """
    if notice_override is None:
        try:
            notice_override = get_config().tool_compaction.redaction_notice or None
        except Exception:
            notice_override = None
    return build_tool_redaction_notice(
        message.tool_name, tool_result_chars(message), notice_override
    )
