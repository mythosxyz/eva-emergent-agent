"""
Durable context compaction for long sessions.

Compaction is an EVENT that must never abort the agent: failure is rejected
as a mutation. A boundary lands — with a real LLM summary if any approach
succeeds, with a degraded stub boundary if every approach fails — and the
window always shrinks. The engine walks a retry ladder of varied approaches
(single call → chunked reduction → fine chunked reduction → deterministic
stub) and only user cancellation interrupts it.

Sizing follows the pi-durable principle — measure, don't guess:

- The summarisation source is the POST-BOUNDARY segment (the messages added
  since the last compaction), never the whole stitched shard history. The
  request size is therefore bounded by one segment's growth, not by
  ``[sessions].keep_shards`` days of accumulated raw text (the mechanism
  behind the deployment's repeat 1,043,871-token 400s on a second machine).
- Estimates are calibrated against the provider's own usage report (the
  last real request's token count versus the same view's chars/4 estimate),
  so a tokenizer that runs hotter than ~4 chars/token (GLM, CJK, code) can
  no longer slip an oversized request past the cap gate.
- The summary request's output budget is clamped against the ESTIMATED
  REQUEST SIZE, not against the live-window usage — asking for 16,384
  output tokens on top of a near-full window is exactly how a 400 happens
  by a few thousand tokens.

Overflow formula:
    total_tokens >= context_window - min(buffer_tokens, max_output_tokens)
"""

import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass, field

from ..async_utils import OperationCancelledError
from ..core.errors import format_error
from ..core.types import (
    AssistantMessage,
    ImageContent,
    Message,
    TextContent,
    TextPart,
    ThinkingContent,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from ..llm.base import BaseProvider

SUMMARIZATION_PROMPT = """Provide a detailed prompt for continuing our \
conversation above. Focus on information that would be helpful for \
continuing the conversation, including what we did, what we're doing, \
which files we're working on, and what we're going to do next. \
The summary that you construct will be used so that another agent \
can read it and continue the work.

When constructing the summary, try to stick to this template:
---
## Goal

[What goal(s) is the user trying to accomplish?]

## Instructions

- [What important instructions did the user give you that are relevant]
- [If there is a plan or spec, include information about it
  so next agent can continue using it]

## Discoveries

[What notable things were learned during this conversation that would
be useful for the next agent to know when continuing the work]

## Accomplished

[What work has been completed, what work is still in progress,
and what work is left?]

## Relevant files / directories

[Construct a structured list of relevant files that have been read,
edited, or created that pertain to the task at hand. If all the files
in a directory are relevant, include the path to the directory.]
---"""

# Alias documenting intent: the built-in prompt used when no override is
# configured via [compaction].manual_summary_prompt / auto_summary_prompt.
DEFAULT_SUMMARIZATION_PROMPT = SUMMARIZATION_PROMPT

# Chunk sizes for the reduction ladder, in estimated tokens. The fine pass
# fits models whose real context is far smaller than advertised (DeepInfra
# silent-empty behavior) and providers that reject anything above ~10K.
CHUNK_TOKEN_CAP = 30_000
CHUNK_FINE_TOKEN_CAP = 8_000

# Tool-result text cap for summarisation requests (pi serialises at 2000;
# kon keeps a little more because Eva's delegates summarise longer briefs).
DEFAULT_TOOL_RESULT_CHAR_CAP = 4000

# Margin reserved on top of the estimated summary input to absorb the
# summarization prompt and tokenization rounding so the summary request can't
# spill a token over the context window (e.g. a 1-token 400 against vLLM).
_SUMMARY_MARGIN = 256


def resolve_summary_prompt(prompt: str | None) -> str:
    """Return the summarisation prompt to send to the compaction delegate.

    ``prompt`` carries the ``[compaction].manual_summary_prompt`` or
    ``[compaction].auto_summary_prompt`` override. Empty/None means "use the
    built-in default". Whitespace-only values are treated as empty so a
    stray blank line in config.toml never produces a useless prompt.
    """
    if prompt is not None and prompt.strip():
        return prompt
    return SUMMARIZATION_PROMPT


def summary_max_tokens(
    context_window: int | None,
    request_tokens: int,
    provider_max_tokens: int | None,
    margin: int = _SUMMARY_MARGIN,
) -> int | None:
    """Clamp the summary request's output budget so input + output fits the window.

    ``request_tokens`` is the ESTIMATED size of the summarisation request
    itself — the clamp that previously keyed off the live window's usage
    asked for the full default budget (16,384) on top of a request that was
    already near the window, and 400'd by exactly that margin (the deployment:
    "1043871 input tokens and asks for 16384 output tokens").

    Returns ``None`` when the window is unknown (use the provider default)
    or ``0`` when the window is already exhausted by the input alone — the
    caller must shrink the request (chunked path) rather than send it.

    Pass the SUMMARISER's effective window (``kon.llm.manifest``:
    ``ModelParams.effective_window`` — a host's combined input+output budget
    when the dialect declares one, else the plain window), not the main
    model's window: the request runs on the delegate, so the delegate's
    arithmetic is what 400s.
    """
    if context_window is None:
        return None
    budget = context_window - int(request_tokens) - margin
    if budget <= 0:
        return 0
    capped = min(provider_max_tokens, budget) if provider_max_tokens else budget
    return max(0, capped)


def _truncate_text(text: str, cap: int) -> str:
    """Truncate ``text`` to ``cap`` characters with a loud marker."""
    if cap <= 0 or len(text) <= cap:
        return text
    return f"{text[:cap]}\n…[+{len(text) - cap} chars truncated]"


def _images_as_text(content: list[TextContent | ImageContent]) -> list[TextContent | ImageContent]:
    """Replace image payloads with text placeholders for the summarisation request.

    A summary can't describe pixels, and summarisation delegates (DeepSeek on
    DeepInfra, etc) tokenize the base64 as text — a couple of screenshots add
    a million tokens to a request that is supposed to summarise prose (the deployment's
    400 "Input too long 1072467" was exactly this: two sidecar images,
    ~2.4MB of base64, re-inlined on session load). Swap each image for a short
    text note so the delegate sees that an image existed, not its bytes.
    """
    if not any(isinstance(item, ImageContent) for item in content):
        return content
    result: list[TextContent | ImageContent] = []
    for item in content:
        if isinstance(item, ImageContent):
            name = item.display_name or "image"
            result.append(TextContent(text=f"[image omitted: {name}]"))
        else:
            result.append(item)
    return result


def _strip_tool_machinery(
    messages: Sequence[Message], tool_result_char_cap: int = 0
) -> list[Message]:
    """Flatten tool-call structure into plain user/assistant text messages.

    Many summarisation models (DeepSeek-V4-Flash, Gemma, etc on hosts like
    DeepInfra) reject:

    - Assistant messages containing ``tool_calls`` when no tools are defined
      in the request
    - Messages with the ``tool`` role (orphan tool results)

    For compaction we don't need the tool structure — just the text content.
    This function:

    - Strips ``ToolCall`` items from assistant messages (keeps text only)
    - Converts ``ToolResultMessage`` to ``UserMessage`` with a "Tool result:"
      prefix so the model still sees what tools did
    - Drops empty assistant messages that contained only tool calls
    - Replaces image payloads with text placeholders (see ``_images_as_text``)
    - Optionally truncates each tool result's text to
      ``tool_result_char_cap`` characters (pi serialises tool results at
      2000 chars for the same reason: unbounded replay of `read`/`bash`
      output dominates summarisation requests)

    Returns a new list; the input is not mutated.
    """
    result: list[Message] = []
    for msg in messages:
        if isinstance(msg, (UserMessage, ToolResultMessage)) and isinstance(msg.content, list):
            content = _images_as_text(msg.content)
            if tool_result_char_cap > 0 and isinstance(msg, ToolResultMessage):
                content = [
                    item.model_copy(
                        update={"text": _truncate_text(item.text, tool_result_char_cap)}
                    )
                    if isinstance(item, TextContent)
                    else item
                    for item in content
                ]
            msg = msg.model_copy(update={"content": content})
        if isinstance(msg, AssistantMessage):
            text_only: list[TextContent | ThinkingContent | ToolCall] = [
                TextContent(text=item.text)
                for item in msg.content
                if isinstance(item, TextContent) and item.text.strip()
            ]
            tool_calls = [item for item in msg.content if isinstance(item, ToolCall)]
            if text_only:
                result.append(AssistantMessage(content=text_only, stop_reason=msg.stop_reason))
            elif tool_calls:
                # Replace tool-call-only assistant message with a stub so the
                # subsequent tool result still reads coherently.
                tool_names = ", ".join(t.name for t in tool_calls)
                result.append(
                    AssistantMessage(
                        content=[TextContent(text=f"(called tool: {tool_names})")],
                        stop_reason=msg.stop_reason,
                    )
                )
        elif isinstance(msg, ToolResultMessage):
            text_parts = [
                _truncate_text(item.text, tool_result_char_cap)
                if tool_result_char_cap > 0
                else item.text
                for item in msg.content
                if isinstance(item, TextContent) and item.text.strip()
            ]
            if text_parts:
                combined = "\n".join(text_parts)
                result.append(UserMessage(content=f"Tool result:\n{combined}"))
        else:
            result.append(msg)
    return result


def is_overflow(
    usage: Usage, context_window: int, max_output_tokens: int, buffer_tokens: int
) -> bool:
    count = (
        usage.input_tokens
        + usage.output_tokens
        + usage.cache_read_tokens
        + usage.cache_write_tokens
    )
    reserved = min(buffer_tokens, max_output_tokens)
    usable = context_window - reserved
    return count >= usable


def _calculate_context_tokens(usage: Usage) -> int:
    return (
        usage.input_tokens
        + usage.output_tokens
        + usage.cache_read_tokens
        + usage.cache_write_tokens
    )


def calibration_ratio(usage_total: int, view_estimate: int) -> float:
    """Real-token to estimate ratio from the provider's own usage report.

    ``usage_total`` is the token count the PROVIDER reported for a request
    whose content is approximated by ``view_estimate`` (chars/4). A ratio
    above 1.0 means the tokenizer runs hotter than the estimator assumes —
    GLM-5.3-Flash on code/CJK runs ~1.5-3x hotter, which is how 900K-token
    estimates sailed past a 1M-token window (1043871 real tokens). Clamped
    to [1.0, 4.0]: the floor keeps estimates honest, the ceiling stops one
    weird usage report from pushing every compaction onto the chunked path.
    """
    if usage_total <= 0 or view_estimate <= 0:
        return 1.0
    return max(1.0, min(4.0, usage_total / view_estimate))


@dataclass
class SummaryAttempt:
    """One rung of the retry ladder and why it failed (empty error = success)."""

    approach: str
    error: str = ""

    def to_meta(self) -> dict[str, str]:
        return {"approach": self.approach, "error": self.error}


@dataclass
class SummaryOutcome:
    """Result of a durable summarisation run.

    ``degraded`` marks a stub boundary (deterministic extraction, no LLM) —
    the compaction landed and the window shrank, but the summary is a
    lossy recovery scaffold, not a briefing. Surfaced in the boundary's
    ``details`` so post-mortems can tell a clean compaction from a rescue.

    ``model``/``base_url`` record the summariser's identity — the delegate
    (or main provider) that actually served the summary (ISSUES.md: compaction
    boundaries didn't record which model served the summary, and "did
    DeepSeek do it?" cost a full audit to disprove). The
    ``details.settings`` stamp remains the MAIN-model session
    self-description; THIS is the summariser provenance.
    """

    text: str
    approach: str
    attempts: list[SummaryAttempt] = field(default_factory=list)
    degraded: bool = False
    request_token_estimate: int = 0
    calibration: float = 1.0
    model: str = ""
    base_url: str = ""

    @property
    def ok(self) -> bool:
        return not self.degraded

    def to_meta(self) -> dict[str, object]:
        return {
            "approach": self.approach,
            "degraded": self.degraded,
            "request_token_estimate": self.request_token_estimate,
            "calibration": round(self.calibration, 3),
            "model": self.model,
            "base_url": self.base_url,
            "attempts": [a.to_meta() for a in self.attempts],
        }


def estimate_tokens(messages: Sequence[Message]) -> int:
    """Rough token estimate (~4 chars/token) for sizing decisions.

    Text counts at ~4 chars/token. Image base64 deliberately over-counts at
    ~2 chars/token (double-weighted: ``len(data) * 2`` in the char pool, i.e.
    ``len(data) / 2`` tokens) because that is how tokenizers actually treat
    base64 — under-counting here is what let two screenshots sneak a 1M-token
    compaction request past the ``summary_input_token_cap`` gate. Tool-call
    arguments are counted too: they replay in the summarisation request even
    though the machinery stripping drops the call structure itself.

    Raw estimates are only half the sizing story — pair with
    ``calibration_ratio`` (provider usage vs the same view) for the number
    the cap gate should compare against.
    """
    total_chars = 0
    for m in messages:
        content = getattr(m, "content", None)
        if content is None:
            continue
        if isinstance(content, str):
            total_chars += len(content)
            continue
        if isinstance(content, list):
            for item in content:
                if isinstance(item, str):
                    total_chars += len(item)
                    continue
                text = getattr(item, "text", None)
                if isinstance(text, str):
                    total_chars += len(text)
                data = getattr(item, "data", None)
                if isinstance(data, str) and data:
                    # Image base64: count at the tokenizer's real rate (~2
                    # chars/token), not the prose rate — see docstring.
                    total_chars += len(data) * 2
                arguments = getattr(item, "arguments", None)
                if isinstance(arguments, dict) and arguments:
                    total_chars += len(json.dumps(arguments))
    return total_chars // 4


# ---------------------------------------------------------------------------
# Deterministic stub summary — the final rung. No LLM, cannot fail, bounded.
# ---------------------------------------------------------------------------

_STUB_TAIL_MESSAGES = 40
_STUB_TOOL_RESULT_CHARS = 500
_STUB_USER_ASK_CHARS = 300
_STUB_CHAR_BUDGET = 30_000


def build_stub_summary(messages: Sequence[Message], previous_summary: str | None = None) -> str:
    """Deterministic recovery scaffold used when every LLM approach failed.

    This is NOT a briefing — it is a bounded extraction (recent tail, user
    asks, files touched) plus the previous compaction's briefing verbatim.
    It exists so the boundary ALWAYS lands: a degraded boundary that shrinks
    the window beats an aborted compaction that leaves the agent wedged
    above its window forever (the deployment death spiral). The continue/recovery
    prompt re-reads identity and memory files, so the scaffold's job is to
    point at state, not to replace it.
    """
    sections: list[str] = [
        "## Degraded compaction boundary",
        "",
        "Every LLM summarisation attempt failed (provider errors above). "
        "This boundary is a deterministic extraction, not a briefing: "
        "re-read the files and memory listed below before acting, and treat "
        "the previous briefing (if present) as the authoritative context.",
        "",
    ]
    used = sum(len(s) for s in sections)

    if previous_summary and previous_summary.strip():
        prev = previous_summary.strip()
        sections.append("## Previous briefing (older history)")
        sections.append("")
        sections.append(prev)
        sections.append("")
        used += len(prev)

    user_asks: list[str] = []
    files: list[str] = []
    for m in messages:
        if isinstance(m, UserMessage):
            text = (
                m.content
                if isinstance(m.content, str)
                else "".join(item.text for item in m.content if isinstance(item, TextContent))
            )
            text = text.strip()
            if text and not text.startswith("Tool result:"):
                user_asks.append(text[:_STUB_USER_ASK_CHARS])
        elif isinstance(m, AssistantMessage):
            for item in m.content:
                if isinstance(item, ToolCall):
                    args = item.arguments or {}
                    for key in ("path", "file_path", "notebook_path"):
                        value = args.get(key)
                        if isinstance(value, str) and value not in files:
                            files.append(value)
    if user_asks:
        body = "\n".join(f"- {a}" for a in user_asks[-10:])
        sections.append("## Recent user requests")
        sections.append("")
        sections.append(body)
        sections.append("")
        used += len(body)
    if files:
        body = "\n".join(f"- {f}" for f in files[-30:])
        sections.append("## Files touched (verify before editing)")
        sections.append("")
        sections.append(body)
        sections.append("")
        used += len(body)

    # Recent tail: last messages, text-only, tool results truncated hard.
    tail_parts: list[str] = []
    for m in list(messages)[-_STUB_TAIL_MESSAGES:]:
        if used >= _STUB_CHAR_BUDGET:
            break
        if isinstance(m, ToolResultMessage):
            text = "".join(item.text for item in m.content if isinstance(item, TextContent))
            entry = f"[tool result] {_truncate_text(text.strip(), _STUB_TOOL_RESULT_CHARS)}"
        elif isinstance(m, AssistantMessage):
            text = "".join(
                item.text for item in m.content if isinstance(item, TextContent)
            ).strip()
            entry = f"[assistant] {text[:1000]}" if text else None
        elif isinstance(m, UserMessage):
            text = (
                m.content
                if isinstance(m.content, str)
                else "".join(item.text for item in m.content if isinstance(item, TextContent))
            )
            entry = f"[user] {text.strip()[:1000]}"
        else:
            entry = None
        if entry:
            tail_parts.append(entry)
            used += len(entry) + 1
    if tail_parts:
        sections.append("## Recent conversation tail (raw, truncated)")
        sections.append("")
        sections.append("\n\n".join(tail_parts))

    return "\n".join(sections).strip()


# ---------------------------------------------------------------------------
# Boundary post-processing: the LAM append ()
# ---------------------------------------------------------------------------

# The label the LAM rides under inside a compaction summary. The next
# window's prior tokens become EOD_SUM + LAM: the delegate's distillation
# plus the seat's own last words, verbatim — inheritance, not retrieval.
LAM_HEADER = "## Last Assistant Message (LAM)"

LAM_PROVENANCE = (
    "*Captured verbatim from the curate turn's closing prose at this "
    "boundary — prose only, no toolcall or reasoning blocks. This is your "
    "own last act; treat it as trajectory, not retrieval.*"
)


def append_lam_block(summary: str, lam: str) -> str:
    """Append the held Last Assistant Message (LAM) to a compaction summary.

     simple first step — capture + hold + append + label. The
    sleep cycle holds the curate turn's prose across stage 2 → stage 3 and
    hands it here so the boundary lands as EOD_SUM + LAM. An empty or blank
    LAM appends nothing (the boundary stays the delegate's summary alone).
    """
    text = (lam or "").strip()
    if not text:
        return summary
    base = (summary or "").strip()
    block = f"{LAM_HEADER}\n\n{LAM_PROVENANCE}\n\n{text}"
    return f"{base}\n\n---\n\n{block}" if base else block


# ---------------------------------------------------------------------------
# LLM summarisation primitives
# ---------------------------------------------------------------------------


async def generate_summary(
    messages: Sequence[Message],
    provider: BaseProvider,
    system_prompt: str | None = None,
    max_tokens: int | None = None,
    cancel_event: asyncio.Event | None = None,
    prompt: str | None = None,
    previous_summary: str | None = None,
    tool_result_char_cap: int = 0,
) -> str:
    """Send the conversation + summarization prompt to the LLM, return summary text.

    ``prompt`` overrides the built-in ``SUMMARIZATION_PROMPT`` (see
    ``resolve_summary_prompt``); it is the hook for the configurable
    ``[compaction].manual_summary_prompt`` / ``auto_summary_prompt``.

    ``previous_summary`` threads the last compaction's briefing into the
    request (pi's iterative-summary shape): the source is one bounded
    segment, the older context arrives as text. Nothing is lost by bounding
    the source because the previous briefing carries it.

    ``tool_result_char_cap`` truncates each tool result's text in the
    request (0 = off). Both auto-recovery paths enable it — unbounded
    `bash`/`read` replay is how summarisation requests grow past windows.

    If ``cancel_event`` is provided and becomes set during the stream, the
    summary is aborted via ``aclose()`` and ``OperationCancelledError`` is
    raised. Callers should propagate that to indicate the user interrupted
    compaction.

    Raises ``RuntimeError`` if the stream completes with no text or yields a
    ``StreamError``. The durable ladder treats BOTH as "this approach
    failed" and falls through to the next rung.
    """
    from ..async_utils import await_or_cancel
    from ..core.types import StreamError

    # Sanitise: many summarisation models (DeepSeek-V4-Flash, Gemma, etc) reject
    # `tool` role messages and assistant messages containing tool_calls when no
    # tools are defined in the request. Strip them down to plain text.
    clean_messages = _strip_tool_machinery(messages, tool_result_char_cap)
    prompt_text = resolve_summary_prompt(prompt)
    if previous_summary and previous_summary.strip():
        prompt_text = (
            f"{prompt_text}\n\n---\nAn older briefing from previously compacted "
            f"history follows. Fold anything still relevant into your summary:\n\n"
            f"{previous_summary.strip()}"
        )
    summary_messages: list[Message] = [*clean_messages, UserMessage(content=prompt_text)]

    stream = None
    try:
        stream = await provider.stream(
            summary_messages, system_prompt=system_prompt, tools=None, max_tokens=max_tokens
        )
    except OperationCancelledError:
        raise
    except Exception as e:
        # Connection failures, HTTP 4xx/5xx at request-open: same treatment
        # as a mid-stream error — this APPROACH failed, the ladder moves on.
        # An escaping exception here would abort the whole compaction (the
        # exact wedge this engine exists to prevent).
        raise RuntimeError(f"Summarisation stream failed: {format_error(e)}") from e

    text_parts: list[str] = []
    stream_error: str | None = None

    async def _drain() -> None:
        nonlocal stream_error
        async for part in stream:
            if isinstance(part, TextPart):
                text_parts.append(part.text)
            elif isinstance(part, StreamError):
                stream_error = part.error

    try:
        drain_task = asyncio.create_task(_drain())
        await await_or_cancel(drain_task, cancel_event)
    except OperationCancelledError:
        await stream.aclose()
        raise

    if stream_error:
        raise RuntimeError(f"Summarisation stream failed: {stream_error}")

    summary = "".join(text_parts).strip()
    if not summary:
        raise RuntimeError(
            "Summarisation stream completed but produced no text. This usually "
            "means the API rejected the request (e.g. invalid model id, "
            "unsupported message format, oversized input). Check the model and "
            "base_url in your [compaction] config."
        )

    return summary


def summarise_request_estimate(
    messages: Sequence[Message],
    *,
    previous_summary: str | None = None,
    tool_result_char_cap: int = 0,
    calibration: float = 1.0,
) -> int:
    """Calibrated token estimate of the exact text a summarisation request carries.

    Sizing runs on the *sanitised* messages — the exact text that reaches
    the delegate. Raw-session images would otherwise dominate the estimate
    (base64 far outweighs prose) and push every compaction onto the chunked
    path even though the sanitised request is small. The estimate is scaled
    by ``calibration`` (provider-reported tokens vs estimator on the same
    view) so hot tokenizers can't slip past the cap gate.
    """
    sanitised = _strip_tool_machinery(messages, tool_result_char_cap)
    estimate = estimate_tokens(sanitised)
    prompt_extra = len(resolve_summary_prompt(None)) // 4
    if previous_summary and previous_summary.strip():
        prompt_extra += len(previous_summary) // 4
    total = estimate + prompt_extra
    return max(1, int(total * max(1.0, calibration)))


async def build_summary(
    messages: Sequence[Message],
    provider: BaseProvider,
    system_prompt: str | None = None,
    cancel_event: asyncio.Event | None = None,
    token_cap: int = 0,
    max_tokens: int | None = None,
    prompt: str | None = None,
    previous_summary: str | None = None,
    tool_result_char_cap: int = 0,
    calibration: float = 1.0,
    context_window: int | None = None,
    provider_max_tokens: int | None = None,
    stub_fallback: bool = True,
    summariser_model: str = "",
    summariser_base_url: str = "",
) -> SummaryOutcome:
    """Build a compaction summary by walking the durable retry ladder.

    Approaches, in order — each failure falls through to the next; failure
    never propagates (only user cancellation does):

    1. **single** — one call with the whole (sanitised, tool-truncated)
       segment. Taken when the calibrated estimate fits ``token_cap`` AND
       fits the window with room for output; skipped otherwise.
    2. **chunked** — overlapping ~30K-token chunks, each summarised, then a
       final reduction over the chunk summaries. Survives providers that
       silently return empty past their real window and providers whose
       advertised limit exceeds their actual one.
    3. **chunked-fine** — same reduction at ~8K tokens for providers that
       reject even 30K (small real windows, strict hosts).
    4. **stub** — deterministic extraction (``build_stub_summary``), no
       LLM. Marks the outcome ``degraded``; only taken when
       ``stub_fallback`` is true (default). Without it the ladder re-raises
       the last error so callers keep their historic abort semantics.

    ``calibration`` scales the size estimates (see ``calibration_ratio``).
    ``max_tokens`` pins the single call's output budget explicitly (manual
    ``/compact`` passes it); otherwise ``summary_max_tokens`` clamps against
    the window minus the request estimate. ``context_window``/``provider_max_tokens``
    describe the SUMMARISER (the delegate's manifest parameters when one is
    configured — see ``kon.llm.manifest``), not the main model.
    ``summariser_model``/``summariser_base_url`` stamp provenance into the
    outcome (boundary details "did DeepSeek do it?" — answerable in seconds).
    """
    attempts: list[SummaryAttempt] = []

    request_est = summarise_request_estimate(
        messages,
        previous_summary=previous_summary,
        tool_result_char_cap=tool_result_char_cap,
        calibration=calibration,
    )

    # Chunk sizes: the operator's ``summary_input_token_cap`` caps the chunks
    # too (a tiny cap means tiny chunks — the cap IS the max request size);
    # a rung whose chunk size would carry the whole request anyway is skipped
    # (an identical retry is not a varied approach).
    chunk_caps: list[int] = []
    for size in (CHUNK_TOKEN_CAP, CHUNK_FINE_TOKEN_CAP):
        capped = min(size, token_cap) if token_cap > 0 else size
        if request_est > capped and (not chunk_caps or capped < chunk_caps[-1]):
            chunk_caps.append(capped)

    async def _try_single() -> str | None:
        # Cap gate: calibrated request must fit the configured input cap.
        if token_cap > 0 and request_est > token_cap:
            attempts.append(
                SummaryAttempt(
                    "single", f"calibrated request ~{request_est} tokens exceeds cap {token_cap}"
                )
            )
            return None
        budget = max_tokens
        if budget is None:
            clamped = summary_max_tokens(context_window, request_est, provider_max_tokens)
            if clamped == 0:
                attempts.append(
                    SummaryAttempt(
                        "single", f"request ~{request_est} tokens exhausts window {context_window}"
                    )
                )
                return None
            budget = clamped
        try:
            text = await generate_summary(
                messages,
                provider,
                system_prompt=system_prompt,
                cancel_event=cancel_event,
                max_tokens=budget,
                prompt=prompt,
                previous_summary=previous_summary,
                tool_result_char_cap=tool_result_char_cap,
            )
        except OperationCancelledError:
            raise
        except RuntimeError as e:
            attempts.append(SummaryAttempt("single", str(e)[:500]))
            return None
        attempts.append(SummaryAttempt("single"))
        return text

    async def _try_chunked(chunk_cap: int, approach: str) -> str | None:
        try:
            text = await _summarise_in_chunks(
                messages,
                provider,
                system_prompt,
                cancel_event,
                chunk_cap,
                max_tokens=max_tokens,
                prompt=prompt,
                previous_summary=previous_summary,
                tool_result_char_cap=tool_result_char_cap,
                context_window=context_window,
                provider_max_tokens=provider_max_tokens,
            )
        except OperationCancelledError:
            raise
        except RuntimeError as e:
            attempts.append(SummaryAttempt(approach, str(e)[:500]))
            return None
        attempts.append(SummaryAttempt(approach))
        return text

    text = await _try_single()
    if text is not None:
        return SummaryOutcome(
            text=text,
            approach="single",
            attempts=attempts,
            request_token_estimate=request_est,
            calibration=calibration,
            model=summariser_model,
            base_url=summariser_base_url,
        )

    for idx, capped in enumerate(chunk_caps):
        approach = "chunked" if idx == 0 else "chunked-fine"
        text = await _try_chunked(capped, approach)
        if text is not None:
            return SummaryOutcome(
                text=text,
                approach=approach,
                attempts=attempts,
                request_token_estimate=request_est,
                calibration=calibration,
                model=summariser_model,
                base_url=summariser_base_url,
            )

    # Every LLM approach failed. Stub boundary or re-raise (historic abort).
    if not stub_fallback:
        raise RuntimeError(attempts[-1].error if attempts else "summarisation failed")
    stub = build_stub_summary(messages, previous_summary=previous_summary)
    attempts.append(SummaryAttempt("stub"))
    return SummaryOutcome(
        text=stub,
        approach="stub",
        attempts=attempts,
        degraded=True,
        request_token_estimate=request_est,
        calibration=calibration,
        model=summariser_model,
        base_url=summariser_base_url,
    )


async def _summarise_in_chunks(
    messages: Sequence[Message],
    provider: BaseProvider,
    system_prompt: str | None,
    cancel_event: asyncio.Event | None,
    chunk_token_cap: int,
    max_tokens: int | None = None,
    prompt: str | None = None,
    previous_summary: str | None = None,
    tool_result_char_cap: int = 0,
    context_window: int | None = None,
    provider_max_tokens: int | None = None,
) -> str:
    """Chunked reduction: summarise overlapping chunks, then summarise those.

    Every request here is bounded by ``chunk_token_cap`` — both the per-chunk
    inputs and the final reduction over chunk summaries. The previous
    briefing is folded into the FINAL reduction (it summarises the whole
    segment; the per-chunk passes stay context-free so any chunk can fail
    and retry independently).
    """
    chunk_size_chars = chunk_token_cap * 4
    overlap_chars = chunk_size_chars // 10

    chunk_summaries: list[str] = []
    i = 0
    while i < len(messages):
        chunk: list[Message] = []
        chunk_chars = 0
        j = i
        while j < len(messages) and chunk_chars < chunk_size_chars:
            m = messages[j]
            chunk.append(m)
            chunk_chars += estimate_tokens([m]) * 4
            j += 1
        if not chunk:
            break
        chunk_est = summarise_request_estimate(
            chunk, tool_result_char_cap=tool_result_char_cap, calibration=1.0
        )
        budget = max_tokens
        if budget is None:
            clamped = summary_max_tokens(context_window, chunk_est, provider_max_tokens)
            # 0 = window exhausted (unknown/absurdly small window): a tiny
            # fixed budget still produces text; the chunk content is small.
            budget = clamped if clamped else 1024
        partial = await generate_summary(
            chunk,
            provider,
            system_prompt=system_prompt,
            cancel_event=cancel_event,
            max_tokens=budget,
            prompt=prompt,
            tool_result_char_cap=tool_result_char_cap,
        )
        chunk_summaries.append(partial)
        advance_chars = max(1, chunk_size_chars - overlap_chars)
        walked = 0
        k = i
        while k < j and walked < advance_chars:
            walked += estimate_tokens([messages[k]]) * 4
            k += 1
        i = max(k, i + 1)

        if cancel_event and cancel_event.is_set():
            raise OperationCancelledError()

    if len(chunk_summaries) == 1:
        return chunk_summaries[0]

    from ..core.types import UserMessage as _UserMessage

    synthetic: list[Message] = [
        _UserMessage(content=f"Summary chunk {n + 1}:\n{s}") for n, s in enumerate(chunk_summaries)
    ]
    reduce_est = summarise_request_estimate(
        synthetic, previous_summary=previous_summary, calibration=1.0
    )
    budget = max_tokens
    if budget is None:
        clamped = summary_max_tokens(context_window, reduce_est, provider_max_tokens)
        budget = clamped if clamped else 2048
    return await generate_summary(
        synthetic,
        provider,
        system_prompt=system_prompt,
        cancel_event=cancel_event,
        max_tokens=budget,
        # The final reduction over chunk summaries is still a summarisation
        # task, so it uses the same configured prompt — plus the previous
        # briefing, folded here where it applies to the whole segment.
        prompt=prompt,
        previous_summary=previous_summary,
    )
