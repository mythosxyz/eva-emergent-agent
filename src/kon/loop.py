"""
Run the agent loop and stream events for the UI.

Each turn runs `run_single_turn()`, forwards turn/tool events immediately, persists assistant/tool
messages to the session, and decides whether to continue. After every turn, overflow compaction
may run and emit its own start/end events so the UI can reflect that state in real time.

The loop ends on stop/error/interruption, compaction pause mode, or max turns.
"""

import asyncio
import contextlib
import os
import re
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import datetime

from . import config as kon_config
from .async_utils import OperationCancelledError, sleep_or_cancel
from .context import Context, formatted_agent_mds, formatted_git_context, formatted_skills
from .core.compaction import (
    DEFAULT_TOOL_RESULT_CHAR_CAP,
    SummaryOutcome,
    build_summary,
    calibration_ratio,
    estimate_tokens,
    is_overflow,
)
from .core.errors import format_error
from .core.recovery import (
    ROTATION_STUB_SUMMARY,
    build_recovery_user_message,
    default_warning_prompt,
)
from .core.tool_compaction import estimate_redaction_tokens
from .core.types import (
    AssistantMessage,
    ImageContent,
    Message,
    StopReason,
    TextContent,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from .events import (
    AgentEndEvent,
    AgentStartEvent,
    CompactionEndEvent,
    CompactionStartEvent,
    CompactionWarningEvent,
    ErrorEvent,
    Event,
    InterruptedEvent,
    LoopDetectedEvent,
    ToolCompactedEvent,
    TurnEndEvent,
    TurnStartEvent,
    VisionCompactedEvent,
)
from .llm import BaseProvider
from .llm.manifest import resolve_model_params
from .loop_detection import DEFAULT_LOOP_NUDGE_PROMPT, LoopAction, LoopDetector
from .session import MessageEntry, Session
from .tools import BaseTool
from .turn import run_single_turn


def build_system_prompt(
    cwd: str, context: Context | None = None, tools: list[BaseTool] | None = None
) -> str:
    now = datetime.now()
    date_time = now.strftime("%A, %B %d, %Y at %I:%M %p %Z").strip()

    if context is None:
        context = Context.load(cwd)

    prompt = kon_config.llm.system_prompt.content

    if tools:
        guidelines: list[str] = []
        seen_guidelines: set[str] = set()
        for tool in tools:
            for guideline in tool.prompt_guidelines:
                if guideline in seen_guidelines:
                    continue
                guidelines.append(guideline)
                seen_guidelines.add(guideline)
        if guidelines:
            prompt += "\n\n# Tool usage\n\n- " + "\n- ".join(guidelines)

    if context.agents_files:
        prompt += "\n\n" + formatted_agent_mds(context.agents_files)

    if context.skills:
        prompt += "\n\n" + formatted_skills(context.skills)

    if kon_config.llm.system_prompt.git_context:
        git_context = formatted_git_context(cwd)
        if git_context:
            prompt += "\n\n" + git_context

    prompt += f"\n\n# Env\n\nCurrent date and time: {date_time}"
    prompt += f"\nCurrent working directory: {cwd}"

    return prompt


@dataclass
class AgentConfig:
    context_window: int | None = None
    max_output_tokens: int | None = None


# Provider rejections that mean "the request itself no longer fits the
# window" — the trigger for emergency compaction + turn retry. Matches the
# OpenAI/vLLM/Anthropic phrasings seen in the fleet (the deployment's 400: "accepts
# at most 1048576 combined input and output tokens").
_OVERLENGTH_RE = re.compile(
    r"combined input and output tokens"
    r"|context length exceeded"
    r"|context_length_exceeded"
    r"|maximum context length"
    r"|input tokens and (?:asks|requests?|requires?) for"
    r"|reduce the input length"
    r"|prompt is too long"
    r"|input too long",
    re.IGNORECASE,
)


def is_overlength_error(error_text: str) -> bool:
    """True when a provider error means the request outgrew the window."""
    return bool(error_text) and bool(_OVERLENGTH_RE.search(error_text))


class Agent:
    def __init__(
        self,
        provider: BaseProvider,
        tools: list[BaseTool],
        session: Session,
        cwd: str | None = None,
        context: Context | None = None,
        system_prompt: str | None = None,
        config: AgentConfig | None = None,
        compaction_provider: BaseProvider | None = None,
        boundary_hook: Callable[[], None] | None = None,
        on_redaction_savings: Callable[[int], None] | None = None,
    ):
        self.provider = provider
        self.tools = tools
        self.session = session
        self.config = config or AgentConfig()
        self._cwd = cwd or os.getcwd()
        self._context = context or Context.load(self._cwd)
        self._system_prompt = system_prompt or build_system_prompt(
            self._cwd, self._context, tools=tools
        )
        self._run_usage = Usage()
        self._warning_fired_for_cycle = False
        # Optional delegate for compaction summaries; falls back to main provider.
        self._compaction_provider = compaction_provider
        # Fired right after a compaction boundary is appended (auto-overflow
        # path). The runtime uses it for Layer B settings re-evaluation
        # (PRD-002): swap provider/model/system prompt while the loop is
        # safely between turns. Must never raise.
        self.boundary_hook = boundary_hook
        # Notified with the estimated context-token savings of every in-window
        # tool/vision redaction that fires inside the loop, so the runtime can
        # keep its fill estimates honest until the next provider measurement
        # catches up. Must never raise.
        self._on_redaction_savings = on_redaction_savings

    def _report_redaction_savings(self, tokens: int) -> None:
        if tokens > 0 and self._on_redaction_savings is not None:
            with contextlib.suppress(Exception):
                self._on_redaction_savings(tokens)

    def _summary_prompt(self, *, auto: bool) -> str:
        """The delegate summarisation prompt: SYSTEM.md first, config fallback.

        ``compaction.auto`` / ``compaction.manual`` in SYSTEM.md override the
        matching ``[compaction]`` config prose — read fresh at every boundary
        so the seat can retune its own delegate briefings without a restart.
        Empty everywhere = the engine's built-in default prompt.
        """
        from .context.system import KEY_COMPACTION_AUTO, KEY_COMPACTION_MANUAL, system_prose

        configured = (
            kon_config.compaction.auto_summary_prompt
            if auto
            else kon_config.compaction.manual_summary_prompt
        )
        key = KEY_COMPACTION_AUTO if auto else KEY_COMPACTION_MANUAL
        return system_prose(key, configured, self._cwd).strip()

    def _recovery_prompt(self) -> str:
        """The Continuation Recovery prose: SYSTEM.md first, config fallback."""
        from .context.system import KEY_COMPACTION_RECOVERY, system_prose

        return system_prose(
            KEY_COMPACTION_RECOVERY, kon_config.compaction.recovery_prompt, self._cwd
        )

    @property
    def context(self) -> Context:
        return self._context

    @property
    def compaction_warning_fired(self) -> bool:
        """True from the warning threshold crossing until the next boundary.

        Surfaces the pending-boundary state to remote observers (IPC status,
        lounge banners): a warning fired means compaction is imminent unless
        usage drops or a manual boundary lands first.
        """
        return self._warning_fired_for_cycle

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    def reload_context(self) -> None:
        self._context = Context.load(self._cwd)
        self._system_prompt = build_system_prompt(self._cwd, self._context, tools=self.tools)

    @property
    def messages(self) -> list[Message]:
        return self.session.messages

    def _add_usage(self, usage: Usage | None) -> None:
        if usage:
            self._run_usage.input_tokens += usage.input_tokens
            self._run_usage.output_tokens += usage.output_tokens
            self._run_usage.cache_read_tokens += usage.cache_read_tokens
            self._run_usage.cache_write_tokens += usage.cache_write_tokens

    async def run(
        self,
        query: str,
        images: list[ImageContent] | None = None,
        cancel_event: asyncio.Event | None = None,
        steer_event: asyncio.Event | None = None,
    ) -> AsyncIterator[Event]:
        self._run_usage = Usage()

        if images:
            if any(image.display_name for image in images):
                user_content = []
                image_index = 0
                cursor = 0
                for match in re.finditer(r"\[Image #\d+ [^\]\n]+\]", query):
                    if match.start() > cursor:
                        user_content.append(TextContent(text=query[cursor : match.start()]))
                    if image_index < len(images):
                        user_content.append(images[image_index])
                        image_index += 1
                    cursor = match.end()
                if cursor < len(query):
                    user_content.append(TextContent(text=query[cursor:]))
                user_content.extend(images[image_index:])
            else:
                user_content = [TextContent(text=query), *images]
            user_message = UserMessage(content=user_content)
        else:
            user_message = UserMessage(content=query)

        self.session.append_message(user_message)

        yield AgentStartEvent()

        turn = 0
        stop_reason = StopReason.STOP
        was_interrupted = False

        system_prompt = self._system_prompt

        detector = LoopDetector(
            nudge_repetitions=kon_config.agent.loop_nudge_repetitions,
            stop_repetitions=kon_config.agent.loop_stop_repetitions,
        )
        overflow_retried = False

        try:
            max_turns = kon_config.agent.max_turns
            while turn < max_turns:
                if cancel_event and cancel_event.is_set():
                    was_interrupted = True
                    stop_reason = StopReason.INTERRUPTED
                    yield InterruptedEvent(message="Interrupted by user")
                    break

                if steer_event and steer_event.is_set():
                    stop_reason = StopReason.STEER
                    break

                # Vision compaction: keep the number of images the provider
                # sees under [vision].max_images. Runs BEFORE the request so
                # a window that crossed the image cap mid-turn (multi-image
                # tool results, pasted attachments, a resumed session) is
                # redacted before it can 400. Unlike text compaction this is
                # synchronous and LLM-free — placeholders, not summaries.
                vision_event = self._check_vision_compaction()
                if vision_event is not None:
                    yield vision_event

                # Tool call compaction: keep the live tool-result text the
                # provider replays under [tool_compaction].max_chars. Also
                # synchronous and LLM-free — loud pointers, not summaries.
                tool_event = self._check_tool_compaction()
                if tool_event is not None:
                    yield tool_event

                turn += 1
                yield TurnStartEvent(turn=turn)

                messages = self.session.messages
                tool_results: list[ToolResultMessage] = []
                last_assistant: AssistantMessage | None = None
                turn_error_text = ""
                async for event in run_single_turn(
                    provider=self.provider,
                    messages=messages,
                    tools=self.tools,
                    system_prompt=system_prompt,
                    turn=turn,
                    cancel_event=cancel_event,
                ):
                    yield event

                    if isinstance(event, ErrorEvent):
                        turn_error_text = event.error or ""
                    if isinstance(event, TurnEndEvent):
                        if event.assistant_message:
                            self._add_usage(event.assistant_message.usage)
                            self.session.append_message(event.assistant_message)
                            last_assistant = event.assistant_message
                        tool_results = event.tool_results
                        stop_reason = event.stop_reason
                        for result in tool_results:
                            self.session.append_message(result)
                    elif isinstance(event, InterruptedEvent):
                        was_interrupted = True

                if was_interrupted or stop_reason == StopReason.INTERRUPTED:
                    stop_reason = StopReason.INTERRUPTED
                    break

                if steer_event and steer_event.is_set():
                    stop_reason = StopReason.STEER
                    break

                # Emergency overflow recovery: the request itself outgrew the
                # window (over-length 400). Historically this ended the run
                # — and because the session kept its size, every restart
                # 400'd again: a permanent wedge (the deployed-agent failure mode).
                # Durable response: compact now (retry ladder, segment-
                # bounded) and retry the turn once with the shrunk context.
                if (
                    stop_reason == StopReason.ERROR
                    and not overflow_retried
                    and kon_config.compaction.emergency_overflow_retry
                    and is_overlength_error(turn_error_text)
                ):
                    overflow_retried = True
                    yield CompactionStartEvent()
                    landed = False
                    async for compaction_event in self._do_compaction(
                        tokens_before=self._estimated_context_tokens(),
                        system_prompt=system_prompt,
                        cancel_event=cancel_event,
                        reason="emergency",
                    ):
                        yield compaction_event
                        if (
                            isinstance(compaction_event, CompactionEndEvent)
                            and not compaction_event.aborted
                        ):
                            landed = True
                    if landed:
                        detector.reset()
                        continue  # retry the turn on the compacted context
                    # The ladder still failed to land a boundary (cancelled,
                    # or stub_fallback disabled): fall through to the error
                    # end — nothing was mutated, nothing was lost.
                    break

                # Loop detection: fingerprint the turn's tool calls and check
                # for a streak of identical calls. A nudge injects a synthetic
                # user message and lets the run continue; a stop ends it with
                # StopReason.LOOP instead of burning the remaining max_turns.
                if stop_reason == StopReason.TOOL_USE and last_assistant is not None:
                    tool_calls = [c for c in last_assistant.content if isinstance(c, ToolCall)]
                    decision = detector.observe(tool_calls)
                    if decision.action is LoopAction.STOP:
                        yield LoopDetectedEvent(
                            tool_name=decision.tool_name,
                            repetitions=decision.repetitions,
                            stopped=True,
                        )
                        stop_reason = StopReason.LOOP
                        break
                    if decision.action is LoopAction.NUDGE:
                        nudge_text = kon_config.agent.loop_nudge_prompt.strip()
                        if not nudge_text:
                            nudge_text = DEFAULT_LOOP_NUDGE_PROMPT
                        self.session.append_message(
                            UserMessage(
                                content=nudge_text.format(
                                    tool=decision.tool_name, count=decision.repetitions
                                )
                            )
                        )
                        yield LoopDetectedEvent(
                            tool_name=decision.tool_name,
                            repetitions=decision.repetitions,
                            stopped=False,
                        )

                cooldown = kon_config.agent.turn_cooldown_seconds
                if cooldown > 0 and await sleep_or_cancel(cooldown, cancel_event):
                    stop_reason = StopReason.INTERRUPTED
                    yield InterruptedEvent(message="Interrupted by user")
                    break

                # Check for context overflow after each turn.
                # We iterate events instead of awaiting a single compaction result so
                # CompactionStartEvent can be forwarded immediately and the UI can
                # render a "compacting" state while summary generation is running.
                did_compact = False
                async for compaction_event in self._check_compaction(
                    stop_reason, system_prompt, cancel_event
                ):
                    yield compaction_event
                    if isinstance(compaction_event, CompactionEndEvent):
                        did_compact = True
                if did_compact:
                    if kon_config.compaction.on_overflow == "pause":
                        break
                    # The context was just replaced by a summary; any streak
                    # the detector was tracking no longer means anything.
                    detector.reset()
                    # Continue mode: synthetic user message was injected, continue loop
                    continue

                if stop_reason != StopReason.TOOL_USE:
                    break

            if turn >= max_turns and not was_interrupted and stop_reason == StopReason.TOOL_USE:
                stop_reason = StopReason.LENGTH

        except Exception as e:  # intentionally broad — top-level boundary; crash = broken TUI
            yield ErrorEvent(error=format_error(e))
            stop_reason = StopReason.ERROR

        yield AgentEndEvent(stop_reason=stop_reason, total_turns=turn, total_usage=self._run_usage)

    def _check_vision_compaction(self) -> VisionCompactedEvent | None:
        """Redact old images when the window exceeds ``[vision].max_images``.

        Only runs pre-request when ``[vision].trigger = "request"`` (the
        default, and the pre-400 guard for provider image caps). The
        "later" / "warning" triggers defer redaction to cache-aware
        moments — see ``_check_compaction`` and the LATER pulse — unless
        the fleet vision ban is on: ``[vision] images = false`` redacts
        EVERY image in the window here regardless of trigger, so the
        request surface carries no base64 while the ban is on.

        Counting runs on the effective view (``session.messages`` — images
        already redacted by earlier markers don't count), so the trigger has
        hysteresis: after a compaction the window rebuilds from ``keep_last``
        images instead of re-firing on every new image.
        """
        banned = not kon_config.vision.images
        limit = kon_config.vision.max_images
        if banned:
            limit = 0  # ban: every image leaves the window
        elif limit <= 0 or kon_config.vision.trigger != "request":
            return None

        from .core.vision import count_images

        if count_images(self.session.messages) <= limit:
            return None

        result = self.session.compact_vision(
            keep_last=0 if banned else kon_config.vision.keep_last,
            limit=limit,
            reason="ban" if banned else "auto",
        )
        if not result.fired:
            return None
        self._report_redaction_savings(estimate_redaction_tokens(0, result.redacted))
        return VisionCompactedEvent(
            redacted=result.redacted, kept=result.kept, limit=limit, reason="auto"
        )

    def _check_tool_compaction(self) -> ToolCompactedEvent | None:
        """Redact old tool results when the window exceeds ``[tool_compaction].max_chars``.

        Only runs pre-request when ``[tool_compaction].trigger = "request"``
        (the default). The "later" / "warning" triggers defer redaction to
        cache-aware moments — see ``_check_compaction`` and the LATER pulse —
        because every redaction invalidates the provider's server prompt
        cache from the first redacted entry on.

        Counting runs on the effective view (``session.messages`` — results
        already redacted by earlier markers don't count), so the trigger has
        hysteresis: after a compaction the window rebuilds from ``keep_last``
        live results instead of re-firing on every new tool result.
        """
        limit = kon_config.tool_compaction.max_chars
        if limit <= 0 or kon_config.tool_compaction.trigger != "request":
            return None

        from .core.tool_compaction import count_tool_chars

        if count_tool_chars(self.session.messages) <= limit:
            return None

        result = self.session.compact_tools(
            keep_last=kon_config.tool_compaction.keep_last,
            min_chars=kon_config.tool_compaction.min_chars,
            limit=limit,
            reason="auto",
        )
        if not result.fired:
            return None
        self._report_redaction_savings(estimate_redaction_tokens(result.chars_redacted, 0))
        return ToolCompactedEvent(
            redacted=result.redacted,
            kept=result.kept,
            limit=limit,
            chars_redacted=result.chars_redacted,
            reason="auto",
        )

    def _run_warning_compactions(
        self,
    ) -> tuple[list[ToolCompactedEvent | VisionCompactedEvent], int]:
        """Automatic tool/vision compaction at the context warning threshold.

        "Automatically trigger tool/vision compaction at the 80% warning":
        when the fill crosses ``compaction.warning_threshold_percent``, both
        compactions fire (down to their ``keep_last``) before the synthetic
        warning is considered. This is the one in-operation moment where a
        rewrite is cache-justified — the alternatives (a warning turn spent
        on nothing, or full compaction) both cost more. Runs regardless of
        the ``trigger`` scheduling setting; a no-op when neither compaction
        is configured (both limits 0). Returns the events to emit and the
        estimated context-token savings.
        """
        events: list[ToolCompactedEvent | VisionCompactedEvent] = []
        savings = 0

        tc = kon_config.tool_compaction
        if tc.max_chars > 0:
            result = self.session.compact_tools(
                keep_last=tc.keep_last,
                min_chars=tc.min_chars,
                limit=tc.max_chars,
                reason="warning",
            )
            if result.fired:
                savings += estimate_redaction_tokens(result.chars_redacted, 0)
                self._report_redaction_savings(estimate_redaction_tokens(result.chars_redacted, 0))
                events.append(
                    ToolCompactedEvent(
                        redacted=result.redacted,
                        kept=result.kept,
                        limit=tc.max_chars,
                        chars_redacted=result.chars_redacted,
                        reason="warning",
                    )
                )

        vc = kon_config.vision
        if vc.max_images > 0 or not vc.images:
            # Ban: keep_last=0 redacts every image regardless of configured
            # budget — the warning path must not leave base64 in the window.
            result = self.session.compact_vision(
                keep_last=0 if not vc.images else vc.keep_last,
                limit=vc.max_images,
                reason="ban" if not vc.images else "warning",
            )
            if result.fired:
                freed = estimate_redaction_tokens(0, result.redacted)
                savings += freed
                self._report_redaction_savings(freed)
                events.append(
                    VisionCompactedEvent(
                        redacted=result.redacted,
                        kept=result.kept,
                        limit=vc.max_images,
                        reason="warning",
                    )
                )

        return events, savings

    async def _check_compaction(
        self, stop_reason: StopReason, system_prompt: str, cancel_event: asyncio.Event | None
    ) -> AsyncIterator[
        CompactionStartEvent
        | CompactionEndEvent
        | CompactionWarningEvent
        | ToolCompactedEvent
        | VisionCompactedEvent
    ]:
        if stop_reason == StopReason.ERROR:
            return

        # Get the latest assistant message that has usage.
        # The most recent assistant entry can be interrupted/error and have no usage.
        last_usage: Usage | None = None
        for entry in reversed(self.session.active_entries):
            if isinstance(entry, MessageEntry) and isinstance(entry.message, AssistantMessage):
                usage = entry.message.usage
                if usage is None:
                    continue
                last_usage = usage
                break

        if last_usage is None:
            return

        context_window = self.config.context_window or kon_config.agent.default_context_window
        max_output = self.config.max_output_tokens or self.provider.config.max_tokens or 0
        buffer_tokens = kon_config.compaction.buffer_tokens

        overflow = is_overflow(last_usage, context_window, max_output, buffer_tokens)

        # Pre-compaction warning: emit once per overflow cycle, before the
        # real compaction fires. Gives the agent one turn to flush state to
        # external memory before raw turns are summarised away.
        if not overflow:
            warning_pct = kon_config.compaction.warning_threshold_percent
            if warning_pct > 0 and not self._warning_fired_for_cycle:
                reserved = min(buffer_tokens, max_output)
                usable = max(1, context_window - reserved)
                current = (
                    last_usage.input_tokens
                    + last_usage.output_tokens
                    + last_usage.cache_read_tokens
                    + last_usage.cache_write_tokens
                )
                if current >= usable * (warning_pct / 100.0):
                    # Automatic tool/vision compaction at the warning: if the
                    # redaction drops the fill back below the threshold, the
                    # synthetic warning is NOT sent — the pressure was
                    # relieved without spending a turn on it.
                    compaction_events, savings = self._run_warning_compactions()
                    for event in compaction_events:
                        yield event
                    suppressed_warning = savings > 0 and (
                        max(0, current - savings) < usable * (warning_pct / 100.0)
                    )
                    if not suppressed_warning:
                        from .context.system import KEY_COMPACTION_WARNING, system_prose

                        prompt_text = system_prose(
                            KEY_COMPACTION_WARNING,
                            kon_config.compaction.warning_prompt.strip(),
                            self._cwd,
                        ).strip()
                        if not prompt_text:
                            prompt_text = default_warning_prompt(
                                kon_config.compaction.recovery_filename,
                                kon_config.compaction.on_overflow,
                            )
                        self.session.append_message(UserMessage(content=prompt_text))
                        self._warning_fired_for_cycle = True
                        yield CompactionWarningEvent(
                            usage_percent=round((current / usable) * 100.0, 1)
                        )
            return

        if cancel_event and cancel_event.is_set():
            return

        tokens_before = (
            last_usage.input_tokens
            + last_usage.output_tokens
            + last_usage.cache_read_tokens
            + last_usage.cache_write_tokens
        )

        # Compactionless mode (Continuation Recovery): on_overflow = "rotate"
        # archives the segment with NO LLM summary and steers the agent back
        # with a recovery message instead — the same compaction without
        # compaction, for agents whose window is too big to summarise
        # cheaply (or whose delegate is dead alongside the provider).
        if kon_config.compaction.on_overflow == "rotate":
            # Yield start event immediately so UI can show status
            yield CompactionStartEvent()
            try:
                # Nothing before is "kept" — the segment is archived whole.
                self.session.append_compaction(
                    summary=ROTATION_STUB_SUMMARY,
                    first_kept_entry_id=self.session.leaf_id or "",
                    tokens_before=tokens_before,
                    details={"manual": False, "reason": "rotate"},
                )
                # Rotation happened: allow the next overflow cycle a fresh warning
                self._warning_fired_for_cycle = False

                # Layer B (PRD-002): re-evaluate settings from config.toml
                # while safely between turns, before the recovery message
                # runs on the (possibly swapped) provider.
                if self.boundary_hook is not None:
                    with contextlib.suppress(Exception):
                        self.boundary_hook()

                # The recovery briefing replaces the delegate summary:
                # recovery file read-back + identity file + identity
                # trajectory (last N prose messages — the a transcript tap
                # snapshot, built in).
                self.session.append_message(
                    build_recovery_user_message(
                        recovery_filename=kon_config.compaction.recovery_filename,
                        recovery_prose=kon_config.compaction.recovery_prose,
                        recovery_prompt=self._recovery_prompt(),
                        messages=self.session.all_messages,
                    )
                )
                yield CompactionEndEvent(tokens_before=tokens_before)
            except Exception as e:
                yield CompactionEndEvent(
                    tokens_before=tokens_before, aborted=True, reason=format_error(e)
                )
            return

        async for event in self._do_compaction(
            tokens_before=tokens_before,
            system_prompt=system_prompt,
            cancel_event=cancel_event,
            reason="overflow",
        ):
            yield event

    def _estimated_context_tokens(self) -> int:
        """Calibrated estimate of the live context when no usage report exists.

        Emergency path: the over-length request never returned usage, so the
        boundary's ``tokens_before`` is a calibrated estimate of the live
        view — the best measured number available without a provider round
        trip.
        """
        live_est = estimate_tokens(self.session.messages)
        ratio = self._summary_calibration()
        return int(live_est * ratio) if ratio > 1.0 else max(1, live_est * 2)

    def _summary_calibration(self) -> float:
        """Provider-reported tokens vs estimator on the same live view.

        Measure, don't guess: the last real request's token count divided by
        the chars/4 estimate of the view that produced it. Applied to segment
        estimates so hot tokenizers (GLM on code/CJK) can't slip a request
        past the cap gate the way the deployment's 900K-estimate/1043871-real did.
        """
        usage = self._last_usage()
        if usage is None:
            return 1.0
        total = (
            usage.input_tokens
            + usage.output_tokens
            + usage.cache_read_tokens
            + usage.cache_write_tokens
        )
        view = estimate_tokens(self.session.messages)
        return calibration_ratio(total, view)

    def _last_usage(self) -> Usage | None:
        for entry in reversed(self.session.active_entries):
            if isinstance(entry, MessageEntry) and isinstance(entry.message, AssistantMessage):
                usage = entry.message.usage
                if usage is None:
                    continue
                return usage
        return None

    def summariser_limits(self) -> tuple[int | None, int | None]:
        """(context_window, max_output_tokens) the summarisation request must satisfy.

        Sizing follows the summariser, not the main model (the
        smoking gun behind ): when a compaction delegate is
        configured, the request runs on the DELEGATE, so the delegate's own
        arithmetic is what 400s — DeepInfra's DeepSeek counts input+output
        against a combined 1,048,576 cap even though the main model's window
        is also 1M-class. Resolution order: ``[compaction].context_window`` /
        ``.max_output_tokens`` operator pins, the LLM parameter manifest
        (``kon.llm.manifest``: catalog + host dialects) resolved for the
        provider that will actually serve the request, then the main model's
        configured window / provider max_tokens (the historic fallback).
        """
        summary_provider = self._compaction_provider or self.provider
        params = resolve_model_params(summary_provider.config.model if summary_provider else None)
        window_pin = kon_config.compaction.context_window
        output_pin = kon_config.compaction.max_output_tokens
        window = (
            window_pin
            or (params.effective_window if params else None)
            or self.config.context_window
            or kon_config.agent.default_context_window
        )
        max_output = (
            output_pin
            or (params.max_output_tokens if params else None)
            or (self.provider.config.max_tokens if self.provider else 0)
            or 0
        )
        return window, max_output or None

    def summariser_identity(self) -> tuple[str, str]:
        """(model, base_url) of the provider that will serve summarisation."""
        summary_provider = self._compaction_provider or self.provider
        if summary_provider is None:
            return "", ""
        return summary_provider.config.model, summary_provider.config.base_url or ""

    async def _do_compaction(
        self,
        *,
        tokens_before: int,
        system_prompt: str,
        cancel_event: asyncio.Event | None,
        reason: str,
    ) -> AsyncIterator[CompactionStartEvent | CompactionEndEvent]:
        """Land a compaction boundary via the durable retry ladder.

        Shared by the post-turn overflow path and the emergency over-length
        recovery. The summarisation source is the POST-BOUNDARY SEGMENT
        (``session.segment_messages``) — never the stitched monolith — with
        the previous briefing threaded through as text. Failure is rejected
        as a mutation: the ladder ends at a deterministic stub boundary, so
        the window always shrinks and only user cancellation aborts.
        """
        # Yield start event immediately so UI can show status
        yield CompactionStartEvent()

        try:
            calibration = self._summary_calibration()
            segment = self.session.segment_messages
            previous = self.session.last_summary
            tool_cap = (
                kon_config.compaction.summary_tool_result_chars
                if kon_config.compaction.summary_tool_result_chars > 0
                else DEFAULT_TOOL_RESULT_CHAR_CAP
            )
            # Sizing follows the SUMMARISER (delegate manifest), not the main
            # model — the request runs on the delegate, so the delegate's
            # arithmetic is what 400s (the deployment's combined-budget
            # 400 is the reference case).
            context_window, provider_max_tokens = self.summariser_limits()

            # Route through the compaction delegate if configured; the ladder
            # handles everything else (cap gate, chunking, stub fallback).
            summary_provider = self._compaction_provider or self.provider
            summariser_model, summariser_base_url = self.summariser_identity()
            outcome: SummaryOutcome = await build_summary(
                segment,
                summary_provider,
                system_prompt=system_prompt,
                cancel_event=cancel_event,
                token_cap=kon_config.compaction.summary_input_token_cap,
                prompt=self._summary_prompt(auto=True) or None,
                previous_summary=previous,
                tool_result_char_cap=tool_cap,
                calibration=calibration,
                context_window=context_window,
                provider_max_tokens=provider_max_tokens,
                stub_fallback=kon_config.compaction.stub_fallback,
                summariser_model=summariser_model,
                summariser_base_url=summariser_base_url,
            )

            # Everything before is summarized, nothing "kept"
            first_kept_id = self.session.leaf_id or ""

            details: dict[str, object] = {
                "manual": False,
                "reason": reason,
                "summary": outcome.to_meta(),
            }

            self.session.append_compaction(
                summary=outcome.text,
                first_kept_entry_id=first_kept_id,
                tokens_before=tokens_before,
                details=details,
            )
            # Compaction happened: allow the next overflow cycle to fire a fresh warning
            self._warning_fired_for_cycle = False

            # Layer B (PRD-002): settings re-evaluation while we are safely
            # between turns — before the synthetic continue message runs on
            # the (possibly swapped) provider.
            if self.boundary_hook is not None:
                # The boundary itself (summary + rotation) has already landed;
                # re-evaluation is best-effort and must never take the run down.
                with contextlib.suppress(Exception):
                    self.boundary_hook()

            # In continue mode, inject synthetic continue message
            if kon_config.compaction.on_overflow == "continue":
                from .context.system import KEY_COMPACTION_CONTINUE, system_prose

                continue_text = system_prose(
                    KEY_COMPACTION_CONTINUE,
                    kon_config.compaction.continue_prompt.strip(),
                    self._cwd,
                ).strip()
                if not continue_text:
                    continue_text = _DEFAULT_CONTINUE_PROMPT
                continue_msg = UserMessage(content=continue_text)
                self.session.append_message(continue_msg)

            yield CompactionEndEvent(tokens_before=tokens_before)

        except OperationCancelledError:
            yield CompactionEndEvent(tokens_before=tokens_before, aborted=True, reason="cancelled")
        except Exception as e:
            # Only reachable with stub_fallback disabled (or a persistence
            # failure): nothing was mutated — report and let the caller
            # decide (historic abort semantics).
            yield CompactionEndEvent(
                tokens_before=tokens_before, aborted=True, reason=format_error(e)
            )


_DEFAULT_CONTINUE_PROMPT = (
    "Continue if you have next steps, or stop and ask for clarification if you"
    " are unsure how to proceed. If there is nothing to do don't add a large"
    " preamble, just summarise everything so far in 2-3 lines and be done."
)

# The pre-boundary warning default lives in core.recovery (it now adapts to
# the Continuation Recovery config: recovery_filename flush prompt, rotate
# mode, or the generic external-memory text above).
