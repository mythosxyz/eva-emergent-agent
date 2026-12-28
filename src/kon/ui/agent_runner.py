"""Drives agent runs: forwards agent events to the chat UI and handles ! / !! shell
commands typed at the prompt."""

from __future__ import annotations

import asyncio
import json
import re
from collections import deque
from typing import TYPE_CHECKING, Any

from kon import config

from ..core.types import ImageContent, StopReason, ToolResultMessage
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
    ToolArgsDeltaEvent,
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
from ..notify import NotificationEvent, notify
from ..permissions import ApprovalResponse
from ..runtime import ConversationRuntime
from ..tools import get_tool
from ..tools.bash import BashParams, BashTool
from .chat import ChatLog
from .queue_ui import QueuedPrompt, _unpack_queue_item
from .widgets import InfoBar, StatusLine, format_path

_NOTIFY_EVENTS = (AgentEndEvent, ToolApprovalEvent)

_TOOL_PREVIEW_TRIM_LEN = 64
_TOOL_PREVIEW_UPDATE_EVERY = 4

# String values of these argument keys identify what the call targets (file,
# command, URL...). Preferred over "first value wins" so the header names the
# target even when the model orders big content fields first.
_IDENTITY_ARG_KEYS = frozenset({"path", "file_path", "command", "url", "query", "pattern"})

# One complete "key": "value" pair inside (possibly still-streaming) JSON tool
# arguments. Requires a closed value string, so half-streamed values never match.
_PARTIAL_ARG_PAIR_RE = re.compile(r'"((?:[^"\\]|\\.)*)"\s*:\s*"((?:[^"\\]|\\.)*)"')


def _preview_from_partial_args(partial_args: str) -> str | None:
    """Live header text for a tool call whose JSON arguments are still streaming.

    Long tool calls (a 250-line write) stream arguments for tens of seconds
    before ToolEndEvent lands; this distils the partial JSON into what the
    finished header will say — the identifying value (path/command/...) once
    its string has fully arrived, plus streamed line progress. Returns None
    while nothing usable has arrived.
    """
    pairs = _PARTIAL_ARG_PAIR_RE.findall(partial_args)
    if not pairs:
        return None
    identity_pair = next(((k, v) for k, v in pairs if k.lower() in _IDENTITY_ARG_KEYS), None)
    key, raw_value = identity_pair if identity_pair is not None else pairs[0]
    try:
        value = json.loads(f'"{raw_value}"').strip()
    except ValueError:
        return None
    if not value:
        return None
    if key.lower() in ("path", "file_path"):
        value = format_path(value)
    preview = next((line.strip() for line in value.split("\n") if line.strip()), "…")
    if len(preview) > _TOOL_PREVIEW_TRIM_LEN:
        preview = preview[: _TOOL_PREVIEW_TRIM_LEN - 1] + "…"
    # Newlines inside streamed JSON strings arrive as \n escapes, so the raw
    # count tracks how much content has streamed (write/edit bodies).
    lines = partial_args.count("\\n")
    if lines > 1:
        preview = f"{preview} · {lines} lines"
    return preview


def _compaction_reason_label(reason: str, auto_label: str, manual_label: str) -> str:
    """Human label for a tool/vision compaction's trigger reason."""
    match reason:
        case "auto":
            return auto_label
        case "warning":
            return f"{auto_label} (context warning)"
        case "later":
            return f"later-pulse {auto_label}"
        case _:
            return manual_label


class AgentRunnerMixin:
    _is_running: bool
    _cancel_event: asyncio.Event | None
    _steer_event: asyncio.Event | None
    _interrupt_requested: bool
    _abort_shown: bool
    _ipc_interrupt_notice: str | None
    _current_block_type: str | None
    _tool_args_buffers: dict[str, str]
    _tool_args_preview_counts: dict[str, int]
    _tool_args_previews: dict[str, str]
    _stream_started: bool
    _hide_thinking: bool
    _approval_future: asyncio.Future[ApprovalResponse] | None
    _approval_tool_id: str | None
    _approval_selection: ApprovalResponse
    _pending_session_switch_id: str | None
    _shell_tool_counter: int
    _pending_queue: deque[QueuedPrompt]
    _steer_queue: deque[QueuedPrompt]
    _runtime: ConversationRuntime

    if TYPE_CHECKING:
        app: Any
        query_one: Any
        run_worker: Any

        def _update_queue_display(self) -> None: ...
        def _clear_approval_state(self) -> None: ...
        def _show_pending_update_notice_if_idle(self) -> None: ...
        def _publish_ipc_agent_event(self, event: object) -> None: ...
        def _publish_ipc_state_event(self) -> None: ...
        def _format_tool_result_text(
            self, message: ToolResultMessage
        ) -> tuple[str, str | None]: ...
        async def _load_session_by_id(self, session_id: str) -> None: ...

    def _should_notify_for_event(self, event: object) -> bool:
        return self._notification_event_type(event) is not None

    def _notification_event_type(self, event: object) -> NotificationEvent | None:
        if not config.notifications.enabled:
            return None
        if not isinstance(event, _NOTIFY_EVENTS):
            return None
        if isinstance(event, AgentEndEvent):
            if event.stop_reason == StopReason.INTERRUPTED:
                return None
            if event.stop_reason == StopReason.ERROR:
                return "error"
            if event.stop_reason == StopReason.LOOP:
                return "error"
            return "completion"
        if isinstance(event, ToolApprovalEvent):
            return "permission"
        return None

    async def _run_agent(self, prompt: str, images: list[ImageContent] | None = None) -> None:
        chat = self.query_one("#chat-log", ChatLog)
        status = self.query_one("#status-line", StatusLine)
        info_bar = self.query_one("#info-bar", InfoBar)

        agent = self._runtime.prepare_for_run()
        if agent is None:
            chat.add_info_message("Agent not initialized")
            status.set_status("idle")
            self._is_running = False
            self._show_pending_update_notice_if_idle()
            return
        current_prompt = prompt
        current_images = images

        self._publish_ipc_state_event()

        while True:
            was_interrupted = False

            self._cancel_event = asyncio.Event()
            self._steer_event = asyncio.Event()
            self._abort_shown = False
            self._current_block_type = None
            self._tool_args_buffers = {}
            self._tool_args_preview_counts = {}
            self._tool_args_previews = {}
            if self._interrupt_requested:
                self._cancel_event.set()
            # Seed the fresh steer event when a steer snuck in between runs:
            # a steer landing in the gap after the previous iteration dropped
            # its event (and before this one exists) used to find
            # _steer_event None — never set — and then rode behind the whole
            # already-dequeued prompt instead of pre-empting it at the first
            # turn boundary (the missing-event half of the wedged-steer bug;
            # agent_runner dequeues pending/steer at the boundary, so this
            # only bites when the steer arrives just after that dequeue).
            if self._steer_queue:
                self._steer_event.set()

            # Queued prompts also need a waiting state because they bypass the
            # input submission handler when their run begins.
            status.set_status("waiting")
            self._stream_started = False

            try:
                async for event in agent.run(
                    current_prompt,
                    images=current_images,
                    cancel_event=self._cancel_event,
                    steer_event=self._steer_event,
                ):
                    self._publish_ipc_agent_event(event)

                    notification_event = self._notification_event_type(event)
                    if notification_event:
                        notify(notification_event)

                    if await self._render_agent_event(event, chat, status, info_bar):
                        was_interrupted = True

            except Exception as e:
                chat.add_info_message(str(e), error=True)

            if was_interrupted and not self._abort_shown:
                chat.add_aborted_message(self._ipc_interrupt_notice or "Interrupted by user")
                self._abort_shown = True
                self._ipc_interrupt_notice = None

            self._interrupt_requested = False
            self._cancel_event = None
            self._steer_event = None
            self._clear_approval_state()
            status.set_status("idle")

            if was_interrupted:
                self._pending_queue.clear()
                self._steer_queue.clear()
                self._update_queue_display()
                break

            queued = self._dequeue_next_prompt()
            if queued is None:
                break
            next_display, next_query, next_images = queued
            chat.add_user_message(next_display)
            current_prompt = next_query
            current_images = next_images

        # A late interrupt can land after the final event was rendered (race
        # at the very end of a run); never leak the notice into the next run.
        self._ipc_interrupt_notice = None
        self._is_running = False
        self._publish_ipc_state_event()

        if self._pending_session_switch_id:
            session_id = self._pending_session_switch_id
            self._pending_session_switch_id = None
            self.run_worker(self._load_session_by_id(session_id), exclusive=True)

        self._show_pending_update_notice_if_idle()

    def _dequeue_next_prompt(self) -> tuple[str, str, list[ImageContent]] | None:
        # Steer messages take priority — drain steer queue first
        if self._steer_queue:
            queued = self._steer_queue.popleft()
        elif self._pending_queue:
            queued = self._pending_queue.popleft()
        else:
            return None
        self._update_queue_display()
        return _unpack_queue_item(queued)

    def _promote_to_working(self, status: StatusLine) -> None:
        """Switch from 'waiting' to 'working' once the model starts streaming."""
        if self._stream_started:
            return
        self._stream_started = True
        status.set_status("working")

    async def _render_agent_event(
        self, event: object, chat: ChatLog, status: StatusLine, info_bar: InfoBar
    ) -> bool:
        """Render one agent event into the UI. Returns True if it signals interruption."""
        was_interrupted = False

        match event:
            case AgentStartEvent():
                pass

            case TurnStartEvent():
                pass

            case ThinkingStartEvent():
                if self._current_block_type != "thinking":
                    if self._current_block_type:
                        chat.end_block()
                    block = chat.start_thinking()
                    if self._hide_thinking:
                        block.add_class("-hidden")
                    self._current_block_type = "thinking"

            case ThinkingDeltaEvent(delta=d):
                self._promote_to_working(status)
                await chat.append_to_current(d)

            case ThinkingEndEvent():
                pass

            case TextStartEvent():
                if self._current_block_type != "content":
                    if self._current_block_type:
                        chat.end_block()
                    chat.start_content()
                    self._current_block_type = "content"

            case TextDeltaEvent(delta=d):
                self._promote_to_working(status)
                await chat.append_to_current(d)

            case TextEndEvent():
                pass

            case ToolStartEvent(tool_call_id=id, tool_name=name):
                self._promote_to_working(status)
                if self._current_block_type:
                    chat.end_block()
                tool = get_tool(name)
                icon = tool.tool_icon if tool else "→"
                chat.start_tool(name, id, "", icon=icon)
                self._current_block_type = "tool_call"
                status.increment_tool_calls()
                status.set_streaming_tokens(0)  # Reset token count for new tool

            case ToolArgsDeltaEvent(tool_call_id=id, delta=d):
                buffer = self._tool_args_buffers.get(id, "") + d
                self._tool_args_buffers[id] = buffer
                count = self._tool_args_preview_counts.get(id, 0) + 1
                self._tool_args_preview_counts[id] = count
                # Until the first usable preview lands, try every delta (the
                # target path usually completes within the first few); after
                # that refresh on a fixed cadence to keep fast streams cheap.
                if id not in self._tool_args_previews or count % _TOOL_PREVIEW_UPDATE_EVERY == 0:
                    preview = _preview_from_partial_args(buffer)
                    if preview:
                        self._tool_args_previews[id] = preview
                        chat.update_tool_stream_preview(id, preview)

            case ToolArgsTokenUpdateEvent(token_count=tc):
                status.set_streaming_tokens(tc)

            case ToolEndEvent(tool_call_id=id, display=display):
                self._tool_args_buffers.pop(id, None)
                self._tool_args_preview_counts.pop(id, None)
                self._tool_args_previews.pop(id, None)
                chat.update_tool_call_msg(id, display)

            case ToolApprovalEvent(tool_call_id=id, tool_name=name, display=disp, future=f):
                self.app.bell()
                self._approval_selection = ApprovalResponse.APPROVE
                chat.show_tool_approval(
                    id, preview=disp or None, selected=self._approval_selection
                )
                self._approval_future = f
                self._approval_tool_id = id

            case ToolResultEvent(tool_call_id=id, result=r, file_changes=fc):
                self._approval_future = None
                self._approval_tool_id = None
                if r:
                    markup = True
                    ui_summary = r.ui_summary
                    ui_details = r.ui_details
                    ui_details_full = r.ui_details_full
                    if ui_summary is None and ui_details is None and r.content:
                        ui_details, ui_details_full = self._format_tool_result_text(r)
                    success = not r.is_error
                    chat.set_tool_result(
                        id,
                        ui_summary,
                        ui_details,
                        success,
                        markup=markup,
                        ui_details_full=ui_details_full,
                    )
                if fc:
                    info_bar.update_file_changes(fc.path, fc.added, fc.removed)

            case TurnEndEvent():
                if event.assistant_message and event.assistant_message.usage:
                    usage = event.assistant_message.usage
                    info_bar.update_tokens(
                        usage.input_tokens,
                        usage.output_tokens,
                        usage.cache_read_tokens,
                        usage.cache_write_tokens,
                    )

            case InterruptedEvent():
                was_interrupted = True
                if self._current_block_type:
                    chat.end_block()
                    self._current_block_type = None

            case LoopDetectedEvent(tool_name=name, repetitions=reps, stopped=stopped):
                if self._current_block_type:
                    chat.end_block()
                    self._current_block_type = None
                if stopped:
                    chat.add_info_message(
                        f"Loop detected: '{name}' called {reps}x in a row with identical "
                        "arguments — agent stopped (see agent.loop_stop_repetitions)",
                        error=True,
                    )
                else:
                    chat.add_info_message(
                        f"Possible loop: '{name}' repeated {reps}x - "
                        "agent nudged to change approach",
                        warning=True,
                    )

            case CompactionStartEvent():
                if self._current_block_type:
                    chat.end_block()
                    self._current_block_type = None
                chat.show_spinner_status("Auto-compacting...")

            case CompactionEndEvent(tokens_before=tb, aborted=ab, reason=why):
                if ab:
                    msg = "Compaction failed"
                    if why:
                        msg += f": {why}"
                    chat.show_status(msg)
                else:
                    chat.add_compaction_message(tb)

            case CompactionWarningEvent(usage_percent=pct):
                chat.add_info_message(
                    f"⚠ Context at {pct}% — compaction soon; flush external memory if needed",
                    warning=True,
                )

            case VisionCompactedEvent(redacted=n, kept=k, reason=why):
                label = _compaction_reason_label(why, "vision compaction", "/compactvision")
                chat.add_info_message(
                    f"🖼 {label}: {n} image{'s' if n != 1 else ''} redacted from context, "
                    f"{k} kept (redacted images can be re-read with the read tool)"
                )

            case ToolCompactedEvent(redacted=n, kept=k, chars_redacted=c, reason=why):
                label = _compaction_reason_label(why, "tool compaction", "/compacttools")
                chat.add_info_message(
                    f"🔧 {label}: {n} tool result{'s' if n != 1 else ''} (~{c:,} chars) "
                    f"redacted from context, {k} kept (redacted output is verbatim in the "
                    "session file — re-run a call to see it again)"
                )

            case RetryEvent(attempt=a, total_attempts=t, delay=d, error=e):
                msg = f"Request failed (attempt {a}/{t}), retrying in {d}s; Error: {e}"
                chat.add_info_message(msg, error=True)

            case ErrorEvent(error=e):
                chat.add_info_message(str(e), error=True)

            case WarningEvent(warning=w):
                chat.add_info_message(str(w), warning=True)

            case AgentEndEvent(stop_reason=reason):
                if reason == StopReason.INTERRUPTED:
                    was_interrupted = True
                if self._current_block_type:
                    chat.end_block()
                self._current_block_type = None

        return was_interrupted

    def _handle_shell_command(self, display_text: str, original_text: str) -> None:
        """Handle shell commands prefixed with ! or !!"""
        if self._is_running:
            return

        chat = self.query_one("#chat-log", ChatLog)

        # Determine if we should send output to LLM
        send_to_llm = display_text.startswith("!!")

        command_text = display_text[2:] if send_to_llm else display_text[1:]
        command_text = command_text.strip()

        if not command_text:
            return

        # Add user message showing the command
        chat.add_user_message(display_text)

        # Execute the command
        self._is_running = True
        self.run_worker(self._execute_shell_command(command_text, send_to_llm), exclusive=True)

    async def _execute_shell_command(self, command: str, send_to_llm: bool) -> None:
        """Execute a shell command and display the result"""
        chat = self.query_one("#chat-log", ChatLog)
        status = self.query_one("#status-line", StatusLine)

        try:
            # Create bash tool instance
            bash_tool = BashTool()

            # Create cancellation event for this command
            cancel_event = asyncio.Event()
            self._cancel_event = cancel_event

            # Execute the command
            status.set_status("running")
            self._publish_ipc_state_event()
            # Manual shell output should render like regular bash tool output:
            # collapsed preview with ctrl+o expansion when details are available.
            result = await bash_tool.execute(
                BashParams(command=command), cancel_event=cancel_event, inline_output=False
            )

            # Persist the command and its output so session resume and /export
            # include manual shell commands, not just agent tool calls.
            session = self._runtime.session
            if session is not None:
                prefix = "!!" if send_to_llm else "!"
                session.append_custom_message(
                    "shell_command",
                    f"{prefix}{command}",
                    details={
                        "command": command,
                        "output": result.result or "",
                        "success": result.success,
                    },
                )

            # Start tool block and route the result through ChatLog so manual
            # shell commands use the same rendering/expansion path as agent tools.
            self._shell_tool_counter += 1
            tool_id = f"shell-{self._shell_tool_counter}"
            chat.start_tool("bash", tool_id, f"$ {command}", icon="$")

            # Display the result
            if result.success:
                ui_summary = result.ui_summary
                ui_details = result.ui_details
                markup = True
                if ui_summary is None and ui_details is None:
                    ui_summary = result.result or "(no output)"
                    markup = False
            else:
                ui_summary = result.ui_summary or "Command failed"
                ui_details = result.ui_details or result.result
                markup = True

            chat.set_tool_result(
                tool_id,
                ui_summary,
                ui_details,
                result.success,
                markup=markup,
                ui_details_full=result.ui_details_full,
            )

            # If using !!, send output to LLM for follow-up unless the command was interrupted.
            if send_to_llm and result.result and not cancel_event.is_set():
                prompt = (
                    "Shell command output:\n\n```\n"
                    f"{result.result}\n```\n\nWhat would you like me to do with this?"
                )
                self._is_running = True
                await self._run_agent(prompt)
                return

        except Exception as e:
            chat.add_info_message(f"Error executing command: {e}", error=True)
        finally:
            self._is_running = False
            self._interrupt_requested = False
            self._cancel_event = None
            status.set_status("idle")
            self._publish_ipc_state_event()
