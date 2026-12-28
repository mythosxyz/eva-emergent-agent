"""Wires the IPC server into the Kon TUI app.

When IPC is enabled (either via ``ipc.enabled = true`` or auto-enabled by
``--main``), the mixin starts an :class:`IPCServer` in ``on_mount`` and stops
it on shutdown. Inbound messages are dispatched by priority:

- ``steer``  — interrupt the active run by setting ``_steer_event`` and
  appending to ``_steer_queue``
- ``pending`` — append to ``_pending_queue``; if idle, kick off a run
- ``later``   — store as one file per message in ``INBOX.d/`` (bounded
  filesystem storage). Nothing enters the context on arrival: the LATER
  pulse announces the message *count* once agent and user have been idle
  for ``later.idle_timeout_minutes``, and the agent discovers the content
  if needed. See :mod:`kon.ui.later`.

Bidirectional IPC (PRD-001):

- ``subscribe`` — switches the caller's connection into event-stream mode.
  Agent lifecycle events (see :mod:`kon.ipc.events`) plus ``agent_busy`` /
  ``agent_idle`` / ``ipc_message`` are pushed to subscribers without polling.
- ``req: true`` messages — wait for agent availability (up to ``timeout``
  seconds, default ``ipc.req_timeout_seconds``). On timeout: deliver anyway
  for ``steer`` / ``pending`` (force-steer / force-enqueue). ``later`` needs
  no wait: it stores into ``INBOX.d/`` immediately, req or not.

Context awareness + compaction control (the cliff-edge instruments):

- ``status`` — besides queue/INBOX state, reports the context snapshot:
  ``context_used`` / ``context_window`` / ``context_pct`` / ``warning_threshold_pct``
  / ``compaction_pending`` / ``session_id`` / ``model``.
- ``compact`` — drives the same code path as the TUI ``/compact`` (LLM
  boundary via the configured compaction delegate).
- ``newshard [summary]`` — the manual LLM-free boundary (TUI ``/newshard``):
  the operator's or agent's own words carried forward, no distillation.
  Both refuse — with the boundary code path's own error surfaced verbatim —
  while the agent is mid-turn or a boundary is already in flight.
- Boundary transitions are published as ``compaction_warning`` /
  ``compaction_start`` / ``compaction_complete`` events (auto and manual
  paths alike), each enriched with the context snapshot so lounge banners
  and Pulses react to the real thing instead of polling.

Interrupt (the remote ESC):

- ``interrupt`` — abort the running turn from outside the body. Raises the
  same cancel flag ESC raises; the turn exits at the next tool-call boundary
  or stream read (the flag race is independent of the stream, so a stalled
  API stream cannot block the abort). Session persisted, an audit entry
  (``ipc_interrupt`` custom message: who/when/what-was-in-flight) lands in
  the session file, subscribers get an ``ipc_interrupt`` event, and the
  agent sees ``[interrupted by <principal>]``.

Provenance ():

- ``sender`` / ``room`` wire fields (optional strings) name the caller and
  the place a message comes from. The TUI has always shown the identity
  (the ``display`` string) in the chat log; now the agent gets the receipt
  too: the delivered prompt is composed as ``[IPC from <sender|display> ·
  room <room>]`` + the raw prompt (see :mod:`kon.ipc.provenance`), the
  INBOX.d/ store carries the same header on ``later``, and ``ipc_message``
  events include ``sender``/``room`` when declared.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections import deque
from typing import TYPE_CHECKING, Any

from textual.reactive import Reactive

from ..ipc import IncomingMessage, IPCServer
from ..ipc.events import serialise_agent_event
from ..ipc.protocol import IPCClientError, Subscription
from ..ipc.provenance import compose_agent_prompt
from ..ipc.server import get_socket_path
from .queue_ui import QueuedPrompt

if TYPE_CHECKING:
    pass

_IDLE_POLL_SECONDS = 0.1

#: Agent-stream event names that describe a boundary transition. Their wire
#: payloads are enriched with the context snapshot (see
#: ``_publish_boundary_event``) and tracked for the in-flight state.
_BOUNDARY_EVENTS = frozenset({"compaction_warning", "compaction_start", "compaction_complete"})


class IPCMixin:
    _is_running: bool
    _compacting: bool
    _cwd: str
    _pending_queue: deque[QueuedPrompt]
    _steer_queue: deque[QueuedPrompt]
    _cancel_event: asyncio.Event | None
    _steer_event: asyncio.Event | None
    # Set by ESC (AgentRunnerMixin) and by IPC interrupts; the runner resets
    # it after each run. Class-level default so partial harnesses survive.
    _interrupt_requested: bool = False

    # Class-level fallbacks so partial harnesses (and apps that never call
    # _init_ipc_state) don't explode on publish paths.
    _ipc_server: IPCServer | None = None
    _ipc_server_task: asyncio.Task[None] | None = None
    # True while an auto-compaction boundary is running inside the agent loop
    # (tracked from CompactionStart/Complete events). Manual boundaries set
    # ``_compacting`` instead; both feed ``compaction_pending``.
    _boundary_in_flight: bool = False
    # Set by an IPC interrupt: the "[interrupted by <principal>]" notice the
    # agent runner renders when the aborted turn ends (instead of "Interrupted
    # by user"). Cleared once shown / at the end of the run.
    _ipc_interrupt_notice: str | None = None
    _cwd = ""

    if TYPE_CHECKING:
        app: Any
        query_one: Any
        run_worker: Any
        _run_agent: Any
        _update_queue_display: Any
        _is_running_reactive: Reactive[bool]
        _runtime: Any

        def _reset_later_budget(self) -> None: ...

    def _init_ipc_state(self) -> None:
        self._ipc_server = None
        self._ipc_server_task = None
        self._boundary_in_flight = False

    def _setup_ipc(self) -> None:
        from kon import config

        if not config.ipc.enabled:
            return

        socket_path = get_socket_path()
        self._ipc_server = IPCServer(
            self._handle_ipc_message,
            socket_path,
            mode=config.ipc.socket_mode_bits,
            group=config.ipc.socket_group.strip() or None,
            max_subscribers=config.ipc.max_subscribers,
        )

        # Run the server on a dedicated loop so it never blocks Textual's loop.
        # call_from_background bridges handler invocations back into the app.
        async def _run_server() -> None:
            assert self._ipc_server is not None
            await self._ipc_server.start()
            # Block forever — the server is cancelled on shutdown.
            await asyncio.Event().wait()

        self._ipc_server_task = asyncio.create_task(_run_server())

        # Surface socket path to the user once via the chat log.
        try:
            from .chat import ChatLog

            chat = self.query_one("#chat-log", ChatLog)
            chat.add_info_message(f"IPC socket: {socket_path}")
        except Exception:
            pass

    async def _stop_ipc(self) -> None:
        if self._ipc_server_task is not None:
            self._ipc_server_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._ipc_server_task
            self._ipc_server_task = None
        if self._ipc_server is not None:
            await self._ipc_server.stop()
            self._ipc_server = None

    # ------------------------------------------------------------------
    # Event publishing (upstream pushes)
    # ------------------------------------------------------------------

    def _publish_ipc_event(self, event: str, payload: dict[str, Any] | None = None) -> int:
        """Push one event to all subscribers. No-op when IPC is off."""
        server = self._ipc_server
        if server is None:
            return 0
        return server.publish(event, payload)

    def _publish_ipc_agent_event(self, event: object) -> None:
        """Serialise and push one agent-loop event (hooked into _run_agent)."""
        serialised = serialise_agent_event(event)
        if serialised is None:
            return
        name, payload = serialised
        self._track_boundary_state(name)
        server = self._ipc_server
        if server is None:
            return
        if name in _BOUNDARY_EVENTS:
            merged = dict(payload)
            merged["boundary"] = "auto"
            merged.update(self._context_status_fields())
            server.publish(name, merged)
        else:
            server.publish(name, payload)

    def _track_boundary_state(self, event_name: str) -> None:
        """Track whether an auto boundary is in flight (feeds compaction_pending)."""
        if event_name == "compaction_start":
            self._boundary_in_flight = True
        elif event_name == "compaction_complete":
            self._boundary_in_flight = False

    def _publish_ipc_state_event(self) -> None:
        """Publish agent_busy / agent_idle for the current run state."""
        self._publish_ipc_event("agent_busy" if self._is_running else "agent_idle")

    def _publish_boundary_event(self, event: str, **extra: Any) -> int:
        """Push one boundary-transition event enriched with the context snapshot.

        ``compaction_warning`` / ``compaction_start`` / ``compaction_complete``
        carry the same fields as ``eva ipc status`` (``context_used``,
        ``context_pct``, ...) so subscribers can update banners without a
        follow-up poll. ``extra`` adds boundary-specific fields (``tokens_before``,
        ``aborted``, ``reason``, ``boundary``).
        """
        payload: dict[str, Any] = dict(extra)
        payload.update(self._context_status_fields())
        return self._publish_ipc_event(event, payload)

    # ------------------------------------------------------------------
    # Inbound dispatch
    # ------------------------------------------------------------------

    async def _handle_ipc_message(self, msg: IncomingMessage) -> dict[str, Any] | Subscription:
        """Server handler. Runs on the IPC loop; bridges back to the app."""
        if msg.type == "subscribe":
            from kon import config

            if not config.ipc.events:
                raise IPCClientError("event streaming disabled by config (ipc.events = false)")
            return Subscription(events=frozenset(msg.events) if msg.events else None)

        if msg.type != "message":
            if msg.type == "status":
                return self._ipc_status_payload()
            if msg.type == "compact":
                return await self._handle_ipc_compact()
            if msg.type == "compactvision":
                return await self._handle_ipc_compactvision(msg)
            if msg.type == "compacttools":
                return await self._handle_ipc_compacttools(msg)
            if msg.type == "newshard":
                return await self._handle_ipc_newshard(msg)
            if msg.type == "interrupt":
                return await self._handle_ipc_interrupt(msg)
            # Unknown type — polymorphic forward-compat: acknowledge but no-op
            return {}

        prompt = msg.prompt or ""
        display = msg.display or f"◷ IPC ({msg.priority})"
        priority = msg.priority
        # Provenance: the TUI has always shown who knocked
        # (display); the agent now gets the same receipt composed into the
        # prompt it actually runs on.
        agent_prompt = self._compose_agent_prompt(msg, prompt)
        provenance = self._ipc_provenance_fields(msg)

        if msg.req:
            if priority == "later":
                # Later delivery is filesystem-based: the message goes to
                # INBOX.d/ immediately and is announced at the next later
                # pulse. No idle wait — storage never interrupts a run, so
                # REQ has nothing to force.
                await self._apply_ipc_message(prompt, display, "later", agent_prompt)
                self._publish_ipc_event(
                    "ipc_message",
                    {
                        "priority": priority,
                        "display": display,
                        "req": True,
                        "cwd": self._cwd,
                        **provenance,
                    },
                )
                return {
                    **self._ipc_status_payload(),
                    "delivered": True,
                    "stored": True,
                    "reason": "stored in INBOX.d/; announced at next later pulse",
                }
            return await self._handle_req_message(
                prompt, display, priority, msg.timeout, agent_prompt, provenance
            )

        # The IPC server runs on the same loop as Textual (started via
        # asyncio.create_task in _setup_ipc), so we can call _apply_ipc_message
        # directly. No thread/loop marshalling needed.
        await self._apply_ipc_message(prompt, display, priority, agent_prompt)
        self._publish_ipc_event(
            "ipc_message",
            {
                "priority": priority,
                "display": display,
                "req": False,
                "cwd": self._cwd,
                **provenance,
            },
        )
        return self._ipc_status_payload()

    def _compose_agent_prompt(self, msg: IncomingMessage, prompt: str) -> str:
        """The agent-visible prompt: provenance header + the raw prompt.

        sender/room are self-declared wire fields; peer (the kernel's
        SO_PEERCRED receipt) rides only when nothing else identifies the
        caller. display is the TUI-facing fallback identity — the same
        string the chat log already shows.
        """
        return compose_agent_prompt(
            prompt, sender=msg.sender, room=msg.room, peer=msg.peer, display=msg.display
        )

    def _ipc_provenance_fields(self, msg: IncomingMessage) -> dict[str, Any]:
        """Wire fields for ipc_message events: sender/room when declared."""
        fields: dict[str, Any] = {}
        if msg.sender:
            fields["sender"] = msg.sender
        if msg.room:
            fields["room"] = msg.room
        return fields

    def _ipc_status_payload(self) -> dict[str, Any]:
        from ..context import count_messages

        payload: dict[str, Any] = {
            "running": bool(self._is_running),
            "queue": len(self._pending_queue) + len(self._steer_queue),
            "later": count_messages(self._cwd),
            # How many LATER pulses have fired since the last message
            # boundary (heartbeat / cron / IPC-user message) — lets operators
            # tell "nothing to announce" apart from "later.max_laters spent".
            "later_pulses": getattr(self, "_later_pulses_fired", 0),
        }
        payload.update(self._context_status_fields())
        return payload

    def _context_status_fields(self) -> dict[str, Any]:
        """The context/compaction snapshot shared by status and boundary events.

        ``context_used`` is the last assistant usage (input + output + cache
        read + cache write) in the active window — the same number the
        overflow check uses. ``context_pct`` is measured against the *usable*
        window (window minus the compaction reserve, ``min(buffer_tokens,
        max_output_tokens)``), so it is directly comparable with
        ``warning_threshold_pct``: the warning fires at
        ``context_pct >= warning_threshold_pct``.

        ``compaction_pending`` is true while a boundary is imminent (warning
        threshold crossed, not yet resolved) or in flight (manual ``compact``
        or the auto-overflow path mid-summary).
        """
        from kon import config as kon_config

        runtime = getattr(self, "_runtime", None)
        agent = getattr(runtime, "agent", None) if runtime is not None else None
        session = getattr(runtime, "session", None) if runtime is not None else None
        provider = getattr(runtime, "provider", None) if runtime is not None else None

        context_window = (
            agent.config.context_window if agent is not None else None
        ) or kon_config.agent.default_context_window
        max_output = (
            (agent.config.max_output_tokens if agent is not None else None)
            or (provider.config.max_tokens if provider is not None else None)
            or 0
        )
        reserved = min(kon_config.compaction.buffer_tokens, max_output)
        usable = max(1, context_window - reserved)

        used = (
            runtime.current_window_usage_tokens()
            if runtime is not None and session is not None
            else 0
        )

        warning_fired = bool(agent.compaction_warning_fired) if agent is not None else False
        pending = bool(self._compacting) or bool(self._boundary_in_flight) or warning_fired

        context_images = 0
        if session is not None:
            from ..core.vision import count_images

            context_images = count_images(session.messages)

        context_tool_chars = 0
        if session is not None:
            from ..core.tool_compaction import count_tool_chars

            context_tool_chars = count_tool_chars(session.messages)

        return {
            "context_used": used,
            "context_window": context_window,
            "context_pct": round((used / usable) * 100.0, 1),
            "warning_threshold_pct": kon_config.compaction.warning_threshold_percent,
            "compaction_pending": pending,
            "on_overflow": kon_config.compaction.on_overflow,
            "recovery_armed": kon_config.compaction.recovery_armed,
            "recovery_filename": kon_config.compaction.recovery_filename,
            "context_images": context_images,
            "vision_max_images": kon_config.vision.max_images,
            "vision_compaction_trigger": kon_config.vision.trigger,
            "context_tool_chars": context_tool_chars,
            "tool_compaction_max_chars": kon_config.tool_compaction.max_chars,
            "tool_compaction_trigger": kon_config.tool_compaction.trigger,
            "session_id": session.id if session is not None else None,
            "model": runtime.model if runtime is not None else None,
        }

    # ------------------------------------------------------------------
    # Compaction control (compact / newshard)
    # ------------------------------------------------------------------

    def _ipc_chat(self) -> Any:
        """The chat log, or None when this harness has no UI mounted."""
        try:
            from .chat import ChatLog

            return self.query_one("#chat-log", ChatLog)
        except Exception:
            return None

    def _compact_refusal_reason(self) -> str | None:
        """Gate checks mirroring the TUI ``/compact`` refusal messages."""
        runtime = getattr(self, "_runtime", None)
        if self._is_running:
            return "Cannot compact while agent is running"
        if self._compacting:
            return "Compaction already in progress"
        if (
            runtime is None
            or runtime.provider is None
            or runtime.session is None
            or runtime.agent is None
        ):
            return "Agent not initialized"
        if not runtime.session.all_messages:
            return "No conversation to compact"
        return None

    def _newshard_refusal_reason(self) -> str | None:
        """Gate checks mirroring the TUI ``/newshard`` refusal messages.

        The empty-segment guard deliberately reuses ``rotate_now``'s own
        message so the wire error is verbatim from the boundary code path.
        """
        runtime = getattr(self, "_runtime", None)
        if self._is_running:
            return "Cannot rotate while agent is running"
        if self._compacting:
            return "Compaction already in progress"
        if runtime is None or runtime.session is None:
            return "No active session"
        if not runtime.session.active_entries:
            return "No conversation to archive"
        if not runtime.session.has_entries_since_last_compaction:
            return "Nothing new since the last boundary"
        return None

    async def _handle_ipc_compact(self) -> dict[str, Any]:
        """IPC ``compact``: manual LLM-boundary via ``runtime.compact_now()``
        (the exact ``/compact`` code path, compaction delegate included)."""
        refusal = self._compact_refusal_reason()
        if refusal is not None:
            raise IPCClientError(refusal)

        runtime = self._runtime
        chat = self._ipc_chat()
        if chat is not None:
            chat.show_spinner_status("Compacting...")
        self._compacting = True
        self._publish_boundary_event("compaction_start", boundary="compact")
        try:
            result = await runtime.compact_now()
        except Exception as e:
            self._compacting = False
            self._publish_boundary_event(
                "compaction_complete", boundary="compact", aborted=True, reason=str(e)
            )
            raise IPCClientError(f"Compaction failed: {e}") from e
        finally:
            self._compacting = False

        if chat is not None:
            chat.add_compaction_message(result.tokens_before)
        self._publish_boundary_event(
            "compaction_complete", boundary="compact", tokens_before=result.tokens_before
        )
        return {
            **self._ipc_status_payload(),
            "compacted": True,
            "tokens_before": result.tokens_before,
        }

    async def _handle_ipc_compactvision(self, msg: IncomingMessage) -> dict[str, Any]:
        """IPC ``compactvision [keep]``: manual vision compaction via
        ``runtime.compact_vision_now()`` (the exact ``/compactvision`` code
        path). LLM-free and instantaneous — redacts every image except the
        trailing ``keep`` from the LLM context view."""
        runtime = getattr(self, "_runtime", None)
        if self._is_running:
            raise IPCClientError("Cannot compact vision while agent is running")
        if runtime is None or runtime.session is None:
            raise IPCClientError("No active session")
        if not runtime.session.all_messages:
            raise IPCClientError("No conversation to compact")

        try:
            result = runtime.compact_vision_now(msg.keep)
        except Exception as e:
            raise IPCClientError(f"Vision compaction failed: {e}") from e

        chat = self._ipc_chat()
        if result.fired:
            if chat is not None:
                chat.add_info_message(
                    f"🖼 Vision compacted: {result.redacted} of {result.total_before} images "
                    f"redacted from context, {result.kept} kept (via IPC)"
                )
            self._publish_boundary_event(
                "vision_compacted",
                boundary="compactvision",
                redacted=result.redacted,
                kept=result.kept,
            )
        return {
            **self._ipc_status_payload(),
            "redacted": result.redacted,
            "kept": result.kept,
            "total_before": result.total_before,
        }

    async def _handle_ipc_compacttools(self, msg: IncomingMessage) -> dict[str, Any]:
        """IPC ``compacttools [keep]``: manual tool call compaction via
        ``runtime.compact_tools_now()`` (the exact ``/compacttools`` code
        path). LLM-free and instantaneous — redacts every tool result except
        the trailing ``keep`` from the LLM context view."""
        runtime = getattr(self, "_runtime", None)
        if self._is_running:
            raise IPCClientError("Cannot compact tools while agent is running")
        if runtime is None or runtime.session is None:
            raise IPCClientError("No active session")
        if not runtime.session.all_messages:
            raise IPCClientError("No conversation to compact")

        try:
            result = runtime.compact_tools_now(msg.keep)
        except Exception as e:
            raise IPCClientError(f"Tool compaction failed: {e}") from e

        chat = self._ipc_chat()
        if result.fired:
            if chat is not None:
                chat.add_info_message(
                    f"🔧 Tool compacted: {result.redacted} of {result.total_before} results "
                    f"(~{result.chars_redacted:,} chars) redacted from context, "
                    f"{result.kept} kept (via IPC)"
                )
            self._publish_boundary_event(
                "tool_compacted",
                boundary="compacttools",
                redacted=result.redacted,
                kept=result.kept,
                chars_redacted=result.chars_redacted,
            )
        return {
            **self._ipc_status_payload(),
            "redacted": result.redacted,
            "kept": result.kept,
            "total_before": result.total_before,
            "chars_redacted": result.chars_redacted,
            "chars_before": result.chars_before,
        }

    async def _handle_ipc_newshard(self, msg: IncomingMessage) -> dict[str, Any]:
        """IPC ``newshard [summary]``: manual LLM-free boundary via
        ``runtime.rotate_now()`` (the exact ``/newshard`` code path)."""
        refusal = self._newshard_refusal_reason()
        if refusal is not None:
            raise IPCClientError(refusal)

        summary = (msg.summary or "").strip() or None
        runtime = self._runtime
        chat = self._ipc_chat()
        self._compacting = True
        self._publish_boundary_event("compaction_start", boundary="newshard")
        try:
            result = runtime.rotate_now(summary)
        except Exception as e:
            # Refusals from the boundary code path itself surface verbatim.
            self._compacting = False
            self._publish_boundary_event(
                "compaction_complete", boundary="newshard", aborted=True, reason=str(e)
            )
            raise IPCClientError(str(e)) from e
        finally:
            self._compacting = False

        if chat is not None:
            chat.add_compaction_message(result.tokens_before)
            suffix = (
                " — recovery briefing injected"
                if result.recovery_injected
                else " from the boundary summary"
            )
            chat.add_info_message(
                "Shard boundary rotated — previous segment archived, context now starts" + suffix
            )
        self._publish_boundary_event(
            "compaction_complete", boundary="newshard", tokens_before=result.tokens_before
        )
        return {
            **self._ipc_status_payload(),
            "rotated": True,
            "tokens_before": result.tokens_before,
            "summary_authored": summary is not None,
            "recovery_injected": result.recovery_injected,
        }

    # ------------------------------------------------------------------
    # Interrupt (abort the running turn)
    # ------------------------------------------------------------------

    async def _handle_ipc_interrupt(self, msg: IncomingMessage) -> dict[str, Any]:
        """IPC ``interrupt``: abort the running turn — the remote ESC.

        Raises the same cancel flag the TUI's ESC raises (``_cancel_event``),
        which the turn loop already races against every stream read and
        checks at every tool-call boundary — independently of the stream, so
        a stalled API stream can't block the abort. The running turn then
        exits through the existing graceful path: partial response finalized
        as interrupted, session persisted, queues dropped, prompt returns.

        Auth is the socket itself (0600 / agents-group 0660) — any connected
        client can interrupt, exactly as any user at the TUI can press ESC.
        """
        if not self._is_running:
            raise IPCClientError("Agent is not running — nothing to interrupt")

        principal = msg.principal or msg.peer or "ipc client"
        self._ipc_interrupt_notice = f"[interrupted by {principal}]"
        self._interrupt_requested = True
        if self._cancel_event is not None:
            self._cancel_event.set()

        # Critical work first — the audit entry and the subscriber event must
        # land even if the UI is mid-teardown; the status line is cosmetic.
        self._append_interrupt_audit(principal, msg)
        self._publish_ipc_event(
            "ipc_interrupt", {"principal": principal, "reason": msg.reason, "cwd": self._cwd}
        )
        chat = self._ipc_chat()
        if chat is not None:
            with contextlib.suppress(Exception):
                chat.show_status(f"Interrupting ({principal})…")
        return {**self._ipc_status_payload(), "interrupted": True, "principal": principal}

    def _append_interrupt_audit(self, principal: str, msg: IncomingMessage) -> None:
        """Persist who interrupted, when, and what was in flight.

        One ``custom_message`` entry (``custom_type: ipc_interrupt``) in the
        active session file: it survives resume, shows in the session tree,
        and exports with the transcript. Best-effort — the audit must never
        take the interrupt (or the agent) down.
        """
        runtime = getattr(self, "_runtime", None)
        session = getattr(runtime, "session", None) if runtime is not None else None
        if session is None:
            return
        in_flight = {
            "block": getattr(self, "_current_block_type", None),
            "approval_tool_id": getattr(self, "_approval_tool_id", None),
        }
        with contextlib.suppress(Exception):
            session.append_custom_message(
                "ipc_interrupt",
                f"Interrupted via IPC by {principal}",
                display=False,
                details={
                    "principal": principal,
                    "reason": msg.reason,
                    "peer": msg.peer,
                    "in_flight": {k: v for k, v in in_flight.items() if v is not None},
                    "session_id": session.id,
                },
            )

    # ------------------------------------------------------------------
    # REQ delivery semantics (PRD-001)
    # ------------------------------------------------------------------

    async def _handle_req_message(
        self,
        prompt: str,
        display: str,
        priority: str,
        timeout: float | None,
        agent_prompt: str | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """REQ: wait for agent availability, then deliver into a fresh run.

        On timeout the priority decides: steer/pending deliver anyway
        (force-steer / force-enqueue, like CRON's REQ tag). ``later`` never
        reaches this path — it is stored in INBOX.d/ unconditionally (see
        ``_handle_ipc_message``).
        """
        from kon import config

        agent_prompt = prompt if agent_prompt is None else agent_prompt
        provenance = provenance or {}
        wait = timeout if timeout is not None else config.ipc.req_timeout_seconds

        waited = 0.0
        if self._is_running or self._compacting:
            waited_or_none = await self._wait_for_agent_idle(wait)
            if waited_or_none is not None:
                waited = waited_or_none
            else:
                # Timed out still busy — deliver anyway.
                from .widgets import QueueDisplay

                queue = self._steer_queue if priority == "steer" else self._pending_queue
                if len(queue) >= QueueDisplay.MAX_QUEUE:
                    self._publish_ipc_event(
                        "ipc_message",
                        {
                            "priority": priority,
                            "display": display,
                            "req": True,
                            "dropped": True,
                            "cwd": self._cwd,
                            **provenance,
                        },
                    )
                    return {
                        **self._ipc_status_payload(),
                        "delivered": False,
                        "dropped": True,
                        "reason": "queue full at REQ timeout",
                    }
                await self._apply_ipc_message(prompt, display, priority, agent_prompt)
                self._publish_ipc_event(
                    "ipc_message",
                    {
                        "priority": priority,
                        "display": display,
                        "req": True,
                        "forced": True,
                        "cwd": self._cwd,
                        **provenance,
                    },
                )
                return {
                    **self._ipc_status_payload(),
                    "delivered": True,
                    "forced": True,
                    "waited": round(wait, 3),
                    "reason": f"timeout; force-{'steered' if priority == 'steer' else 'enqueued'}",
                }

        # Agent available (or was idle all along): deliver as a fresh run.
        # Steering an idle agent is a no-op, so pending semantics apply for
        # every priority here — delivery is what REQ guarantees.
        await self._apply_ipc_message(prompt, display, "pending", agent_prompt)
        self._publish_ipc_event(
            "ipc_message",
            {
                "priority": priority,
                "display": display,
                "req": True,
                "forced": False,
                "cwd": self._cwd,
                **provenance,
            },
        )
        return {
            **self._ipc_status_payload(),
            "delivered": True,
            "forced": False,
            "waited": round(waited, 3),
        }

    async def _wait_for_agent_idle(self, timeout: float) -> float | None:
        """Wait until the agent is idle. Returns seconds waited, or None on timeout.

        A run that drains its pending queue stays "running" throughout, so the
        wait covers the full queue drain — availability means the agent is
        genuinely free to start a new run for this message.
        """
        loop = asyncio.get_running_loop()
        started = loop.time()
        deadline = started + max(timeout, 0.0)
        while self._is_running or self._compacting:
            remaining = deadline - loop.time()
            if remaining <= 0:
                return None
            await asyncio.sleep(min(_IDLE_POLL_SECONDS, remaining))
        return loop.time() - started

    async def _apply_ipc_message(
        self, prompt: str, display: str, priority: str, agent_prompt: str | None = None
    ) -> None:
        """Apply the message on the app's loop. Always runs on Textual's loop.

        ``prompt`` is the raw message text; ``agent_prompt`` is what the
        AGENT sees — the provenance-composed prompt (see
        :mod:`kon.ipc.provenance`). It defaults to ``prompt`` for callers
        without provenance. The TUI-facing ``display`` stays raw either way
        — the chat log already shows the identity, the header is for the
        body (the INBOX.d store and every run/queue entry carry it).
        """
        from .widgets import QueueDisplay

        if agent_prompt is None:
            agent_prompt = prompt

        if priority == "later":
            from ..context import count_messages, store_message

            store_message(self._cwd, agent_prompt)
            count = count_messages(self._cwd)
            from .chat import ChatLog

            try:
                chat = self.query_one("#chat-log", ChatLog)
                chat.add_info_message(
                    f"◷ IPC stored in INBOX.d/ ({count} waiting) — count announced at next later"
                )
            except Exception:
                pass
            return

        if priority == "steer":
            if len(self._steer_queue) >= QueueDisplay.MAX_QUEUE:
                from .chat import ChatLog

                try:
                    chat = self.query_one("#chat-log", ChatLog)
                    chat.add_info_message("IPC steer dropped: queue full")
                except Exception:
                    pass
                return
            if not self._is_running and not self._compacting:
                # A steer with nothing to steer is a plain message — deliver
                # it as a fresh run NOW. Queueing it here used to wedge the
                # steer: nothing drains _steer_queue while the agent is idle
                # (_steer_event is None between runs, and no run loop is
                # alive to _dequeue_next_prompt), so the message sat in the
                # queue until the NEXT normal message started (and finished)
                # a run — the steer surfaced only after that unrelated
                # message. The TUI never hits this (it only queues steers
                # while _is_running) and the REQ path already delivered idle
                # steers as fresh runs; this is the same rule for the plain
                # send path. Mirrors the pending idle path below.
                from .chat import ChatLog

                chat = self.query_one("#chat-log", ChatLog)
                chat.add_user_message(display)
                self._reset_later_budget()
                self._is_running = True
                self.run_worker(self._run_agent(agent_prompt), exclusive=True)
                self._publish_ipc_state_event()
                return
            self._steer_queue.append((display, agent_prompt))
            # A delivered IPC message is a message boundary — it refreshes
            # the later.max_laters pulse budget.
            self._reset_later_budget()
            # Only signal the steer event if we're not compacting. During
            # compaction the loop's event bookkeeping is mid-flight; signalling
            # here would corrupt the post-compaction continue path. The queued
            # steer will be drained by _dequeue_next_prompt after compaction
            # completes (or by the next _run_agent iteration).
            if self._steer_event and not self._compacting:
                self._steer_event.set()
            self._update_queue_display()
            return

        # pending (default)
        if self._is_running or self._compacting:
            if len(self._pending_queue) >= QueueDisplay.MAX_QUEUE:
                from .chat import ChatLog

                try:
                    chat = self.query_one("#chat-log", ChatLog)
                    chat.add_info_message("IPC pending dropped: queue full")
                except Exception:
                    pass
                return
            self._pending_queue.append((display, agent_prompt))
            # A delivered IPC message is a message boundary — it refreshes
            # the later.max_laters pulse budget.
            self._reset_later_budget()
            self._update_queue_display()
            return

        # Idle — kick off a run immediately
        from .chat import ChatLog

        chat = self.query_one("#chat-log", ChatLog)
        chat.add_user_message(display)
        self._reset_later_budget()
        self._is_running = True
        self.run_worker(self._run_agent(agent_prompt), exclusive=True)
        self._publish_ipc_state_event()
