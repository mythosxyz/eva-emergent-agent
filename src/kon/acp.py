"""ACP (Agent Client Protocol) — the Persona Delegate as a Zed-shaped agent.

ACP is the JSON-RPC protocol Zed (and other editors) use to talk to coding
agents: newline-delimited JSON-RPC 2.0 over stdio, with `session/update`
notifications streaming the agent's output blocks as they are produced.
``eva acp --persona <name>`` turns one published persona into such an agent:
an editor spawns it, and every prompt becomes a **stateless** persona run —
unique throwaway session per prompt, no Library write, no shard resume.

Continuity across prompts of one editor session is honoured the only place
it can honestly live: the *adapter* keeps the transcript per ``sessionId``
in memory and replays it as seeded history on the next prompt. Server-side,
each prompt is still a fresh stateless run — the persona is the fugue
engine, and the adapter is the score it is called back into.

The same ``ACPProtocol`` handler also serves ``POST /acp`` on the publish
HTTP server (one JSON-RPC request per POST; notifications are stdio-only —
over HTTP a prompt resolves to its final response).

Wire surface (protocol version 1, the subset agents must honour):

- ``initialize`` → ``{protocolVersion, agentCapabilities, authMethods}``
- ``session/new`` → ``{sessionId}`` (``_meta.eva_persona`` may pick among
  ACP-published personas; default is the single published one or the
  ``--persona`` argument)
- ``session/prompt`` → ``{stopReason}``, streaming ``session/update``
  notifications (``agent_message_chunk``) as text deltas arrive
- ``session/cancel`` (notification) → raises the running turn's cancel flag
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
from dataclasses import dataclass, field
from typing import Any

from .publish import StatelessResult, acp_published_personas, run_persona_stateless

ACP_PROTOCOL_VERSION = 1

# Fire-and-forget notification deliveries (kept referenced so the loop owns them).
_background_tasks: set[asyncio.Task[None]] = set()


@dataclass
class _ACPSession:
    """Adapter-side memory for one ACP session id."""

    persona: str
    transcript: list[dict[str, Any]] = field(default_factory=list)
    task: asyncio.Task[None] | None = None
    cancel_event: asyncio.Event | None = None


class ACPProtocol:
    """JSON-RPC handler for the ACP agent surface (transport-agnostic)."""

    def __init__(self, cwd: str | None = None, default_persona: str = "") -> None:
        self._cwd = cwd
        self._default_persona = default_persona
        self._sessions: dict[str, _ACPSession] = {}
        self._counter = 0

    # --- persona selection ----------------------------------------------------

    def _resolve_persona(self, meta: dict[str, Any] | None) -> str:
        personas = acp_published_personas()
        requested = ""
        if isinstance(meta, dict):
            requested = str(meta.get("eva_persona", "")).strip()
        if not requested and self._default_persona:
            requested = self._default_persona
        if requested:
            if requested not in personas:
                raise ValueError(
                    f"persona {requested!r} is not ACP-published (publish_acp = true); "
                    f"published: {sorted(personas) or 'none'}"
                )
            return requested
        if len(personas) == 1:
            return next(iter(personas))
        raise ValueError(
            "multiple ACP-published personas and no default: pass --persona or "
            f"_meta.eva_persona (published: {sorted(personas)})"
        )

    # --- JSON-RPC dispatch ----------------------------------------------------

    async def handle(self, message: dict[str, Any], emit: Any = None) -> dict[str, Any] | None:
        """Handle one JSON-RPC message.

        Returns a response dict for requests, None for notifications.
        ``emit`` is the notification sink (``async def emit(payload)``) used
        to stream ``session/update`` notifications; None on HTTP (prompt
        resolves silently to its final response).
        """
        method = str(message.get("method", ""))
        request_id = message.get("id")
        params = message.get("params") or {}

        if message.get("method") and request_id is None:
            # Notification (or a stray server-bound request without id).
            if method == "session/cancel":
                await self._cancel(params)
            elif method == "initialized":
                pass  # client ack — nothing to do
            return None

        try:
            result = await self._dispatch(method, params, emit)
            return {"jsonrpc": "2.0", "id": request_id, "result": result}
        except ValueError as e:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32602, "message": str(e)},
            }
        except Exception as e:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32603, "message": f"{type(e).__name__}: {e}"},
            }

    async def _dispatch(self, method: str, params: dict[str, Any], emit: Any) -> dict[str, Any]:
        if method == "initialize":
            return {
                "protocolVersion": ACP_PROTOCOL_VERSION,
                "agentCapabilities": {
                    "loadSession": False,
                    "promptCapabilities": {"image": False, "audio": False},
                },
                "authMethods": [],
            }
        if method == "session/new":
            return await self._session_new(params)
        if method == "session/prompt":
            return await self._session_prompt(params, emit)
        if method == "session/load":
            raise ValueError("loadSession is not supported (stateless persona runs)")
        raise ValueError(f"unknown method: {method}")

    async def _session_new(self, params: dict[str, Any]) -> dict[str, Any]:
        persona = self._resolve_persona(params.get("_meta"))
        self._counter += 1
        session_id = f"eva-{persona}-{self._counter}-{id(self) & 0xFFFF:04x}"
        self._sessions[session_id] = _ACPSession(persona=persona)
        return {"sessionId": session_id}

    async def _session_prompt(self, params: dict[str, Any], emit: Any) -> dict[str, Any]:
        session_id = str(params.get("sessionId", ""))
        session = self._sessions.get(session_id)
        if session is None:
            raise ValueError(f"unknown sessionId: {session_id}")
        if session.task is not None and not session.task.done():
            raise ValueError("session already has a prompt in flight (cancel it first)")

        blocks = params.get("prompt") or []
        text_parts = [
            str(block.get("text", ""))
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        prompt = "\n".join(part for part in text_parts if part.strip())
        if not prompt.strip():
            raise ValueError("prompt carries no text blocks")

        messages = [*session.transcript, {"role": "user", "content": prompt}]
        session.cancel_event = asyncio.Event()

        async def _run() -> Any:
            try:
                return await self._run_prompt(session, session_id, messages, emit)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                return e  # reported as an agent error payload below

        session.task = asyncio.ensure_future(_run())
        cancel_task = asyncio.ensure_future(self._watch_cancel(session))
        try:
            outcome = await session.task
        except asyncio.CancelledError:
            return {"stopReason": "cancelled"}
        finally:
            cancel_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await cancel_task
            session.task = None
            session.cancel_event = None
        if isinstance(outcome, BaseException):
            raise outcome
        if isinstance(outcome, StatelessResult) and outcome.returncode == 2:
            return {"stopReason": "cancelled"}  # interrupted via session/cancel
        # Record the exchange only on a completed run, so a cancelled or
        # failed prompt does not poison the session's seeded history.
        return {"stopReason": "end_turn"}

    async def _watch_cancel(self, session: _ACPSession) -> None:
        if session.cancel_event is None:
            return
        await session.cancel_event.wait()
        # The event IS the mechanism: the agent loop polls it between reads
        # and tool boundaries and exits with StopReason.INTERRUPTED — the
        # graceful path (session persisted, queues settled), not a teardown.

    async def _run_prompt(
        self, session: _ACPSession, session_id: str, messages: list[dict[str, Any]], emit: Any
    ) -> Any:
        collected: list[str] = []

        def _on_delta(delta: str) -> None:
            collected.append(delta)
            if emit is not None:
                payload = {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": session_id,
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": delta},
                        },
                    },
                }
                # Best-effort delivery: a dead transport must not kill the
                # run. The module-level set keeps a reference (RUF006) and
                # discards finished tasks.
                task = asyncio.ensure_future(self._emit_safely(emit, payload))
                _background_tasks.add(task)
                task.add_done_callback(_background_tasks.discard)

        result = await run_persona_stateless(
            session.persona,
            messages,
            cwd=self._cwd,
            on_text_delta=_on_delta,
            cancel_event=session.cancel_event,
        )
        narrative = result.narrative
        if not result.ok:
            detail = result.error or f"persona run failed (exit {result.returncode})"
            narrative = f"{narrative}\n\n[eva: {detail}]" if narrative else f"[eva: {detail}]"
        # The deltas streamed the text live; make sure the client ends up with
        # the authoritative final text even if the stream diverged (e.g. an
        # error note appended, or a model whose TurnEnd text differs from the
        # streamed deltas).
        emitted = "".join(collected)
        if narrative and not emitted:
            await self._emit_text(emit, session_id, narrative)
        elif narrative.startswith(emitted):
            if tail := narrative[len(emitted) :]:
                await self._emit_text(emit, session_id, tail)
        else:
            await self._emit_text(emit, session_id, "\n" + narrative)
        if result.ok:
            # Adapter-side continuity: seed the next prompt with this exchange.
            session.transcript.extend(
                [
                    {"role": "user", "content": messages[-1]["content"]},
                    {"role": "assistant", "content": narrative},
                ]
            )
        return result

    @staticmethod
    async def _emit_text(emit: Any, session_id: str, text: str) -> None:
        if emit is None or not text:
            return
        payload = {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": session_id,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": text},
                },
            },
        }
        await ACPProtocol._emit_safely(emit, payload)

    @staticmethod
    async def _emit_safely(emit: Any, payload: dict[str, Any]) -> None:
        with contextlib.suppress(Exception):
            await emit(payload)

    async def _cancel(self, params: dict[str, Any]) -> None:
        session = self._sessions.get(str(params.get("sessionId", "")))
        if session is not None and session.cancel_event is not None:
            session.cancel_event.set()


# =================================================================================================
# stdio transport — what ACP clients actually spawn
# =================================================================================================


async def serve_acp_stdio(persona: str = "", *, cwd: str | None = None) -> int:
    """Run the ACP agent over stdio until EOF (the ``eva acp`` body).

    Newline-delimited JSON-RPC on stdin/stdout; every other byte (banners,
    logs) would corrupt the protocol, so nothing is ever printed to stdout
    but responses and notifications.
    """
    from .mcp import shutdown_mcp

    protocol = ACPProtocol(cwd=cwd, default_persona=persona)
    loop = asyncio.get_running_loop()

    async def _emit(payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False)
        await loop.run_in_executor(None, _write_stdout, line)

    exit_code = 0
    while True:
        line = await loop.run_in_executor(None, sys.stdin.readline)
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            response = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "parse error"},
            }
            _write_stdout(json.dumps(response))
            continue
        if not isinstance(message, dict):
            continue
        response = await protocol.handle(message, emit=_emit)
        if response is not None:
            _write_stdout(json.dumps(response, ensure_ascii=False))

    await shutdown_mcp()
    return exit_code


def _write_stdout(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()
