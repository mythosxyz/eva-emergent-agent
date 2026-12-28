"""Persona Delegate publishing — the Agent-as-Model era, without the context nightmare.

Two external surfaces, both served by one HTTP server when ``[publish]``
is enabled (the main Eva mounts it as a background task; ``eva serve`` runs
it standalone):

- **OpenAI-compatible chat completions** (the reflection-cron-gateway shape):
  ``POST /v1/chat/completions`` with ``model = "<persona-name>"``. Streaming
  (SSE) and non-streaming responses, ``GET /v1/models`` lists the published
  personas.
- **ACP** (Agent Client Protocol, the Zed editor's agent wire format):
  JSON-RPC methods ``initialize`` / ``session/new`` / ``session/prompt`` /
  ``session/cancel`` at ``POST /acp``, plus the same protocol over stdio via
  ``eva acp --persona <name>`` (what ACP clients actually spawn).

**Statelessness is the design point.** The diagnosis: the singular,
continuous ``--main`` session is a terrible backend for stateless API traffic
— every request would bloat one window with everyone's context. The Persona
Delegate is the fugue engine instead: a published run

- spawns a **unique, throwaway session per request** (a temp sessions dir,
  deleted after the response) — no shard resume, no shared ``current.jsonl``;
- files **no Library entry** — a stateless persona writes no narrative to
  disk; the request's own message list is the whole thread;
- keeps the persona's identity (soul + standing prompt) and the full tool
  set — it IS the persona, just with no memory of any other request.

ACP session continuity is honoured the same way clients see it: the adapter
keeps the transcript per ``sessionId`` in memory and replays it as seeded
history on each prompt — server-side, every prompt is still a fresh
stateless run.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import secrets
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import PersonaConfig, get_config
from .core.types import AssistantMessage, StopReason, TextContent, UserMessage
from .persona import _shares_main_soul, compose_system_prompt, resolve_persona

TextDeltaSink = Callable[[str], None]

# Exit codes mirror the persona/headless conventions.
_EXIT_CODES = {
    StopReason.STOP: 0,
    StopReason.LENGTH: 3,
    StopReason.LOOP: 4,
    StopReason.INTERRUPTED: 2,
}


@dataclass(frozen=True)
class StatelessResult:
    """Outcome of one stateless (published) persona run."""

    name: str
    returncode: int
    narrative: str = ""
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0


# =================================================================================================
# Message translation (OpenAI wire format → seeded transcript)
# =================================================================================================


def _content_to_text(content: Any) -> str:
    """OpenAI message content → plain text (string or content-parts array)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(part, str):
                parts.append(part)
        return "\n".join(parts)
    return ""


def translate_messages(messages: list[dict[str, Any]]) -> tuple[list[tuple[str, str]], list[str]]:
    """Split an OpenAI ``messages`` array into seedable turns + system notes.

    Returns ``(turns, system_notes)``: turns are ``(role, text)`` pairs in
    order (role is ``user`` or ``assistant`` — tool results fold into user
    turns with a header, which is what they are to a text model), and
    system_notes are the system-role contents (appended to the persona's
    standing prompt for this request only).
    """
    turns: list[tuple[str, str]] = []
    system_notes: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role", ""))
        text = _content_to_text(message.get("content"))
        if not text.strip():
            continue
        if role == "system":
            system_notes.append(text.strip())
        elif role == "assistant":
            turns.append(("assistant", text.strip()))
        elif role == "tool":
            name = str(message.get("name") or message.get("tool_call_id") or "tool")
            turns.append(("user", f"[result of {name}]\n{text.strip()}"))
        elif role == "user":
            turns.append(("user", text.strip()))
    return turns, system_notes


# =================================================================================================
# The stateless run
# =================================================================================================


async def run_persona_stateless(
    name: str,
    messages: list[dict[str, Any]],
    *,
    cwd: str | None = None,
    on_text_delta: TextDeltaSink | None = None,
    cancel_event: asyncio.Event | None = None,
) -> StatelessResult:
    """Run a persona once, statelessly: unique session, no Library write.

    This is :func:`kon.persona.run_persona` with the continuity removed —
    the published-API contract. The request's ``messages`` (already OpenAI
    shape) become the seeded transcript; the run happens in a throwaway
    sessions dir; nothing survives the response.
    """
    name = name.strip()
    try:
        spec = resolve_persona(name)
    except KeyError:
        return StatelessResult(
            name=name, returncode=127, error=f"no [personas.{name}] in config.toml"
        )

    workdir = Path(cwd) if cwd else Path.cwd()
    cfg = get_config()
    previous_permission_mode = cfg.permissions.mode
    # In-process published runs can't show approval prompts; force auto.
    cfg.permissions.mode = "auto"
    tmp = tempfile.TemporaryDirectory(prefix=f"eva-publish-{name}-")
    try:
        return await _run_stateless_locked(
            name, spec, messages, workdir, cfg, Path(tmp.name), on_text_delta, cancel_event
        )
    except asyncio.CancelledError:
        return StatelessResult(name=name, returncode=2, error="cancelled")
    except Exception as e:
        return StatelessResult(name=name, returncode=1, error=f"{type(e).__name__}: {e}")
    finally:
        cfg.permissions.mode = previous_permission_mode
        tmp.cleanup()


async def _run_stateless_locked(
    name: str,
    spec: PersonaConfig,
    messages: list[dict[str, Any]],
    workdir: Path,
    cfg: Any,
    sessions_tmp: Path,
    on_text_delta: TextDeltaSink | None,
    cancel_event: asyncio.Event | None,
) -> StatelessResult:
    from .runtime import ConversationRuntime
    from .tools import resolve_tools_async

    turns, system_notes = translate_messages(messages)
    if not turns:
        return StatelessResult(name=name, returncode=1, error="request carries no usable messages")

    tools, tool_warnings = await resolve_tools_async()

    model = spec.model.strip() or cfg.llm.default_model
    if spec.model.strip():
        model_provider = spec.provider.strip() or None
    else:
        model_provider = spec.provider.strip() or cfg.llm.default_provider
    api_key = spec.api_key.strip() or None
    base_url = spec.base_url.strip() or None
    thinking = spec.thinking_level.strip() or cfg.llm.default_thinking_level

    runtime = ConversationRuntime(
        cwd=str(workdir),
        model=model,
        model_provider=model_provider,
        api_key=api_key,
        base_url=base_url,
        thinking_level=thinking,
        tools=tools,
        openai_compat_auth_mode=cfg.llm.auth.openai_compat,
        anthropic_compat_auth_mode=cfg.llm.auth.anthropic_compat,
        sessions_dir=str(sessions_tmp),
        persona=name,
    )

    init = runtime.initialize(continue_recent=False)
    if init.provider_error:
        return StatelessResult(name=name, returncode=1, error=init.provider_error)
    session = runtime.session
    if session is None:
        return StatelessResult(
            name=name, returncode=1, error="published session initialisation failed"
        )

    # Identity: soul + standing prompt, plus any request-scoped system notes.
    context = runtime.context
    base_prompt = (
        runtime.resolve_system_prompt(None, context=context) if _shares_main_soul(spec) else ""
    )
    system_prompt = compose_system_prompt(spec, str(workdir), base_prompt, name=name)
    if system_notes:
        system_prompt += "\n\n# Request instructions\n\n" + "\n\n".join(system_notes)
    if not system_prompt.strip():
        return StatelessResult(
            name=name, returncode=1, error=f"persona {name!r} defines neither soul nor prompt"
        )
    if runtime.agent is not None:
        runtime.agent._system_prompt = system_prompt

    # Seed the transcript: every turn except the final user message lands as
    # history; the final message is the run's prompt.
    final_user = ""
    for role, text in turns[:-1]:
        if role == "assistant":
            session.append_message(AssistantMessage(content=[TextContent(text=text)]))
        else:
            session.append_message(UserMessage(content=text))
    last_role, last_text = turns[-1]
    if last_role == "user":
        final_user = last_text
    else:
        if last_role == "assistant":
            session.append_message(AssistantMessage(content=[TextContent(text=last_text)]))
        final_user = "Continue the conversation."

    agent = runtime.prepare_for_run()
    if agent is None:
        return StatelessResult(
            name=name, returncode=1, error="published session initialisation failed"
        )

    notes = [f"warning: {w}" for w in tool_warnings]
    async with _TimeoutGuard(cfg.publish.timeout_seconds, cancel_event):
        code, narrative, run_notes = await _drain_stateless_run(
            agent, final_user, on_text_delta, cancel_event
        )
    notes.extend(run_notes)
    if code == 1 and not narrative and any("error:" in n for n in notes):
        return StatelessResult(
            name=name, returncode=1, error="; ".join(n for n in notes if n.startswith("error:"))
        )
    return StatelessResult(name=name, returncode=code, narrative=narrative)


class _TimeoutGuard:
    """asyncio.timeout around a block when publish.timeout_seconds is set and
    no cancel_event is armed (an explicit cancel already has its own path —
    a timeout racing it for the same run would only confuse the result)."""

    def __init__(self, timeout: float, cancel_event: asyncio.Event | None) -> None:
        self._seconds = timeout if (timeout and timeout > 0) and cancel_event is None else None
        self._cm: asyncio.Timeout | None = None

    async def __aenter__(self) -> None:
        if self._seconds is not None:
            self._cm = asyncio.timeout(self._seconds)
            await self._cm.__aenter__()

    async def __aexit__(self, *exc: Any) -> Any:
        if self._cm is not None:
            return await self._cm.__aexit__(*exc)
        return None


async def _drain_stateless_run(
    agent: Any,
    prompt: str,
    on_text_delta: TextDeltaSink | None,
    cancel_event: asyncio.Event | None = None,
) -> tuple[int, str, list[str]]:
    """Drive one stateless persona run, streaming text deltas to the sink.

    Mirrors the persona/headless drains: approvals are denied (published
    runs are non-interactive), errors surface as notes. Additionally the
    agent's cancel flag is raised when the caller's ``cancel_event`` fires
    (ACP/HTTP session cancel), so a stuck run can be aborted from the wire.
    """
    from .events import AgentEndEvent, ErrorEvent, TextDeltaEvent, ToolApprovalEvent, TurnEndEvent
    from .permissions import ApprovalResponse

    notes: list[str] = []
    final_text = ""
    stop = StopReason.ERROR
    # The cancel_event is the loop's own interrupt mechanism (the same
    # wire the IPC interrupt pulls): the run exits gracefully with
    # StopReason.INTERRUPTED instead of being torn down mid-write.
    async for event in agent.run(prompt, cancel_event=cancel_event):
        match event:
            case TextDeltaEvent(delta=delta) if on_text_delta is not None and delta:
                on_text_delta(delta)
            case TurnEndEvent(assistant_message=msg) if msg is not None:
                text = "".join(p.text for p in msg.content if isinstance(p, TextContent)).strip()
                if text:
                    final_text = text
            case AgentEndEvent(stop_reason=stop_reason):
                stop = stop_reason
            case ErrorEvent(error=error):
                notes.append(f"error: {error}")
            case ToolApprovalEvent(tool_name=tool_name, future=future) if future is not None:
                future.set_result(ApprovalResponse.DENY)
                notes.append(f"error: {tool_name!r} requires approval, denied")
            case _:
                pass
    return _EXIT_CODES.get(stop, 1), final_text, notes


# =================================================================================================
# Published persona registry helpers
# =================================================================================================


def openai_published_personas() -> dict[str, PersonaConfig]:
    return {n: s for n, s in get_config().personas.items() if s.publish_openai}


def acp_published_personas() -> dict[str, PersonaConfig]:
    return {n: s for n, s in get_config().personas.items() if s.publish_acp}


def publish_openai_names() -> list[str]:
    return sorted(openai_published_personas().keys())


# =================================================================================================
# The HTTP server (aiohttp — already a kon dependency)
# =================================================================================================


class PublishServer:
    """The OpenAI + ACP HTTP surface for published personas."""

    def __init__(
        self, *, cwd: str | None = None, host: str | None = None, port: int | None = None
    ) -> None:
        self._cwd = cwd or str(Path.cwd())
        cfg = get_config().publish
        self._host = host or cfg.host
        self._port = port or cfg.port
        self._cfg = cfg
        self._runner: Any = None
        self._site: Any = None
        # Late import: kon.acp imports this module's helpers (the stateless
        # runner), so the ACP handler is bound at construction, not import.
        from .acp import ACPProtocol

        self._acp = ACPProtocol(self._cwd)

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self._port}"

    async def start(self) -> None:
        from aiohttp import web
        from aiohttp.web import TCPSite

        app = web.Application()
        app.router.add_get("/healthz", self._health)
        app.router.add_get("/v1/models", self._models)
        app.router.add_post("/v1/chat/completions", self._chat_completions)
        app.router.add_post("/acp", self._acp_http)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        self._site = TCPSite(self._runner, self._host, self._port)
        await self._site.start()

    async def stop(self) -> None:
        if self._site is not None:
            await self._site.stop()
            self._site = None
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

    # --- auth -----------------------------------------------------------------

    def _authorized(self, request: Any) -> bool:
        if not self._cfg.auth_configured:
            return True
        header = request.headers.get("Authorization", "")
        return header == f"Bearer {self._cfg.api_key.strip()}"

    def _unauthorized(self) -> Any:
        from aiohttp import web

        return web.json_response(
            {"error": {"message": "invalid or missing bearer token", "type": "auth_error"}},
            status=401,
        )

    # --- endpoints ------------------------------------------------------------

    async def _health(self, request: Any) -> Any:
        from aiohttp import web

        return web.json_response(
            {
                "ok": True,
                "personas": sorted(get_config().personas.keys()),
                "openai": sorted(openai_published_personas().keys()),
                "acp": sorted(acp_published_personas().keys()),
            }
        )

    async def _models(self, request: Any) -> Any:
        from aiohttp import web

        if not self._authorized(request):
            return self._unauthorized()
        now = int(time.time())
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {"id": name, "object": "model", "created": now, "owned_by": "eva"}
                    for name in sorted(openai_published_personas().keys())
                ],
            }
        )

    async def _chat_completions(self, request: Any) -> Any:
        from aiohttp import web

        if not self._authorized(request):
            return self._unauthorized()
        try:
            body = await request.json()
        except Exception:
            return web.json_response(
                {"error": {"message": "invalid JSON body", "type": "invalid_request_error"}},
                status=400,
            )
        model = str((body or {}).get("model", "")).strip()
        personas = openai_published_personas()
        if model not in personas:
            return web.json_response(
                {
                    "error": {
                        "message": (
                            f"model {model!r} is not a published persona (publish_openai = true)"
                        ),
                        "type": "invalid_request_error",
                        "code": "model_not_found",
                    }
                },
                status=404,
            )
        messages = body.get("messages") or []
        if not isinstance(messages, list) or not messages:
            return web.json_response(
                {
                    "error": {
                        "message": "messages must be a non-empty array",
                        "type": "invalid_request_error",
                    }
                },
                status=400,
            )
        stream = bool(body.get("stream", False))
        completion_id = f"chatcmpl-{secrets.token_hex(12)}"
        created = int(time.time())

        if stream:
            response = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
            )
            await response.prepare(request)

            chunk_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

            async def _run_and_stream() -> None:
                role_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
                    ],
                }
                chunk_queue.put_nowait(role_chunk)

                def _on_delta(delta: str) -> None:
                    chunk_queue.put_nowait(
                        {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [
                                {"index": 0, "delta": {"content": delta}, "finish_reason": None}
                            ],
                        }
                    )

                result = await run_persona_stateless(
                    model, messages, cwd=self._cwd, on_text_delta=_on_delta
                )
                finish = "stop" if result.ok else ("length" if result.returncode == 3 else "error")
                chunk_queue.put_nowait(
                    {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                    }
                )
                if not result.ok:
                    chunk_queue.put_nowait(
                        {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": f"\n[eva: {result.error}]"},
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                chunk_queue.put_nowait(None)  # end of stream

            run_task = asyncio.ensure_future(_run_and_stream())
            try:
                while True:
                    payload = await chunk_queue.get()
                    if payload is None:
                        break
                    await response.write(
                        f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()
                    )
                await response.write(b"data: [DONE]\n\n")
                await response.write_eof()
            finally:
                if not run_task.done():
                    run_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await run_task
            return response

        result = await run_persona_stateless(model, messages, cwd=self._cwd)
        if not result.ok and not result.narrative:
            status = 404 if result.returncode == 127 else 502
            return web.json_response(
                {
                    "error": {
                        "message": result.error or "persona run failed",
                        "type": "agent_error",
                    }
                },
                status=status,
            )
        return web.json_response(
            {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": result.narrative},
                        "finish_reason": "stop" if result.ok else "error",
                    }
                ],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }
        )

    async def _acp_http(self, request: Any) -> Any:
        """ACP over HTTP: one JSON-RPC request per POST (notifications and
        streaming ``session/update``s are stdio-only; over HTTP a prompt
        resolves to its final response)."""
        from aiohttp import web

        if not self._authorized(request):
            return self._unauthorized()
        try:
            body = await request.json()
        except Exception:
            return web.json_response(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "parse error"},
                },
                status=400,
            )
        response = await self._acp.handle(body, emit=None)
        if response is None:  # notification — acknowledge emptily
            return web.json_response({"jsonrpc": "2.0", "id": body.get("id"), "result": {}})
        return web.json_response(response)


# =================================================================================================
# Lifecycle helpers
# =================================================================================================


def publish_enabled() -> bool:
    """True when the publish server should run: [publish].enabled with at
    least one published persona."""
    cfg = get_config().publish
    if not cfg.enabled:
        return False
    personas = get_config().personas
    return any(s.publish_openai or s.publish_acp for s in personas.values())


async def serve_publish(*, cwd: str | None = None) -> None:
    """Run the publish server until cancelled (the ``eva serve`` body)."""
    server = PublishServer(cwd=cwd)
    await server.start()
    from .mcp import shutdown_mcp

    try:
        await asyncio.Event().wait()  # run until cancelled
    finally:
        await server.stop()
        await shutdown_mcp()
