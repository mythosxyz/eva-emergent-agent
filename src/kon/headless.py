import os
import sys
from collections.abc import AsyncIterator
from contextlib import ExitStack
from typing import TextIO

from kon import config, find_workspace_config, get_config

from .core.types import StopReason, TextContent
from .events import (
    AgentEndEvent,
    CompactionEndEvent,
    CompactionWarningEvent,
    ErrorEvent,
    Event,
    LoopDetectedEvent,
    ToolApprovalEvent,
    TurnEndEvent,
)
from .llm.base import AuthMode
from .permissions import ApprovalResponse
from .runtime import ConversationRuntime
from .session_lock import SessionBusyError, headless_session_lock

_EXIT_CODES = {StopReason.STOP: 0, StopReason.ERROR: 1, StopReason.LENGTH: 3, StopReason.LOOP: 4}


def _exit_code(stop: StopReason) -> int:
    return _EXIT_CODES.get(stop, 1)


def resolve_prompt(prompt_arg: str, *, stdin: TextIO) -> str:
    if prompt_arg == "-":
        return stdin.read().strip()
    return prompt_arg.strip()


async def render_run(
    events: AsyncIterator[Event], *, out: TextIO | None = None, err: TextIO | None = None
) -> StopReason:
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    final_text = ""
    stop = StopReason.ERROR
    async for event in events:
        match event:
            case TurnEndEvent(assistant_message=msg) if msg is not None:
                text = "".join(p.text for p in msg.content if isinstance(p, TextContent)).strip()
                if text:
                    final_text = text
            case AgentEndEvent(stop_reason=stop_reason):
                stop = stop_reason
            case ErrorEvent(error=error):
                print(f"error: {error}", file=err)
            case CompactionWarningEvent(usage_percent=percent):
                # The % warning is the compaction/rotation event: the flush
                # prompt it delivers is what steers Continuation Recovery.
                print(f"context: {percent}% of window — pre-compaction warning", file=err)
            case CompactionEndEvent(tokens_before=tokens, aborted=aborted, reason=reason):
                if aborted:
                    print(f"compaction aborted ({reason})", file=err)
                else:
                    print(
                        f"compaction boundary (window rotated, ~{tokens} tokens archived)",
                        file=err,
                    )
            case LoopDetectedEvent(stopped=True, tool_name=name, repetitions=reps):
                print(
                    f"error: loop detected — '{name}' called {reps}x in a row with identical "
                    "arguments; agent stopped",
                    file=err,
                )
            case ToolApprovalEvent(tool_name=tool_name, future=future) if future is not None:
                future.set_result(ApprovalResponse.DENY)
                print(
                    f"error: {tool_name!r} requires approval, denied (non-interactive mode)",
                    file=err,
                )
            case _:
                pass
    if stop == StopReason.STOP and final_text:
        print(final_text, file=out)
    return stop


async def run_headless(
    *,
    prompt_arg: str,
    model: str | None,
    provider: str | None,
    api_key: str | None,
    base_url: str | None,
    openai_compat_auth_mode: AuthMode | None,
    anthropic_compat_auth_mode: AuthMode | None,
    extra_tools: list[str] | None,
    resume_session: str | None = None,
    continue_recent: bool = False,
) -> int:
    """Run one prompt non-interactively and exit.

    With ``resume_session`` / ``continue_recent`` the turn is appended to an
    existing session instead of starting an ephemeral one — the substrate for
    the isolated-self pattern (a cron-driven reflection session accumulating
    linear time). Isolation guarantees in this mode:

    - in the *main* workspace (no workspace config.toml) the session keeps
      its own file for its whole life (shard rotation is disabled, so a
      headless run can never take over the workspace's shared
      ``current.jsonl`` from a live interactive session);
    - in a *dedicated agent workspace* (a directory with its own workspace
      config.toml — "a workspace is an agent"), the session rotates into
      that workspace's own ``current.jsonl`` exactly like the interactive
      main session: compaction boundaries archive dated shards and the
      next run resumes ``current.jsonl``. Sub-agents resume like ``--main``
      does;
    - a cross-process lock makes a second concurrent headless resume of the
      same session fail cleanly instead of interleaving JSONL appends;
    - IPC is never started (``--main`` is rejected in the CLI for ``-p``).
    """
    resuming = resume_session is not None or continue_recent
    prompt = resolve_prompt(prompt_arg, stdin=sys.stdin)
    if not prompt:
        print("error: empty prompt", file=sys.stderr)
        return 2

    cfg = get_config()
    previous_permission_mode = cfg.permissions.mode
    # Headless can't show approval prompts; force auto in-memory for this run only.
    cfg.permissions.mode = "auto"

    try:
        initial_model = model or config.llm.default_model
        initial_provider = (
            provider
            if provider is not None
            else (config.llm.default_provider if model is None else None)
        )
        # The config's default_base_url is applied inside the runtime for the
        # default provider only; passing it here would misroute explicitly
        # selected models from other providers (e.g. openai-codex) to the
        # default provider's host.
        base = base_url or None
        thinking = config.llm.default_thinking_level
        openai_auth = openai_compat_auth_mode or config.llm.auth.openai_compat
        anthropic_auth = anthropic_compat_auth_mode or config.llm.auth.anthropic_compat

        from .tools import resolve_tools_async

        tools, tool_warnings = await resolve_tools_async(extra_tools=extra_tools)
        for message in tool_warnings:
            print(f"warning: {message}", file=sys.stderr)

        runtime = ConversationRuntime(
            cwd=os.getcwd(),
            model=initial_model,
            model_provider=initial_provider,
            api_key=api_key,
            base_url=base,
            thinking_level=thinking,
            tools=tools,
            openai_compat_auth_mode=openai_auth,
            anthropic_compat_auth_mode=anthropic_auth,
        )

        try:
            init = runtime.initialize(
                resume_session=resume_session, continue_recent=continue_recent
            )
            if init.provider_error:
                print(f"error: {init.provider_error}", file=sys.stderr)
                return 2
        except (FileNotFoundError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2

        session = runtime.session
        if session is None:
            print("error: agent initialization failed", file=sys.stderr)
            return 2

        # Isolation vs. resumable rotation:
        # - In the main workspace (no workspace config.toml) a headless
        #   session never rotates into the shared current.jsonl — its file is
        #   its fixed home (the isolated-self guarantee).
        # - In a dedicated agent workspace the session IS that workspace's
        #   main session: rotate into the workspace's own current.jsonl so
        #   the next headless run (-c / an Agent: cron dispatch) resumes it
        #   exactly like --main resumes the main session. Compaction,
        #   Continuation Recovery and vision/tool compaction are fully
        #   automatic either way — they run in the same agent loop.
        session.shard_on_compaction = find_workspace_config(runtime.cwd) is not None

        created_new_session = not resuming
        if created_new_session:
            # The operator needs the id once, to pin the cron to this session.
            print(f"session: {session.id}", file=sys.stderr)

        with ExitStack() as stack:
            if resuming and session.session_file is not None:
                try:
                    stack.enter_context(
                        headless_session_lock(session.session_file.parent, session.id)
                    )
                except SessionBusyError as e:
                    print(f"error: {e}", file=sys.stderr)
                    return 2
            try:
                agent = runtime.prepare_for_run()
            except Exception as e:
                print(f"error: {e}", file=sys.stderr)
                return 2
            if agent is None:
                print("error: agent initialization failed", file=sys.stderr)
                return 2

            code = _exit_code(await render_run(agent.run(prompt)))
            # Sub-agent / isolated-self runs must HOLD their session from the
            # very first dispatch, even when the run fails before the first
            # assistant message (bad key, provider down, rate limit at 3am).
            # Persistence normally waits for an assistant message to avoid
            # littering the sessions dir with aborted interactive turns; a
            # resumable headless run is the opposite case — the next dispatch
            # resumes this session (-c / -r <id>), so anchor the file now,
            # failed or not. Without this, a sub-agent workspace whose every
            # dispatch errors never writes a session file and every cron fire
            # re-initialises from scratch ("can initialise but not hold the
            # headless session").
            session.ensure_persisted()
            return code
    finally:
        cfg.permissions.mode = previous_permission_mode
