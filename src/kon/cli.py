import argparse
import asyncio
import sys

from kon import config

from .llm import PROVIDER_API_BY_NAME
from .version import VERSION


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Eva")
    parser.add_argument("--model", "-m", help="Model to use")
    parser.add_argument("--provider", choices=sorted(PROVIDER_API_BY_NAME), help="Provider to use")
    parser.add_argument(
        "--prompt",
        "-p",
        nargs="?",
        const="-",
        default=None,
        help="Run a single prompt non-interactively, then exit "
        "(omit the value or pipe stdin to read the prompt from stdin). "
        "Combine with -c/-r to append the turn to that session instead of "
        "starting an ephemeral one (the isolated-self pattern)",
    )
    parser.add_argument("--api-key", "-k", help="API key")
    parser.add_argument("--base-url", "-u", help="Base URL for API")
    parser.add_argument(
        "--openai-compat-auth",
        choices=("auto", "required", "none"),
        help="Auth mode for OpenAI-compatible endpoints",
    )
    parser.add_argument(
        "--anthropic-compat-auth",
        choices=("auto", "required", "none"),
        help="Auth mode for Anthropic-compatible endpoints",
    )
    parser.add_argument(
        "--insecure-skip-verify",
        action="store_true",
        help="Skip TLS verification (e.g. self-signed certs on local providers)",
    )
    parser.add_argument(
        "--continue",
        "-c",
        action="store_true",
        dest="continue_recent",
        help="Resume the most recent session",
    )
    parser.add_argument(
        "--main",
        action="store_true",
        dest="main",
        help="Resume the Main session (defined in [main] config); auto-enables IPC",
    )
    parser.add_argument(
        "--resume",
        "-r",
        dest="resume_session",
        help="Resume a specific session by ID (full or unique prefix)",
    )
    parser.add_argument(
        "--register-skills",
        action="store_true",
        dest="register_skills",
        help="Register skills as slash commands even without register_cmd in their "
        "frontmatter (treated as 'only'; see also KON_AUTO_REGISTER_SKILLS)",
    )
    parser.add_argument("--version", action="version", version=f"eva {VERSION}")
    parser.add_argument(
        "--extra-tools", help="Comma-separated extra tools to enable (e.g. web_search,web_fetch)"
    )

    subparsers = parser.add_subparsers(dest="subcommand")
    ipc_parser = subparsers.add_parser(
        "ipc", help="Send a message to the Main Eva via IPC (see `eva ipc --help`)"
    )
    _build_ipc_subparser(ipc_parser)

    onboard_parser = subparsers.add_parser(
        "onboard", help="Onboarding utilities (see `eva onboard --help`)"
    )
    _build_onboard_subparser(onboard_parser)

    cron_parser = subparsers.add_parser("cron", help="CRON.md utilities (see `eva cron --help`)")
    _build_cron_subparser(cron_parser)

    subparsers.add_parser(
        "serve",
        help="Run the [publish] HTTP server (OpenAI + ACP endpoints for published "
        "personas) until interrupted",
    )

    acp_parser = subparsers.add_parser(
        "acp",
        help="Run an Agent Client Protocol (ACP) agent over stdio, backed by a "
        "published persona (spawned by ACP clients like Zed)",
    )
    acp_parser.add_argument(
        "--persona",
        default="",
        metavar="NAME",
        help="The persona to serve (must have publish_acp = true). Required only "
        "when several personas are ACP-published",
    )

    return parser


def _build_ipc_subparser(ipc_parser: argparse.ArgumentParser) -> None:
    ipc_sub = ipc_parser.add_subparsers(dest="ipc_action", required=True)

    send = ipc_sub.add_parser("send", help="Send a message to the Main Eva")
    send.add_argument("prompt", help="Prompt text. Use '-' to read from stdin.")
    send.add_argument(
        "--priority",
        choices=("steer", "pending", "later"),
        default="pending",
        help="Delivery priority (default: pending). later stores the message "
        "in INBOX.d/ and announces it at the next later pulse",
    )
    send.add_argument(
        "--display",
        default=None,
        help="Optional display text shown in the chat log (defaults to prompt)",
    )
    send.add_argument(
        "--sender",
        default=None,
        help='Optional caller identity ("cron", "pipeline", ...) — composed into '
        "the agent-visible prompt as an [IPC ...] provenance header",
    )
    send.add_argument(
        "--room",
        default=None,
        help='Optional origin room ("lounge", "bedroom", ...) — composed into '
        "the agent-visible prompt as an [IPC ...] provenance header",
    )
    send.add_argument(
        "--req",
        action="store_true",
        help="Wait for agent availability: deliver into a fresh run; on timeout "
        "steer/pending deliver anyway (force-steer/force-enqueue). later ignores "
        "the wait: it is stored in INBOX.d/ immediately",
    )
    send.add_argument(
        "--timeout",
        type=float,
        default=None,
        metavar="SECONDS",
        help="REQ wait timeout (default: ipc.req_timeout_seconds from config, 30s)",
    )
    send.add_argument("--socket", default=None, help="Override socket path")

    status = ipc_sub.add_parser("status", help="Query Main Eva's status")
    status.add_argument("--socket", default=None, help="Override socket path")

    compact = ipc_sub.add_parser(
        "compact",
        help="Trigger a manual compaction boundary (LLM summary via the compaction delegate)",
    )
    compact.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        metavar="SECONDS",
        help="Read timeout while the boundary runs (default 600s; compaction runs an LLM summary)",
    )
    compact.add_argument("--socket", default=None, help="Override socket path")

    compactvision = ipc_sub.add_parser(
        "compactvision", help="Redact old images from the context (LLM-free; keeps the last N)"
    )
    compactvision.add_argument(
        "--keep",
        type=int,
        default=None,
        metavar="N",
        help="How many of the most recent images to keep (default: vision.keep_last)",
    )
    compactvision.add_argument("--socket", default=None, help="Override socket path")

    compacttools = ipc_sub.add_parser(
        "compacttools",
        help="Redact old tool outputs from the context (LLM-free; keeps the last N)",
    )
    compacttools.add_argument(
        "--keep",
        type=int,
        default=None,
        metavar="N",
        help="How many recent tool results to keep (default: tool_compaction.keep_last)",
    )
    compacttools.add_argument("--socket", default=None, help="Override socket path")

    newshard = ipc_sub.add_parser(
        "newshard", help="Rotate to a new shard now (LLM-free; optional agent-authored summary)"
    )
    newshard.add_argument(
        "summary",
        nargs="?",
        default=None,
        help="Summary carried forward verbatim as the boundary summary (the agent's own words)",
    )
    newshard.add_argument("--socket", default=None, help="Override socket path")

    interrupt = ipc_sub.add_parser(
        "interrupt", help="Abort the agent's running turn (the remote ESC)"
    )
    interrupt.add_argument(
        "--principal",
        default=None,
        metavar="WHO",
        help="Who is interrupting (shown as '[interrupted by WHO]' and recorded in the "
        "audit entry; default: user@host)",
    )
    interrupt.add_argument(
        "--reason", default=None, help="Free-form reason recorded in the audit entry"
    )
    interrupt.add_argument("--socket", default=None, help="Override socket path")

    subscribe = ipc_sub.add_parser(
        "subscribe", help="Stream live agent events as JSONL (ctrl-c to stop)"
    )
    subscribe.add_argument(
        "--events",
        default=None,
        metavar="NAMES",
        help="Comma-separated event filter (default: all). E.g. agent_end,tool_start,agent_idle",
    )
    subscribe.add_argument("--socket", default=None, help="Override socket path")

    sockets = ipc_sub.add_parser("sockets", help="List known Eva sockets")
    sockets.add_argument("--socket-dir", default=None, help="Override socket directory")


def _build_cron_subparser(cron_parser: argparse.ArgumentParser) -> None:
    cron_sub = cron_parser.add_subparsers(dest="cron_action", required=True)

    tick = cron_sub.add_parser(
        "tick",
        help="Fire due Agent: jobs from CRON.md headlessly — the clock for host "
        "crontabs when the Main TUI is down (e.g. `30 3 * * * cd /path && eva cron tick`)",
    )
    tick.add_argument(
        "--dir",
        default=None,
        metavar="PATH",
        help="Search for CRON.md from PATH instead of the working directory",
    )


def _build_onboard_subparser(onboard_parser: argparse.ArgumentParser) -> None:
    onboard_sub = onboard_parser.add_subparsers(dest="onboard_action", required=True)

    migrate = onboard_sub.add_parser(
        "migrate", help="Migrate legacy monolithic session files to the sharded format"
    )
    migrate.add_argument(
        "targets",
        nargs="*",
        default=[],
        help="Migration target, e.g. `kon sessions` (legacy kon/eva session files)",
    )
    migrate.add_argument(
        "--dry-run", action="store_true", help="Show the migration plan without writing"
    )
    migrate.add_argument(
        "--dir",
        default=None,
        help=(
            "Sessions directory to migrate (a workspace sessions dir or the sessions root). "
            "Default: every workspace under the config sessions root."
        ),
    )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.prompt is not None and args.main:
        parser.error(
            "--main is not supported with -p/--prompt: the main session is the interactive "
            "identity; run the isolated self against its own session (-r) instead"
        )

    if sum(1 for f in (args.continue_recent, args.main, bool(args.resume_session)) if f) > 1:
        parser.error("-c/--continue, -r/--resume, and --main are mutually exclusive")

    if args.main:
        _apply_main(args, parser)

    if args.insecure_skip_verify:
        config.llm.tls.insecure_skip_verify = True

    # CLI flag wins; fall back to config-file default if neither set.
    if not args.api_key and config.llm.default_api_key:
        args.api_key = config.llm.default_api_key

    if args.prompt is None:
        from .context.skills import resolve_auto_register, set_auto_register

        if resolve_auto_register(args.register_skills):
            set_auto_register(True)

    extra_tools = (
        [t.strip() for t in args.extra_tools.split(",") if t.strip()] if args.extra_tools else None
    )

    if args.subcommand == "ipc":
        from .ipc.cli import run_ipc_cli

        raise SystemExit(run_ipc_cli(args))

    if args.subcommand == "onboard":
        from .onboard import run_onboard

        raise SystemExit(run_onboard(args))

    if args.subcommand == "cron":
        from .cron_tick import run_cron_tick

        raise SystemExit(run_cron_tick(cwd=args.dir))

    if args.subcommand == "serve":

        async def _serve() -> int:
            from .mcp import shutdown_mcp
            from .publish import PublishServer, publish_enabled

            if not publish_enabled():
                print(
                    "error: nothing to serve — set [publish] enabled = true and mark at "
                    "least one persona publish_openai / publish_acp = true",
                    file=sys.stderr,
                )
                return 1
            server = PublishServer()
            await server.start()
            print(f"publish server on {server.url}", file=sys.stderr)
            try:
                await asyncio.Event().wait()
            finally:
                await server.stop()
                await shutdown_mcp()
            return 0

        raise SystemExit(asyncio.run(_serve()))

    if args.subcommand == "acp":
        from .acp import serve_acp_stdio

        raise SystemExit(asyncio.run(serve_acp_stdio(args.persona)))

    if args.prompt is not None:
        from .headless import run_headless

        raise SystemExit(
            asyncio.run(
                run_headless(
                    prompt_arg=args.prompt,
                    model=args.model,
                    provider=args.provider,
                    api_key=args.api_key,
                    base_url=args.base_url,
                    openai_compat_auth_mode=args.openai_compat_auth,
                    anthropic_compat_auth_mode=args.anthropic_compat_auth,
                    extra_tools=extra_tools,
                    resume_session=args.resume_session,
                    continue_recent=args.continue_recent,
                )
            )
        )

    from .ui.launch import run_tui

    run_tui(args, extra_tools=extra_tools)


def _apply_main(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Translate --main into --continue / --resume against the configured workspace."""
    import os

    main_cfg = config.main
    workspace = main_cfg.workspace.strip()
    if workspace:
        try:
            os.chdir(workspace)
        except OSError as e:
            parser.error(f"--main: cannot enter workspace {workspace!r}: {e}")
        # The workspace may carry its own config.toml ("a workspace is an
        # agent"): drop the config cached from the launch directory so the
        # main workspace's overrides apply to this session.
        from .config import reset_config

        reset_config()

    if main_cfg.session_id.strip():
        args.resume_session = main_cfg.session_id.strip()
        args.continue_recent = False
    else:
        args.continue_recent = True

    if not config.ipc.enabled:
        config.ipc.enabled = True


if __name__ == "__main__":
    main()
