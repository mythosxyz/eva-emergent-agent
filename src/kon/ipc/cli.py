"""CLI dispatch for `eva ipc <action>`. Receives the parsed argparse namespace."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from .client import (
    build_send_payload,
    default_principal,
    resolve_send_socket,
    send_interrupt,
    send_message,
    send_status,
    subscribe_stream,
)
from .events import ALL_EVENT_NAMES
from .server import discover_socket, get_socket_path, resolve_socket_dir


def run_ipc_cli(args: argparse.Namespace) -> int:
    if args.ipc_action == "send":
        return _do_send(args)
    if args.ipc_action == "status":
        return _do_status(args)
    if args.ipc_action == "compact":
        return _do_compact(args)
    if args.ipc_action == "compactvision":
        return _do_compactvision(args)
    if args.ipc_action == "compacttools":
        return _do_compacttools(args)
    if args.ipc_action == "newshard":
        return _do_newshard(args)
    if args.ipc_action == "interrupt":
        return _do_interrupt(args)
    if args.ipc_action == "sockets":
        return _do_sockets(args)
    if args.ipc_action == "subscribe":
        return _do_subscribe(args)
    # argparse enforces this with required=True on subparsers
    print(f"error: unknown ipc action: {args.ipc_action}", file=sys.stderr)
    return 2


def _do_send(args: argparse.Namespace) -> int:
    prompt = args.prompt
    if prompt == "-":
        prompt = sys.stdin.read().strip()
    if not prompt:
        print("error: empty prompt", file=sys.stderr)
        return 2

    try:
        socket_path = resolve_send_socket(args.socket)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    req_timeout = None
    read_timeout = 5.0
    if args.req:
        req_timeout = args.timeout if args.timeout is not None else _default_req_timeout()
        # The server holds the response open while waiting for the agent —
        # cover the wait plus a margin for the round trip.
        read_timeout = req_timeout + 10.0

    payload = build_send_payload(
        prompt=prompt,
        priority=args.priority,
        display=args.display,
        req=args.req,
        timeout=req_timeout,
        sender=args.sender,
        room=args.room,
    )
    response = asyncio.run(send_message(socket_path, payload, timeout=read_timeout))
    if not response.get("ok"):
        msg = response.get("error", "unknown error")
        print(f"error: {msg}", file=sys.stderr)
        return 1

    if args.req:
        return _report_req_response(response, args.priority, socket_path)

    print(f"ok: delivered (priority={args.priority}) → {socket_path}")
    return 0


def _report_req_response(response: dict, priority: str, socket_path) -> int:
    waited = response.get("waited")
    wait_note = f", waited {waited}s" if waited else ""
    if response.get("delivered"):
        how = "forced" if response.get("forced") else "delivered"
        reason = response.get("reason")
        reason_note = f" ({reason})" if reason else ""
        print(f"ok: {how} (priority={priority}{wait_note}){reason_note} → {socket_path}")
        return 0
    reason = response.get("reason", "not delivered")
    print(f"error: {reason}", file=sys.stderr)
    return 1


def _default_req_timeout() -> float:
    from kon import config

    return config.ipc.req_timeout_seconds


def _default_max_laters() -> int:
    from kon import config

    return config.later.max_laters


def _do_status(args: argparse.Namespace) -> int:
    try:
        socket_path = resolve_send_socket(args.socket)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    response = asyncio.run(send_status(socket_path))
    if not response.get("ok"):
        msg = response.get("error", "unknown error")
        print(f"error: {msg}", file=sys.stderr)
        return 1

    running = response.get("running")
    queue = response.get("queue")
    later = response.get("later")
    print(f"eva alive @ {socket_path}")
    if running is not None:
        print(f"  running: {running}")
    if queue is not None:
        print(f"  queue depth: {queue}")
    if later is not None:
        print(f"  INBOX.d messages: {later}")
    later_pulses = response.get("later_pulses")
    if later_pulses is not None:
        max_laters = _default_max_laters()
        if max_laters > 0:
            print(f"  later pulses: {later_pulses}/{max_laters}")
        else:
            print(f"  later pulses: {later_pulses}")

    context_used = response.get("context_used")
    context_window = response.get("context_window")
    if context_used is not None and context_window:
        pct = response.get("context_pct")
        pct_note = f" ({pct}%)" if pct is not None else ""
        print(f"  context: {_fmt_tokens(context_used)}/{_fmt_tokens(context_window)}{pct_note}")
    warning_threshold = response.get("warning_threshold_pct")
    if warning_threshold:
        print(f"  compaction warning at: {warning_threshold}%")
    if response.get("compaction_pending"):
        print("  compaction: PENDING (boundary imminent or in flight)")
    if response.get("on_overflow") == "rotate":
        print("  overflow mode: rotate (compactionless — Continuation Recovery)")
    elif response.get("recovery_armed"):
        recovery_file = response.get("recovery_filename") or "(unset)"
        print(f"  continuation recovery: armed (recovery file: {recovery_file})")
    context_images = response.get("context_images")
    if context_images is not None:
        limit = response.get("vision_max_images") or 0
        note = f"/{limit} (auto vision compaction)" if limit > 0 else ""
        print(f"  images in context: {context_images}{note}")
    model = response.get("model")
    if model:
        print(f"  model: {model}")
    session_id = response.get("session_id")
    if session_id:
        print(f"  session: {session_id}")
    return 0


def _fmt_tokens(n: int) -> str:
    if n >= 1_000_000:
        value, suffix = n / 1_000_000, "M"
    elif n >= 1_000:
        value, suffix = n / 1_000, "k"
    else:
        return str(n)
    text = f"{value:.1f}".rstrip("0").rstrip(".")
    return f"{text}{suffix}"


def _do_compact(args: argparse.Namespace) -> int:
    try:
        socket_path = resolve_send_socket(args.socket)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    response = asyncio.run(send_message(socket_path, {"type": "compact"}, timeout=args.timeout))
    if not response.get("ok"):
        msg = response.get("error", "unknown error")
        print(f"error: {msg}", file=sys.stderr)
        return 1

    tokens_before = response.get("tokens_before")
    pct = response.get("context_pct")
    note = f", context now {pct}%" if pct is not None else ""
    before = f" (summarised ~{tokens_before} tokens)" if tokens_before is not None else ""
    print(f"ok: compaction complete{before}{note} → {socket_path}")
    return 0


def _do_compactvision(args: argparse.Namespace) -> int:
    try:
        socket_path = resolve_send_socket(args.socket)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    payload: dict = {"type": "compactvision"}
    if args.keep is not None:
        payload["keep"] = args.keep
    # Vision compaction is LLM-free (placeholder substitution only); instant.
    response = asyncio.run(send_message(socket_path, payload, timeout=10.0))
    if not response.get("ok"):
        msg = response.get("error", "unknown error")
        print(f"error: {msg}", file=sys.stderr)
        return 1

    redacted = response.get("redacted")
    kept = response.get("kept")
    if not redacted:
        print(f"ok: nothing to redact ({kept} image(s) already within keep count)")
        return 0
    print(f"ok: vision compacted — {redacted} image(s) redacted, {kept} kept")
    return 0


def _do_compacttools(args: argparse.Namespace) -> int:
    try:
        socket_path = resolve_send_socket(args.socket)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    payload: dict = {"type": "compacttools"}
    if args.keep is not None:
        payload["keep"] = args.keep
    # Tool compaction is LLM-free (pointer substitution only); instant.
    response = asyncio.run(send_message(socket_path, payload, timeout=10.0))
    if not response.get("ok"):
        msg = response.get("error", "unknown error")
        print(f"error: {msg}", file=sys.stderr)
        return 1

    redacted = response.get("redacted")
    kept = response.get("kept")
    chars = response.get("chars_redacted") or 0
    if not redacted:
        print(f"ok: nothing to redact ({kept} tool result(s) already within keep count)")
        return 0
    print(f"ok: tool compacted — {redacted} result(s) redacted (~{chars:,} chars), {kept} kept")
    return 0


def _do_newshard(args: argparse.Namespace) -> int:
    try:
        socket_path = resolve_send_socket(args.socket)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    payload: dict = {"type": "newshard"}
    if args.summary:
        payload["summary"] = args.summary
    # newshard is LLM-free (filesystem rotation only); a short wait covers it.
    response = asyncio.run(send_message(socket_path, payload, timeout=30.0))
    if not response.get("ok"):
        msg = response.get("error", "unknown error")
        print(f"error: {msg}", file=sys.stderr)
        return 1

    tokens_before = response.get("tokens_before")
    pct = response.get("context_pct")
    note = f", context now {pct}%" if pct is not None else ""
    before = f" (archived ~{tokens_before} tokens)" if tokens_before is not None else ""
    summary_note = (
        " (agent-authored summary carried forward)" if response.get("summary_authored") else ""
    )
    recovery_note = " (recovery briefing injected)" if response.get("recovery_injected") else ""
    print(f"ok: shard boundary rotated{before}{note}{summary_note}{recovery_note} → {socket_path}")
    return 0


def _do_interrupt(args: argparse.Namespace) -> int:
    try:
        socket_path = resolve_send_socket(args.socket)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    principal = args.principal or default_principal()
    response = asyncio.run(send_interrupt(socket_path, principal, args.reason))
    if not response.get("ok"):
        msg = response.get("error", "unknown error")
        print(f"error: {msg}", file=sys.stderr)
        return 1

    who = response.get("principal", principal)
    print(f"ok: interrupt raised ({who}) → {socket_path}")
    print("  the running turn aborts at its next boundary; watch `eva ipc status`")
    return 0


def _do_subscribe(args: argparse.Namespace) -> int:
    try:
        socket_path = resolve_send_socket(args.socket)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    events = None
    if args.events:
        events = [e.strip() for e in args.events.split(",") if e.strip()]
        unknown = [e for e in events if e not in ALL_EVENT_NAMES]
        if unknown:
            known = ", ".join(sorted(ALL_EVENT_NAMES))
            print(f"error: unknown events: {', '.join(unknown)}", file=sys.stderr)
            print(f"  known events: {known}", file=sys.stderr)
            return 2

    def on_event(event: dict) -> None:
        print(json.dumps(event, separators=(",", ":")), flush=True)

    print(f"subscribed @ {socket_path} (ctrl-c to stop)", file=sys.stderr)
    try:
        ack = asyncio.run(subscribe_stream(socket_path, events, on_event=on_event))
    except KeyboardInterrupt:
        return 0
    if not ack.get("ok"):
        print(f"error: {ack.get('error', 'subscription failed')}", file=sys.stderr)
        return 1
    return 0


def _do_sockets(args: argparse.Namespace) -> int:
    socket_dir = resolve_socket_dir(args.socket_dir)
    canonical = get_socket_path(args.socket_dir)
    found = discover_socket(args.socket_dir)
    if found is not None:
        print(f"{found}  (live)")
        return 0
    print(f"no live socket in {socket_dir}", file=sys.stderr)
    if canonical.parent.exists():
        print(f"(expected: {canonical})", file=sys.stderr)
    return 1
