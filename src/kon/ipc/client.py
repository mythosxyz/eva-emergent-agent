"""Minimal IPC client used by `eva ipc send` and external scripts.

Sends one newline-delimited JSON message, reads one response. No keep-alive,
no retries — dead simple. For event streams use `subscribe_stream` (PRD-001
bidirectional IPC): send one `subscribe` message, then receive pushed event
lines until Eva exits or you disconnect.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .protocol import error_response, parse_message, serialise_response
from .server import discover_socket


def build_send_payload(
    prompt: str,
    priority: str,
    display: str | None = None,
    *,
    req: bool = False,
    timeout: float | None = None,
    sender: str | None = None,
    room: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"type": "message", "prompt": prompt, "priority": priority}
    if display:
        payload["display"] = display
    if sender:
        payload["sender"] = sender
    if room:
        payload["room"] = room
    if req:
        payload["req"] = True
        if timeout is not None:
            payload["timeout"] = timeout
    return payload


def default_principal() -> str:
    """Best-effort identity for `eva ipc interrupt` when none is given.

    ``user@host`` — the operator's OS identity, so the agent's
    ``[interrupted by …]`` notice and the audit entry name someone real even
    when the caller doesn't pass ``--principal``.
    """
    import getpass
    import socket

    try:
        user = getpass.getuser()
    except (KeyError, OSError):
        user = "unknown"
    host = socket.gethostname()
    return f"{user}@{host}" if host else user


def build_interrupt_payload(
    principal: str | None = None, reason: str | None = None
) -> dict[str, Any]:
    payload: dict[str, Any] = {"type": "interrupt"}
    if principal:
        payload["principal"] = principal
    if reason:
        payload["reason"] = reason
    return payload


async def send_message(
    socket_path: Path, payload: dict[str, Any], *, timeout: float = 5.0
) -> dict[str, Any]:
    """Open one connection, send one payload, read one response, close.

    Returns the parsed response dict. Raises ``TimeoutError`` if the server
    doesn't respond within ``timeout``. REQ messages may legally hold the
    response open while Eva waits for the agent — size ``timeout`` to cover
    the requested wait.
    """
    line = serialise_response(payload)  # one JSON line
    reader, writer = await asyncio.open_unix_connection(str(socket_path))
    try:
        writer.write(line)
        await writer.drain()
        response_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
    finally:
        writer.close()
        await writer.wait_closed()

    if not response_line:
        return {"ok": False, "error": "no response from server"}

    try:
        return json.loads(response_line.decode("utf-8"))
    except json.JSONDecodeError as e:
        return {"ok": False, "error": f"invalid response JSON: {e.msg}"}


async def send_status(socket_path: Path, *, timeout: float = 5.0) -> dict[str, Any]:
    """Query status. Returns the server's response dict."""
    return await send_message(socket_path, {"type": "status"}, timeout=timeout)


async def send_interrupt(
    socket_path: Path,
    principal: str | None = None,
    reason: str | None = None,
    *,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Abort the agent's running turn (the remote ESC)."""
    return await send_message(
        socket_path, build_interrupt_payload(principal, reason), timeout=timeout
    )


async def subscribe_stream(
    socket_path: Path,
    events: Sequence[str] | None = None,
    *,
    on_event: Callable[[dict[str, Any]], None],
    ack_timeout: float = 5.0,
) -> dict[str, Any]:
    """Subscribe to Eva events and invoke ``on_event`` for each pushed line.

    Blocks until the stream ends (Eva shut down or the connection dropped),
    then returns the subscribe acknowledgement. Lines that aren't valid JSON
    objects are skipped rather than fatal.
    """
    payload: dict[str, Any] = {"type": "subscribe"}
    if events:
        payload["events"] = [e for e in events if e]

    reader, writer = await asyncio.open_unix_connection(str(socket_path))
    try:
        writer.write(serialise_response(payload))
        await writer.drain()

        ack_line = await asyncio.wait_for(reader.readline(), timeout=ack_timeout)
        if not ack_line:
            return {"ok": False, "error": "no ack from server"}
        try:
            ack = json.loads(ack_line.decode("utf-8"))
        except json.JSONDecodeError:
            return {"ok": False, "error": "invalid ack from server"}
        if not isinstance(ack, dict) or not ack.get("ok"):
            return ack if isinstance(ack, dict) else {"ok": False, "error": "invalid ack"}

        while True:
            line = await reader.readline()
            if not line:
                return ack
            try:
                event = json.loads(line.decode("utf-8"))
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                on_event(event)
    finally:
        writer.close()
        await writer.wait_closed()


def resolve_send_socket(explicit: str | None = None) -> Path:
    """Find a socket to send to. Raises FileNotFoundError if none."""
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise FileNotFoundError(f"socket not found: {path}")
        return path
    found = discover_socket()
    if found is None:
        raise FileNotFoundError(
            "no Eva socket found. Is Eva running with --main (or ipc.enabled = true)?"
        )
    return found


# Re-export for tests
__all__ = [
    "build_interrupt_payload",
    "build_send_payload",
    "default_principal",
    "discover_socket",
    "error_response",
    "parse_message",
    "resolve_send_socket",
    "send_interrupt",
    "send_message",
    "send_status",
    "subscribe_stream",
]
