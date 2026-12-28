"""Inbound IPC server: a Unix domain socket that listens for newline-delimited
JSON messages and dispatches them to a handler callback.

The server is transport-only — it doesn't know about Eva, the chat log, or the
agent runner. Callers register a single async handler that receives
``IncomingMessage`` instances and returns a response payload dict. This makes
the server fully testable in isolation.

Bidirectional mode: when the handler returns a :class:`Subscription` (in
response to a client ``subscribe`` message), the connection stays open and is
registered as an event sink. ``publish()`` then pushes
``{"type": "event", ...}`` lines to every matching subscriber — Eva can send
messages upstream without the client polling.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import socket
import struct
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ..config import get_config
from .protocol import (
    IncomingMessage,
    IPCClientError,
    ParseError,
    Subscription,
    error_response,
    ok_response,
    parse_message,
    serialise_response,
)

HandlerResult = dict[str, Any] | Subscription
MessageHandler = Callable[[IncomingMessage], Awaitable[HandlerResult]]

#: Subscribers whose pending write buffer exceeds this are dropped (slow consumer).
_MAX_BUFFER_BYTES = 1_000_000


def peer_identity(writer: asyncio.StreamWriter) -> str | None:
    """SO_PEERCRED identity of the connected process: ``"user (pid N)"``.

    Used as the fallback ``principal`` for interrupts: socket permissions
    (0600 / agents-group 0660) are the auth, and the kernel-supplied
    credentials are the honest answer to "who interrupted" when the client
    doesn't identify itself. None wherever unavailable (non-Linux, closed
    transport) — identity is informative, never load-bearing.
    """
    try:
        sock = writer.get_extra_info("socket")
        if sock is None:
            return None
        raw = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
        pid, uid, _gid = struct.unpack("3i", raw)
        import pwd

        try:
            user = pwd.getpwuid(uid).pw_name
        except KeyError:
            user = f"uid:{uid}"
        return f"{user} (pid {pid})"
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def resolve_socket_dir(explicit: str | None = None) -> Path:
    """Resolve the directory where ``eva.sock`` lives.

    Priority: explicit argument → ``ipc.socket_dir`` config →
    ``$XDG_RUNTIME_DIR/eva`` → ``~/.cache/eva``.
    """
    if explicit:
        return Path(explicit)

    cfg = get_config()
    configured = cfg.ipc.socket_dir.strip()
    if configured:
        return Path(configured).expanduser()

    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if xdg:
        return Path(xdg) / "eva"

    return Path.home() / ".cache" / "eva"


def get_socket_path(explicit_dir: str | None = None) -> Path:
    return resolve_socket_dir(explicit_dir) / "eva.sock"


@dataclass(eq=False)
class _Subscriber:
    """A persistent event-stream connection (identity-hashed)."""

    writer: asyncio.StreamWriter
    events: frozenset[str] | None  # None = all events


class IPCServer:
    """A Unix domain socket server that parses JSON-line messages.

    Lifecycle::

        server = IPCServer(handler, socket_path)
        await server.start()      # bind + listen
        ...
        await server.stop()       # close + remove socket file

    The server uses one task per connection. Ordinary connections are
    short-lived: one request, one response, then close. This is the simplest
    contract for agents and scripts that just want to fire one message at Eva.

    Connections whose handler returns a ``Subscription`` switch to stream
    mode: they stay open and receive every event passed to ``publish()`` until
    the client disconnects or the server stops.
    """

    def __init__(
        self,
        handler: MessageHandler,
        socket_path: Path,
        *,
        mode: int = 0o600,
        group: str | None = None,
        max_subscribers: int = 16,
    ) -> None:
        self._handler = handler
        self._socket_path = socket_path
        self._mode = mode
        self._group = group or None
        self._max_subscribers = max(0, max_subscribers)
        self._server: asyncio.AbstractServer | None = None
        self._connections: set[asyncio.Task[None]] = set()
        self._subscribers: set[_Subscriber] = set()

    @property
    def socket_path(self) -> Path:
        return self._socket_path

    @property
    def subscriber_count(self) -> int:
        """Number of live event-stream subscribers."""
        return len(self._subscribers)

    async def start(self) -> None:
        self._socket_path.parent.mkdir(parents=True, exist_ok=True)
        # Remove stale socket from a previous crashed Eva
        if self._socket_path.exists():
            self._socket_path.unlink()

        self._server = await asyncio.start_unix_server(
            self._on_connect, path=str(self._socket_path)
        )
        # Restrict to the current user by default
        os.chmod(self._socket_path, self._mode)
        if self._group:
            self._apply_socket_group()

    def _apply_socket_group(self) -> None:
        """Hand the socket to a shared group: chgrp + chmod 0660.

        Tolerant by design: a missing group or a failed chown (not root, not
        a group member) logs a warning and leaves the socket user-private —
        the same graceful-ladder philosophy as ``resolve_socket_dir``. Socket
        permissions must never take the body down.
        """
        import grp

        group = self._group
        if not group:
            return
        try:
            gid = grp.getgrnam(group).gr_gid
            os.chown(self._socket_path, -1, gid)
            os.chmod(self._socket_path, 0o660)
        except Exception as e:
            print(
                f"ipc: could not set socket group {group!r} on "
                f"{self._socket_path} ({e}); keeping user-private socket",
                file=sys.stderr,
            )

    async def stop(self) -> None:
        # Cancel in-flight connections first: on Python 3.12+ wait_closed()
        # blocks until every handler finishes, and subscription connections
        # park in readline() until cancelled or the client hangs up.
        for task in list(self._connections):
            task.cancel()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        # Close event-stream subscribers; their read loops exit on EOF.
        for sub in list(self._subscribers):
            with contextlib.suppress(Exception):
                sub.writer.close()
        self._subscribers.clear()
        # Remove the socket file
        with contextlib.suppress(OSError):
            self._socket_path.unlink(missing_ok=True)

    async def _on_connect(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._connections.add(task)
        try:
            await self._handle_connection(reader, writer)
        except Exception:
            pass
        finally:
            if task is not None:
                self._connections.discard(task)
            with contextlib.suppress(Exception):
                writer.close()
                await writer.wait_closed()

    async def _handle_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        # Read one line. We don't keep-alive — one message per connection
        # keeps the protocol dead simple and matches how `eva ipc send` works.
        # (Subscriptions are the exception: see _handle_subscription.)
        try:
            line = await asyncio.wait_for(reader.readline(), timeout=10.0)
        except TimeoutError:
            writer.write(error_response("read timeout (10s)"))
            return

        if not line:
            writer.write(error_response("no message received"))
            return

        result = parse_message(line)
        if isinstance(result, ParseError):
            writer.write(error_response(result.reason))
            return

        msg = replace(result, peer=peer_identity(writer))

        try:
            outcome = await self._handler(msg)
        except IPCClientError as e:
            writer.write(error_response(str(e)))
            return
        except Exception as e:
            writer.write(error_response(f"handler error: {e}"))
            return

        if isinstance(outcome, Subscription):
            await self._handle_subscription(outcome, reader, writer)
            return

        writer.write(ok_response(**outcome))

    async def _handle_subscription(
        self, sub_result: Subscription, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        """Ack the subscription, then hold the connection open as an event sink."""
        if self._max_subscribers and len(self._subscribers) >= self._max_subscribers:
            writer.write(error_response(f"subscriber limit reached ({self._max_subscribers})"))
            return

        events = sub_result.events or None
        subscriber = _Subscriber(writer=writer, events=events)
        self._subscribers.add(subscriber)

        extra: dict[str, Any] = {"subscribed": True}
        if events is not None:
            extra["events"] = sorted(events)
        extra.update(sub_result.extra)
        writer.write(ok_response(**extra))
        with contextlib.suppress(Exception):
            await writer.drain()

        # Stream mode: hold the connection open until the client disconnects.
        # Inbound lines after subscribing are ignored — the stream is one-way.
        while True:
            line = await reader.readline()
            if not line:
                break
        self._subscribers.discard(subscriber)

    def publish(self, event: str, payload: dict[str, Any] | None = None) -> int:
        """Push one event to every matching subscriber. Returns delivered count.

        Dead or closing connections are pruned rather than allowed to raise —
        publishing must never take the agent loop down with a bad subscriber.
        Slow consumers whose write buffer exceeds ``max_buffer_bytes`` are
        dropped too (pub-sub style), so a stuck WebUI can't leak memory.
        """
        if not self._subscribers:
            return 0
        line = serialise_response({"type": "event", "event": event, **(payload or {})})
        delivered = 0
        for sub in list(self._subscribers):
            if sub.events is not None and event not in sub.events:
                continue
            try:
                if sub.writer.is_closing():
                    self._subscribers.discard(sub)
                    continue
                if sub.writer.transport.get_write_buffer_size() > _MAX_BUFFER_BYTES:
                    # Slow consumer — drop it rather than buffer unboundedly.
                    sub.writer.close()
                    self._subscribers.discard(sub)
                    continue
                sub.writer.write(line)
                delivered += 1
            except Exception:
                self._subscribers.discard(sub)
        return delivered


def discover_socket(explicit_dir: str | None = None) -> Path | None:
    """Return the path to a live Eva socket, or None.

    Currently just checks the canonical path; future versions could scan the
    socket dir for additional instances.
    """
    candidate = get_socket_path(explicit_dir)
    if candidate.exists() and candidate.is_socket():
        return candidate
    return None
