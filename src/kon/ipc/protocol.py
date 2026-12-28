"""Eva IPC protocol: parsing and serialisation for the polymorphic envelope.

Wire format is newline-delimited JSON. Each message is a JSON object with at
least a ``type`` field. Defined types:

- ``"message"`` — body fields ``prompt``, optional ``display``, optional
  ``priority`` (``"steer"`` | ``"pending"`` | ``"later"``, default
  ``"pending"``; ``later`` stores the message in ``INBOX.d/`` for the next
  later pulse instead of entering the context), optional ``req`` (bool) and
  ``timeout`` (seconds, only meaningful with ``req`` — see PRD-001 delivery
  semantics), optional ``sender`` and ``room`` (provenance strings — who is
  speaking and from where; composed into the agent-visible prompt as an
  ``[IPC ...]`` header, see :mod:`kon.ipc.provenance`)
- ``"status"`` — query agent busy/queue/context state
- ``"compact"`` — drive a manual LLM-boundary compaction (same code path
  as the TUI ``/compact``: summary generated via the configured compaction
  delegate). Refused with a structured error while the agent is mid-turn or
  a boundary is already in flight
- ``"newshard"`` — manual, LLM-free shard boundary (same code path as the
  TUI ``/newshard``). Optional body field ``summary`` (str) is carried
  forward verbatim as the boundary summary — the operator's or the agent's
  own words, no distillation. When Continuation Recovery is armed
  (``[compaction]`` ``recovery_filename`` / ``recovery_prose`` /
  ``recovery_prompt`` or ``on_overflow = "rotate"``), the recovery message
  (recovery-file read-back + identity file + identity trajectory) is
  injected after the rotation and the response carries
  ``recovery_injected: true``
- ``"compactvision"`` — manual, LLM-free vision compaction (the TUI
  ``/compactvision``): every image except the trailing ``keep`` (optional
  body field, int ≥ 0, default ``[vision].keep_last``) is redacted from the
  LLM context view and replaced by a loud placeholder. Runs regardless of
  ``[vision].max_images``; the session file keeps the base64
- ``"compacttools"`` — manual, LLM-free tool call compaction (the TUI
  ``/compacttools``): every tool result except the trailing ``keep``
  (optional body field, int ≥ 0, default ``[tool_compaction].keep_last``)
  is redacted from the LLM context view and replaced by a loud pointer.
  Runs regardless of ``[tool_compaction].max_chars``; the session file
  keeps the verbatim output
- ``"interrupt"`` — abort the running turn from outside the body: raises
  the same cancel flag the TUI's ESC raises. Optional body fields
  ``principal`` (str, who is interrupting — shown in the notice and the
  audit entry) and ``reason`` (str, free-form). The turn exits gracefully
  at the next tool-call boundary or stream read, the session file is
  persisted, and the agent sees ``[interrupted by <principal>]``
- ``"subscribe"`` — switch the connection into event-stream mode: Eva pushes
  agent events (``{"type": "event", "event": ...}`` lines) without polling.
  Optional ``events`` field lists the event names to receive (default all).

Responses are single-line JSON objects with ``ok: bool`` and optional ``error``
or status fields. The schema is intentionally minimal so future types can be
added without breaking older clients (the polymorphism).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Literal

MessagePriority = Literal["steer", "pending", "later"]
VALID_PRIORITIES: tuple[MessagePriority, ...] = ("steer", "pending", "later")


class IPCClientError(Exception):
    """Raised by handlers to reject a message with a clean wire error."""


@dataclass(frozen=True)
class Subscription:
    """Handler return marker: switch this connection into event-stream mode.

    ``events`` is a set of event names the subscriber wants, or ``None`` for
    all events. ``extra`` fields are merged into the subscribe acknowledgement.
    """

    events: frozenset[str] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IncomingMessage:
    """A successfully parsed inbound message.

    ``peer`` is filled in by the server (not the parser): the SO_PEERCRED
    identity of the connecting process (``"user (pid N)"``), or None when
    unavailable. Handlers use it as the fallback ``principal`` for
    interrupts so the audit entry names a real OS identity even when the
    client doesn't identify itself.
    """

    type: str
    raw: dict[str, Any]
    body: bytes
    peer: str | None = None

    @property
    def prompt(self) -> str | None:
        if self.type == "message":
            return str(self.raw.get("prompt", ""))
        return None

    @property
    def display(self) -> str | None:
        if self.type == "message":
            d = self.raw.get("display")
            return str(d) if d is not None else None
        return None

    @property
    def sender(self) -> str | None:
        """Self-declared caller identity ("webui", "cron", ...) — provenance."""
        if self.type != "message":
            return None
        s = self.raw.get("sender")
        return str(s) if isinstance(s, str) and s.strip() else None

    @property
    def room(self) -> str | None:
        """Where the message originates ("lounge", "bedroom", ...) — provenance."""
        if self.type != "message":
            return None
        r = self.raw.get("room")
        return str(r) if isinstance(r, str) and r.strip() else None

    @property
    def priority(self) -> MessagePriority:
        if self.type != "message":
            return "pending"
        p = self.raw.get("priority", "pending")
        return p if p in VALID_PRIORITIES else "pending"  # type: ignore[return-value]

    @property
    def req(self) -> bool:
        """REQ flag: wait for agent availability (PRD-001 delivery semantics)."""
        if self.type == "message":
            return bool(self.raw.get("req", False))
        return False

    @property
    def timeout(self) -> float | None:
        """Per-message wait timeout (seconds); None = use server default."""
        if self.type != "message":
            return None
        t = self.raw.get("timeout")
        return float(t) if t is not None else None

    @property
    def events(self) -> tuple[str, ...] | None:
        """Event-name filter for subscribe messages; None = all events."""
        if self.type != "subscribe":
            return None
        ev = self.raw.get("events")
        if not isinstance(ev, list) or not ev:
            return None
        return tuple(str(e) for e in ev)

    @property
    def summary(self) -> str | None:
        """Agent/operator-authored summary text for newshard messages."""
        if self.type != "newshard":
            return None
        s = self.raw.get("summary")
        return str(s) if s is not None else None

    @property
    def keep(self) -> int | None:
        """How many trailing images/results survive a compactvision/compacttools message."""
        if self.type not in ("compactvision", "compacttools"):
            return None
        k = self.raw.get("keep")
        return int(k) if isinstance(k, int) and not isinstance(k, bool) else None

    @property
    def principal(self) -> str | None:
        """Self-declared identity for interrupt messages (who is stopping us)."""
        if self.type != "interrupt":
            return None
        p = self.raw.get("principal")
        return str(p).strip() if isinstance(p, str) and p.strip() else None

    @property
    def reason(self) -> str | None:
        """Free-form reason carried by interrupt messages."""
        if self.type != "interrupt":
            return None
        r = self.raw.get("reason")
        return str(r).strip() if isinstance(r, str) and r.strip() else None


@dataclass(frozen=True)
class ParseError:
    reason: str


def parse_message(raw: bytes | str) -> IncomingMessage | ParseError:
    """Parse one newline-delimited JSON message.

    Returns ``IncomingMessage`` on success, or ``ParseError`` with a
    human-readable reason on failure. Reasons are deliberately specific so a
    caller can report them back over the wire.
    """
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return ParseError(reason="message must be UTF-8 decodable")
    else:
        text = raw

    text = text.strip()
    if not text:
        return ParseError(reason="empty message")

    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        return ParseError(reason=f"invalid JSON: {e.msg}")

    if not isinstance(data, dict):
        return ParseError(reason="top-level JSON must be an object")

    msg_type = data.get("type")
    if not isinstance(msg_type, str) or not msg_type:
        return ParseError(reason="missing or invalid 'type' field")

    if msg_type == "message":
        prompt = data.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return ParseError(reason="'prompt' field is required for type=message")
        priority = data.get("priority", "pending")
        if priority not in VALID_PRIORITIES:
            return ParseError(
                reason=f"'priority' must be one of {VALID_PRIORITIES}, got {priority!r}"
            )
        req = data.get("req", False)
        if not isinstance(req, bool):
            return ParseError(reason="'req' must be a boolean")
        timeout = data.get("timeout")
        if timeout is not None:
            if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
                return ParseError(reason="'timeout' must be a positive number of seconds")
            if not math.isfinite(timeout) or timeout <= 0:
                return ParseError(reason="'timeout' must be a positive number of seconds")
        for provenance_field in ("sender", "room"):
            value = data.get(provenance_field)
            if value is not None and not isinstance(value, str):
                return ParseError(reason=f"'{provenance_field}' must be a string for type=message")
    elif msg_type == "subscribe":
        events = data.get("events")
        if events is not None and (
            not isinstance(events, list)
            or not all(isinstance(e, str) and e.strip() for e in events)
        ):
            return ParseError(reason="'events' must be a list of non-empty event names")
    elif msg_type == "newshard":
        summary = data.get("summary")
        if summary is not None and not isinstance(summary, str):
            return ParseError(reason="'summary' must be a string for type=newshard")
    elif msg_type == "compactvision":
        keep = data.get("keep")
        if keep is not None and (isinstance(keep, bool) or not isinstance(keep, int) or keep < 0):
            return ParseError(
                reason="'keep' must be a non-negative integer for type=compactvision"
            )
    elif msg_type == "compacttools":
        keep = data.get("keep")
        if keep is not None and (isinstance(keep, bool) or not isinstance(keep, int) or keep < 0):
            return ParseError(reason="'keep' must be a non-negative integer for type=compacttools")
    elif msg_type == "interrupt":
        for field_name in ("principal", "reason"):
            value = data.get(field_name)
            if value is not None and not isinstance(value, str):
                return ParseError(reason=f"'{field_name}' must be a string for type=interrupt")
    # Unknown types are not fatal — forward compatibility. The dispatcher
    # decides whether to act on them.

    return IncomingMessage(type=msg_type, raw=data, body=text.encode("utf-8"))


def serialise_response(payload: dict[str, Any]) -> bytes:
    """Serialise a response object as one JSON line (with trailing newline)."""
    return (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")


def ok_response(**extra: Any) -> bytes:
    payload: dict[str, Any] = {"ok": True}
    payload.update(extra)
    return serialise_response(payload)


def error_response(reason: str) -> bytes:
    return serialise_response({"ok": False, "error": reason})
