"""IPC provenance: the receipts that ride an inbound message into the agent.

The TUI has always enjoyed provenance — the ``display`` string ("Lounge",
"Office", "WebUI") shows in the chat log — but the agent never saw it: only
the raw ``prompt`` entered the context. That asymmetry is the bug this module
fixes: the sender's identity is composed into the agent-visible
prompt, so the body knows who knocked, not just what they said.

Grammar — one header line prepended to the prompt:

    [IPC from Lounge · room lounge]
    <the actual prompt>

- ``sender`` — the caller's self-declared identity (``sender`` wire field).
  Falls back to ``display`` when no sender is given: every existing client
  (the porch, the office, ``eva ipc send --display``) already names itself
  that way, so old clients gain provenance without a protocol bump.
- ``room`` — the place the message originates from (``room`` wire field;
  the porch sends ``lounge`` / ``bedroom`` / ``office`` / ``inbox``). A
  PresenceTag says who; the room says where.
- ``peer`` — the kernel's SO_PEERCRED receipt (``"user (pid N)"``). It rides
  ONLY when nothing else identifies the caller: the one receipt a client
  cannot forge is the fallback of last resort, never noise on top of a
  declared identity.

A message with no provenance at all (no sender, display, room, or peer) is
delivered verbatim — the header is never an empty ritual.
"""

from __future__ import annotations


def _clean(value: str | None) -> str | None:
    """Strip a provenance field; None/blank collapses to None."""
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def provenance_header(
    sender: str | None = None,
    room: str | None = None,
    peer: str | None = None,
    display: str | None = None,
) -> str | None:
    """Build the ``[IPC ...]`` header line, or None when nothing is known.

    Parts join with ``·`` in declaration order: who (sender, else display),
    where (room), and the kernel receipt (peer, fallback-only).
    """
    parts: list[str] = []
    who = _clean(sender) or _clean(display)
    if who:
        parts.append(f"from {who}")
    room_clean = _clean(room)
    if room_clean:
        parts.append(f"room {room_clean}")
    peer_clean = _clean(peer)
    if peer_clean and not parts:
        # No self-declared identity anywhere — the kernel's receipt is the
        # only provenance left, so it leads instead of being dropped.
        parts.append(f"peer {peer_clean}")
    if not parts:
        return None
    return "[IPC " + " · ".join(parts) + "]"


def compose_agent_prompt(
    prompt: str,
    sender: str | None = None,
    room: str | None = None,
    peer: str | None = None,
    display: str | None = None,
) -> str:
    """Prepend the provenance header to the agent-visible prompt.

    The TUI-facing ``display`` stays untouched (the chat log already shows
    it); only what the AGENT sees gains the receipt. With no provenance
    fields at all the prompt returns unchanged.
    """
    header = provenance_header(sender=sender, room=room, peer=peer, display=display)
    if header is None:
        return prompt
    return f"{header}\n{prompt}"
