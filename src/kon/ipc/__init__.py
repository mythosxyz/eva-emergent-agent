"""Eva IPC: Unix socket server, JSONL protocol, and `eva ipc` CLI client.

When enabled (``ipc.enabled`` or ``--main``), Eva listens on a Unix domain
socket (``eva.sock``) and speaks newline-delimited JSON with any local
process. Communication is bidirectional (PRD-001):

- Downstream (client → Eva): send prompts with three priority levels —
  ``steer`` (interrupt the active run), ``pending`` (queue for the next
  run), ``later`` (store as one file per message in ``INBOX.d/``; the count
  is announced at the next later pulse). ``req: true`` messages wait for
  agent availability before delivery. ``compact`` and ``newshard`` drive
  the manual compaction boundaries remotely (the exact TUI code paths),
  ``interrupt`` aborts the running turn (the remote ESC — same cancel flag,
  same graceful exit, plus an audit entry naming who interrupted), and
  ``status`` reports the context snapshot (usage, window, warning
  threshold, pending boundary, session, model) alongside queue state.
- Upstream (Eva → client): ``subscribe`` switches a connection into
  event-stream mode; Eva pushes agent lifecycle events, busy/idle
  transitions, IPC message receipts, and compaction boundary transitions
  (``compaction_warning`` / ``compaction_start`` / ``compaction_complete``)
  without polling.
"""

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
from .provenance import compose_agent_prompt, provenance_header
from .server import IPCServer, discover_socket, get_socket_path, resolve_socket_dir

__all__ = [
    "IPCClientError",
    "IPCServer",
    "IncomingMessage",
    "ParseError",
    "Subscription",
    "compose_agent_prompt",
    "discover_socket",
    "error_response",
    "get_socket_path",
    "ok_response",
    "parse_message",
    "provenance_header",
    "resolve_socket_dir",
    "serialise_response",
]
