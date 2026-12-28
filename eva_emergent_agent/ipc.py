"""IPC — the socket surface, interface frozen (peel layer).

The Unix-socket JSONL protocol is CONTRACT: external companions — a
webui porch, an ``evaipc`` messenger client, a memory ledger — speak it.
The shell re-exports the runtime's IPC surface unchanged — protocol,
client, server, provenance — and the peel does not touch the wire until a
synthesis release says otherwise. Implementation home until the synthesis
moves it: ``kon.ipc`` (see ``docs/ipc.md``).
"""

from kon.ipc import (
    IncomingMessage,
    IPCClientError,
    IPCServer,
    ParseError,
    Subscription,
    compose_agent_prompt,
    discover_socket,
    error_response,
    get_socket_path,
    ok_response,
    parse_message,
    provenance_header,
    resolve_socket_dir,
    serialise_response,
)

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
