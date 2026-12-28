"""INBOX.d — bounded on-disk storage for [LATER] messages.

Messages sent with ``ipc priority later`` (and anything else that defers
delivery until the agent is idle) are stored as one file per message inside
an ``INBOX.d/`` directory next to the workspace root:

    workspace/
    ├── INBOX.d/
    │   ├── 2026-08-25-15-30-00.md
    │   └── 2026-08-25-16-00-05.md

Each file holds exactly one message (the raw text). Nothing is injected into
the agent's context on arrival: the LATER pulse announces only the *count* of
messages, and the agent discovers the content if needed. Storage is therefore
bounded by the filesystem, not by the context window.

Discovery walks cwd up to git root (or home), like HEARTBEAT.md / CRON.md.
"""

from __future__ import annotations

import re
from pathlib import Path

INBOX_DIR_NAME = "INBOX.d"

_MESSAGE_FILENAME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}(-\d+)?\.md$")


def _find_git_root(start: Path) -> Path | None:
    current = start
    while True:
        if (current / ".git").is_dir():
            return current
        parent = current.parent
        if parent == current:
            return None
        current = parent


def _get_stop_directory(cwd: Path) -> Path:
    git_root = _find_git_root(cwd)
    if git_root:
        return git_root
    home = Path.home()
    try:
        cwd.relative_to(home)
        return home
    except ValueError:
        return cwd


def find_inbox_dir(cwd: str | None = None) -> Path | None:
    """Return the first existing INBOX.d directory in the cwd→ancestor walk."""
    resolved_cwd = (Path(cwd) if cwd else Path.cwd()).resolve()
    stop_dir = _get_stop_directory(resolved_cwd)

    current = resolved_cwd
    while True:
        candidate = current / INBOX_DIR_NAME
        if candidate.is_dir():
            return candidate
        if current == stop_dir:
            break
        current = current.parent

    return None


def resolve_inbox_dir(cwd: str | None = None) -> Path:
    """Return the INBOX.d directory for ``cwd``, creating it if missing.

    An existing directory found by the cwd→ancestor walk wins; otherwise the
    directory is created at the stop directory (git root, or cwd itself when
    outside a repository).
    """
    existing = find_inbox_dir(cwd)
    if existing is not None:
        return existing

    resolved_cwd = (Path(cwd) if cwd else Path.cwd()).resolve()
    inbox = _get_stop_directory(resolved_cwd) / INBOX_DIR_NAME
    inbox.mkdir(parents=True, exist_ok=True)
    return inbox


def _next_message_filename(inbox: Path) -> str:
    from datetime import datetime

    stamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    candidate = f"{stamp}.md"
    suffix = 1
    while (inbox / candidate).exists():
        candidate = f"{stamp}-{suffix}.md"
        suffix += 1
    return candidate


def store_message(cwd: str | None, message: str) -> Path:
    """Store one message as a new file in INBOX.d. Returns the file path."""
    inbox = resolve_inbox_dir(cwd)
    path = inbox / _next_message_filename(inbox)
    content = message if message.endswith("\n") else message + "\n"
    path.write_text(content, encoding="utf-8")
    return path


def _message_sort_key(path: Path) -> tuple[int, ...]:
    # Numeric key over the stamp fields (Y-M-D-H-M-S[-N]) so collision
    # suffixes (``...-05-1.md``) stay after their base second.
    try:
        return tuple(int(part) for part in path.stem.split("-"))
    except ValueError:  # pragma: no cover — regex-guaranteed shape
        return (0,)


def list_messages(cwd: str | None = None) -> list[Path]:
    """Return all message files in the resolved INBOX.d, oldest first."""
    inbox = find_inbox_dir(cwd)
    if inbox is None:
        return []
    try:
        return sorted(
            (p for p in inbox.iterdir() if _MESSAGE_FILENAME_RE.match(p.name)),
            key=_message_sort_key,
        )
    except OSError:
        return []


def count_messages(cwd: str | None = None) -> int:
    """Return the number of messages waiting in INBOX.d (0 when absent)."""
    return len(list_messages(cwd))
