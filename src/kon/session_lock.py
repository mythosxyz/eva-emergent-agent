"""Cross-process advisory lock for headless (`-p`) session resumes.

The isolated-self pattern (`eva -r <session> -p '<prompt>'` from a cron)
resumes an append-only session file. Two concurrent runs appending to the
same JSONL would interleave their lines and corrupt the session, so a
headless resume takes an exclusive lock next to the session before its
first write. The lock is a `<sessions-dir>/.<session-id>.lock` file holding
the owning pid; it is advisory only (interactive runs don't take it) and
self-healing: a lock left behind by a killed process is detected via the
pid and stolen on the next attempt.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

# A lock file is empty for the microseconds between its O_EXCL create and
# the pid write. An empty (or unparsable) lock younger than this is treated
# as that live window rather than a corpse to steal.
_EMPTY_GRACE_SECONDS = 60.0


class SessionBusyError(RuntimeError):
    """Another process currently holds the lock for this session."""


def lock_path_for(sessions_dir: Path, session_id: str) -> Path:
    return sessions_dir / f".{session_id}.lock"


def _pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, owned by another user
    except OSError:
        return True  # unknown — be conservative
    return True


def _read_holder_pid(lock_path: Path) -> int | None:
    try:
        raw = lock_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw:
        return None
    try:
        return int(raw.split()[0])
    except (ValueError, IndexError):
        return None


def _acquire(lock_path: Path) -> bool:
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return False
    try:
        os.write(fd, f"{os.getpid()}\n".encode())
    finally:
        os.close(fd)
    return True


def _steal_if_stale(lock_path: Path) -> bool:
    """Remove a lock whose owner is dead. Returns True if it was removed."""
    pid = _read_holder_pid(lock_path)
    if pid is not None:
        if _pid_is_alive(pid):
            return False
        lock_path.unlink(missing_ok=True)
        return True
    # No parsable pid: either mid-write or a crashed writer. Only steal
    # once the file is old enough that mid-write is implausible.
    try:
        age = time.time() - lock_path.stat().st_mtime
    except OSError:
        return False
    if age < _EMPTY_GRACE_SECONDS:
        return False
    lock_path.unlink(missing_ok=True)
    return True


@contextmanager
def headless_session_lock(sessions_dir: Path, session_id: str) -> Iterator[None]:
    """Hold the exclusive lock for one headless run of `session_id`.

    Raises SessionBusyError (before yielding) if another live process holds it.
    """
    sessions_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_path_for(sessions_dir, session_id)
    if not _acquire(lock_path) and not (_steal_if_stale(lock_path) and _acquire(lock_path)):
        pid = _read_holder_pid(lock_path)
        holder = f"pid {pid}" if pid is not None else "unknown owner"
        raise SessionBusyError(
            f"session {session_id} is already being run by another process "
            f"({holder}); concurrent headless resumes of one session are not allowed "
            f"(lock: {lock_path})"
        )
    try:
        yield
    finally:
        lock_path.unlink(missing_ok=True)
