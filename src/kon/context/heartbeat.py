"""HEARTBEAT.md discovery.

Walks cwd up to git root (or home directory) looking for the configured
heartbeat filename. The first match (closest to cwd) wins. Returns None if no
file exists or the file is empty after stripping whitespace.
"""

from __future__ import annotations

from pathlib import Path

from ..config import get_config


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


def find_heartbeat(cwd: str | None = None) -> tuple[str, str] | None:
    """Resolve the heartbeat file for ``cwd``.

    Returns ``(path, content)`` for the first matching file in the
    cwd→ancestor walk, or ``None`` if no file is found or the file is
    empty after stripping.
    """
    cfg = get_config()
    filename = cfg.heartbeat.filename or "HEARTBEAT.md"

    resolved_cwd = (Path(cwd) if cwd else Path.cwd()).resolve()
    stop_dir = _get_stop_directory(resolved_cwd)

    current = resolved_cwd
    while True:
        candidate = current / filename
        if candidate.is_file():
            try:
                content = candidate.read_text(encoding="utf-8")
            except OSError:
                content = ""
            if content.strip():
                return str(candidate), content
        if current == stop_dir:
            break
        current = current.parent

    return None
