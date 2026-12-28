"""Compaction-bound JSONL session shards.

Eva agents run continuously (tmux gateway model) — there is no natural
"session start" or "session end", so a session file grows without bound.
For Eva, **compaction is the session boundary**: each time the context
window compacts, the turns leading up to it become an immutable archive
shard and the active session rotates into ``current.jsonl``.

Directory layout (per workspace, under ``<config>/sessions/<safe-cwd>/``)::

    current.jsonl                     # Active session, live writes
    2026-07-10-2026-08-01-0001.jsonl  # Compacted segment (start-end-seq)
    2026-08-01-2026-08-15-0001.jsonl  # ...

Shard naming: ``YYYY-MM-DD-YYYY-MM-DD-NNNN.jsonl`` — start date (first turn
of the segment), end date (last turn before compaction), and a sequence
number that disambiguates multiple compactions inside the same date range.

The compaction entry that closes a segment is written at the END of its
shard and duplicated at the HEAD of ``current.jsonl``, so the compacted
context (summary + post-compaction turns) survives a resume even though the
pre-compaction raw turns now live only in the shard.

Sharding is purely archival: it never changes what the model sees, and the
in-memory session tree still covers the full history (shards are stitched
back in on load). Set ``[sessions] sharding = false`` in config.toml to keep
monolithic session files.

Image payloads: with sharding on, base64 ``ImageContent`` data never lands
in the active file — it is externalized to content-hashed sidecars under
``images/`` (see ``kon/image_store.py``), shards are written self-contained
(base64 inline), and rotation prunes dead sidecars.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path

from .image_store import externalize_entry_images, images_dir, inline_entry_images, prune_sidecars

CURRENT_FILENAME = "current.jsonl"
BACKUP_DIRNAME = "backup"


def sharding_enabled() -> bool:
    """Whether compaction-bound sharding is enabled (``[sessions] sharding``)."""
    from kon import config

    return bool(config.sessions.sharding)


def keep_shards() -> int:
    """Bounded stitching (``[sessions] keep_shards``): stitch only the newest N
    shards on load. 0 = stitch all (legacy behavior)."""
    from kon import config

    return max(0, int(config.sessions.keep_shards))


# YYYY-MM-DD-YYYY-MM-DD-NNNN.jsonl
SHARD_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})-(\d{4}-\d{2}-\d{2})-(\d{4})\.jsonl$")

_ISO_DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})")


def is_shard_file(path: Path | str) -> bool:
    """True if the path looks like a dated shard file (not a regular session file)."""
    return bool(SHARD_RE.match(Path(path).name))


def is_current_file(path: Path | str) -> bool:
    return Path(path).name == CURRENT_FILENAME


def shard_filename(start: date, end: date, seq: int) -> str:
    return f"{start:%Y-%m-%d}-{end:%Y-%m-%d}-{seq:04d}.jsonl"


def next_shard_path(sessions_dir: Path, start: date, end: date) -> Path:
    """Next available shard path for a date range (sequence avoids same-day collisions)."""
    prefix = f"{start:%Y-%m-%d}-{end:%Y-%m-%d}-"
    seq = 1
    if sessions_dir.is_dir():
        for existing in sessions_dir.iterdir():
            match = SHARD_RE.match(existing.name)
            if match and existing.name.startswith(prefix):
                seq = max(seq, int(match.group(3)) + 1)
    return sessions_dir / shard_filename(start, end, seq)


def archive_current_lines(
    sessions_dir: Path, header_line: str | None, entry_lines: list[str], *, dry_run: bool = False
) -> list[Path]:
    """Archive raw entry lines as shard(s), splitting at compaction boundaries.

    A leading compaction line is skipped: it is the boundary that was already
    archived by the previous rotation (it only lives at the head of
    current.jsonl). Used to preserve a foreign current.jsonl before it gets
    overwritten by another session's rotation.
    """
    lines = list(entry_lines)
    if lines and is_compaction_line(lines[0]):
        lines = lines[1:]
    if not lines:
        return []
    segments, tail = split_compaction_segments(lines)
    shards = [
        write_shard(sessions_dir, header_line, segment, dry_run=dry_run)
        for segment in segments
        if segment
    ]
    if tail:
        shards.append(write_shard(sessions_dir, header_line, tail, dry_run=dry_run))
    return shards


def timestamp_date(timestamp: str | None) -> date | None:
    """Extract the date from an ISO timestamp like ``2026-08-22T03:51:39.970147+00:00``."""
    if not isinstance(timestamp, str):
        return None
    match = _ISO_DATE_RE.match(timestamp)
    if not match:
        return None
    try:
        return date.fromisoformat(match.group(1))
    except ValueError:
        return None


def line_date(line: str) -> date | None:
    try:
        data = json.loads(line)
    except json.JSONDecodeError:
        return None
    return timestamp_date(data.get("timestamp"))


def is_compaction_line(line: str) -> bool:
    try:
        data = json.loads(line)
    except json.JSONDecodeError:
        return False
    return data.get("type") == "compaction"


def header_id(header_line: str) -> str | None:
    try:
        data = json.loads(header_line)
    except json.JSONDecodeError:
        return None
    if data.get("type") != "header":
        return None
    session_id = data.get("id")
    return session_id if isinstance(session_id, str) else None


def split_compaction_segments(entry_lines: list[str]) -> tuple[list[list[str]], list[str]]:
    """Split raw entry lines at compaction boundaries.

    Returns ``(segments, tail)``. Each complete segment ends with the
    compaction line that closed it; the tail is everything after the last
    compaction (the active segment).
    """
    segments: list[list[str]] = []
    current: list[str] = []
    for line in entry_lines:
        current.append(line)
        if is_compaction_line(line):
            segments.append(current)
            current = []
    return segments, current


def write_shard(
    sessions_dir: Path, header_line: str | None, entry_lines: list[str], *, dry_run: bool = False
) -> Path:
    """Write one segment as a dated shard; returns the shard path (planned path on dry run).

    Shards are self-contained archives: any externalized image refs in the
    entry lines are resolved back to inline base64 from the sidecar store, so
    the dated file carries the image data even after the active file rotates.
    """
    if not entry_lines:
        raise ValueError("Cannot write an empty shard")

    start = line_date(entry_lines[0])
    end = line_date(entry_lines[-1])
    if start is None:
        start = end or datetime.now(UTC).date()
    if end is None:
        end = start

    path = next_shard_path(sessions_dir, start, end)
    if dry_run:
        return path

    sessions_dir.mkdir(parents=True, exist_ok=True)
    img_dir = images_dir(sessions_dir)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        if header_line:
            f.write(header_line.strip() + "\n")
        for line in entry_lines:
            f.write(inline_entry_images(line.strip(), img_dir) + "\n")
    tmp.replace(path)
    return path


def read_jsonl(path: Path) -> tuple[str | None, list[str]]:
    """Read a session JSONL file; returns ``(header_line, entry_lines)``.

    Blank and unparseable lines are skipped. Non-header lines that fail to
    parse are dropped (mirrors ``Session.load``).
    """
    header: str | None = None
    entries: list[str] = []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if data.get("type") == "header":
                if header is None:
                    header = line
            else:
                entries.append(line)
    return header, entries


def read_shard_entry_lines(path: Path) -> list[str]:
    """Entry lines of a shard (header line skipped), unparsed."""
    _, entries = read_jsonl(path)
    return entries


def find_session_shards(sessions_dir: Path, session_id: str) -> list[Path]:
    """Shard files in the directory that belong to the given session id, in order."""
    if not sessions_dir.is_dir():
        return []
    shards: list[Path] = []
    for path in sessions_dir.iterdir():
        if not is_shard_file(path):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                first = f.readline().strip()
        except OSError:
            continue
        if header_id(first) == session_id:
            shards.append(path)
    return sorted(shards, key=lambda p: p.name)


# =================================================================================================
# Migration: monolithic kon/eva session files -> sharded format
# =================================================================================================


@dataclass
class FileMigration:
    source: Path
    shards: list[Path] = field(default_factory=list)
    current: Path | None = None
    backup: Path | None = None


@dataclass
class DirMigration:
    sessions_dir: Path
    skipped_reason: str | None = None
    files: list[FileMigration] = field(default_factory=list)

    @property
    def migrated(self) -> bool:
        return not self.skipped_reason and bool(self.files)


def _is_migratable(path: Path) -> bool:
    return path.suffix == ".jsonl" and not is_shard_file(path)


def migrate_sessions_dir(sessions_dir: Path, *, dry_run: bool = False) -> DirMigration:
    """Migrate one workspace sessions directory from monolithic files to shards.

    - Each compaction-bound segment becomes a dated shard.
    - The most recent session's active tail becomes ``current.jsonl``
      (prefixed with its boundary compaction so the compacted context
      survives resume).
    - Original monolithic files are moved into ``backup/``.
    - Directories already holding a ``current.jsonl`` are skipped (idempotent).
    """
    if not sessions_dir.is_dir():
        return DirMigration(sessions_dir, skipped_reason="directory not found")

    current_path = sessions_dir / CURRENT_FILENAME
    if current_path.exists():
        return DirMigration(sessions_dir, skipped_reason="already migrated (current.jsonl exists)")

    candidates = sorted(
        (p for p in sessions_dir.iterdir() if _is_migratable(p)), key=lambda p: p.stat().st_mtime
    )
    if not candidates:
        return DirMigration(sessions_dir, skipped_reason="no session files")

    newest = candidates[-1]
    result = DirMigration(sessions_dir)
    backup_dir = sessions_dir / BACKUP_DIRNAME

    for path in candidates:
        try:
            header, entries = read_jsonl(path)
        except OSError:
            continue
        if header is None:
            continue  # not a valid session file; leave untouched

        fm = FileMigration(source=path)
        segments, tail = split_compaction_segments(entries)

        for segment in segments:
            fm.shards.append(write_shard(sessions_dir, header, segment, dry_run=dry_run))

        if path == newest:
            # The active session: tail + boundary compaction -> current.jsonl.
            # Image payloads are externalized so the active file stays small
            # (sidecars under images/, refs in the JSON — see image_store).
            current_entries = tail
            if segments:
                boundary = segments[-1][-1]
                current_entries = [boundary, *tail]
            fm.current = current_path
            if not dry_run:
                img_dir = images_dir(sessions_dir)
                tmp = current_path.with_name(current_path.name + ".tmp")
                with open(tmp, "w", encoding="utf-8") as f:
                    f.write(header.strip() + "\n")
                    for line in current_entries:
                        f.write(externalize_entry_images(line.strip(), img_dir) + "\n")
                tmp.replace(current_path)
        elif tail:
            # Historical file: its post-compaction tail is history too
            fm.shards.append(write_shard(sessions_dir, header, tail, dry_run=dry_run))

        fm.backup = backup_dir / path.name
        if not dry_run:
            backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(fm.backup))

        result.files.append(fm)

    if result.migrated and not dry_run:
        # Shards are self-contained; only the active file's refs stay live.
        prune_sidecars(sessions_dir)

    return result


def migrate_sessions_root(sessions_root: Path, *, dry_run: bool = False) -> list[DirMigration]:
    """Migrate every workspace sessions directory under the sessions root."""
    if not sessions_root.is_dir():
        return []
    results = []
    for child in sorted(sessions_root.iterdir()):
        if child.is_dir() and child.name != BACKUP_DIRNAME:
            results.append(migrate_sessions_dir(child, dry_run=dry_run))
    return results
