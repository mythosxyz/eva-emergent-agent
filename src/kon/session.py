"""
Session - persistence layer for agent conversations.

Sessions are stored as append-only JSONL files. Each line is a JSON entry
with a type field. The first line is always the session header.

Structure:
    {"type": "header", "id": "...", "version": 1, "timestamp": "...",
     "cwd": "...", "system_prompt": "...", "tools": ["read", "edit", ...]}
    {"type": "message", "id": "...", "parent_id": "...", "timestamp": "...", "message": {...}}
    {"type": "message", "id": "...", "parent_id": "...", "timestamp": "...", "message": {...}}
    ...
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from kon import get_config_dir

from .core.types import (
    AssistantMessage,
    ImageContent,
    Message,
    StopReason,
    TextContent,
    ToolCall,
    ToolResultMessage,
    UserMessage,
)
from .image_store import (
    externalize_entry_images,
    images_dir,
    prune_sidecars,
    resolve_content_images,
)
from .sharding import (
    CURRENT_FILENAME,
    archive_current_lines,
    find_session_shards,
    header_id,
    is_current_file,
    is_shard_file,
    keep_shards,
    read_jsonl,
    read_shard_entry_lines,
    sharding_enabled,
    split_compaction_segments,
    write_shard,
)

CURRENT_VERSION = 1
_SKILL_TRIGGER_HEADER_RE = re.compile(r"^\[([a-z0-9-]+)\]\s*$")


def _parse_entry_data(data: dict[str, Any]) -> SessionEntry | None:
    """Parse one JSONL line's payload into a session entry model."""
    entry_type = data.get("type")
    if entry_type == "message":
        return MessageEntry.model_validate(data)
    if entry_type == "thinking_level_change":
        return ThinkingLevelChangeEntry.model_validate(data)
    if entry_type == "model_change":
        return ModelChangeEntry.model_validate(data)
    if entry_type == "compaction":
        return CompactionEntry.model_validate(data)
    if entry_type == "vision_compaction":
        return VisionCompactionEntry.model_validate(data)
    if entry_type == "tool_compaction":
        return ToolCompactionEntry.model_validate(data)
    if entry_type == "custom_message":
        return CustomMessageEntry.model_validate(data)
    if entry_type == "session_info":
        return SessionInfoEntry.model_validate(data)
    if entry_type == "leaf":
        return LeafEntry.model_validate(data)
    return None


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


class SessionHeader(BaseModel):
    type: Literal["header"] = "header"
    version: int = CURRENT_VERSION
    id: str
    timestamp: str
    cwd: str
    system_prompt: str | None = None
    tools: list[str] | None = None
    initial_thinking_level: str = "high"


class EntryBase(BaseModel):
    id: str
    parent_id: str | None
    timestamp: str


class MessageEntry(EntryBase):
    type: Literal["message"] = "message"
    message: Message


class ThinkingLevelChangeEntry(EntryBase):
    type: Literal["thinking_level_change"] = "thinking_level_change"
    thinking_level: str


class ModelChangeEntry(EntryBase):
    type: Literal["model_change"] = "model_change"
    provider: str
    model_id: str
    base_url: str | None = None


class CompactionEntry(EntryBase):
    type: Literal["compaction"] = "compaction"
    summary: str
    first_kept_entry_id: str  # Retained for compaction metadata; messages use entry order.
    tokens_before: int
    details: dict[str, Any] | None = None


class RedactedImageRef(BaseModel):
    """One redacted image occurrence: (owning entry, index in its content list).

    Positions, not payloads: the session file keeps the base64 (sidecars and
    shards are untouched by vision compaction) — only the LLM context view
    substitutes a placeholder. Content lists are append-only once persisted,
    so an index stays valid for the life of the entry.
    """

    entry_id: str
    item: int


class VisionCompactionEntry(EntryBase):
    """A vision-compaction marker: older images redacted from the LLM view.

    Appended when the active window crosses ``[vision].max_images`` (auto) or
    on ``/compactvision`` (manual). Not a rotation boundary — no shard is
    written and nothing leaves the session file; ``Session.messages`` swaps
    the listed image items for loud text placeholders when building the
    context the model sees.
    """

    type: Literal["vision_compaction"] = "vision_compaction"
    redacted: list[RedactedImageRef] = []
    kept: int = 0
    limit: int = 0  # window limit that fired (0 = manual)
    reason: str = "auto"  # "auto" | "manual"


class RedactedToolRef(BaseModel):
    """One redacted tool result: the owning entry id.

    Whole-message granularity — a tool result's payload is one logical unit
    (the model needs the output or a pointer to it, not half an output), so
    unlike vision compaction no content index is needed. The session file
    keeps the verbatim output; only the LLM context view swaps in the
    pointer.
    """

    entry_id: str


class ToolCompactionEntry(EntryBase):
    """A tool-compaction marker: older tool results redacted from the LLM view.

    Appended when the live tool-result text in the active window crosses
    ``[tool_compaction].max_chars`` (auto) or on ``/compacttools`` (manual).
    Not a rotation boundary — nothing leaves the session file;
    ``Session.messages`` swaps the listed tool results for loud text pointers
    when building the context the model sees.
    """

    type: Literal["tool_compaction"] = "tool_compaction"
    redacted: list[RedactedToolRef] = []
    kept: int = 0
    limit: int = 0  # char budget that fired (0 = manual)
    chars_redacted: int = 0
    reason: str = "auto"  # "auto" | "manual"


class CustomMessageEntry(EntryBase):
    type: Literal["custom_message"] = "custom_message"
    custom_type: str
    content: str
    display: bool = True
    details: dict[str, Any] | None = None


class SessionInfoEntry(EntryBase):
    type: Literal["session_info"] = "session_info"
    name: str | None = None


class LeafEntry(EntryBase):
    type: Literal["leaf"] = "leaf"
    target_id: str | None = None


SessionEntry = (
    MessageEntry
    | ThinkingLevelChangeEntry
    | ModelChangeEntry
    | CompactionEntry
    | VisionCompactionEntry
    | ToolCompactionEntry
    | CustomMessageEntry
    | SessionInfoEntry
    | LeafEntry
)


@dataclass
class TreeNode:
    entry: SessionEntry
    children: list[TreeNode] = field(default_factory=list)


class SessionInfo(BaseModel):
    id: str
    path: Path
    cwd: str
    name: str | None = None
    created: datetime
    modified: datetime
    message_count: int
    first_message: str
    parent_session_id: str | None = None


@dataclass(frozen=True)
class SessionTokenTotals:
    input_tokens: int = 0
    output_tokens: int = 0
    context_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
        )


@dataclass(frozen=True)
class SessionMessageCounts:
    user_messages: int = 0
    assistant_messages: int = 0
    tool_calls: int = 0
    tool_results: int = 0

    @property
    def total_messages(self) -> int:
        return self.user_messages + self.assistant_messages


@dataclass(frozen=True)
class VisionCompactionResult:
    """Outcome of one vision compaction (auto threshold or /compactvision)."""

    redacted: int = 0  # images replaced with placeholders by this compaction
    kept: int = 0  # images still visible in the context afterwards
    total_before: int = 0  # visible images before this compaction

    @property
    def fired(self) -> bool:
        return self.redacted > 0


@dataclass(frozen=True)
class ToolCompactionResult:
    """Outcome of one tool compaction (auto threshold or /compacttools)."""

    redacted: int = 0  # tool results replaced with pointers by this compaction
    kept: int = 0  # tool results still live in the context afterwards
    total_before: int = 0  # live tool results before this compaction
    chars_before: int = 0  # live tool-result chars before this compaction
    chars_redacted: int = 0  # chars removed from the view by this compaction

    @property
    def fired(self) -> bool:
        return self.redacted > 0


class Session:
    """
    Manages conversation persistence as append-only JSONL.

    Usage:
        # Create new session with initial model/thinking level
        session = Session.create("/path/to/project", provider="openai", model_id="gpt-4")

        # Add messages
        session.append_message(user_message)
        session.append_message(assistant_message)

        # Resume later
        session = Session.load(session_file_path)
        messages = session.messages

        # List sessions
        sessions = Session.list("/path/to/project")
    """

    @staticmethod
    def generate_id() -> str:
        return uuid.uuid4().hex[:8]

    @staticmethod
    def get_sessions_dir(cwd: str, sessions_dir: str | Path | None = None) -> Path:
        if sessions_dir is not None:
            resolved = Path(sessions_dir).expanduser()
            resolved.mkdir(parents=True, exist_ok=True)
            resolved.chmod(0o700)
            return resolved
        safe_cwd = cwd.replace("/", "-").replace("\\", "-").strip("-")
        sessions_dir_path = get_config_dir() / "sessions" / safe_cwd
        sessions_dir_path.mkdir(parents=True, exist_ok=True)
        sessions_dir_path.chmod(0o700)
        return sessions_dir_path

    def __init__(
        self,
        session_id: str,
        cwd: str,
        session_file: Path | None = None,
        persist: bool = True,
        initial_provider: str | None = None,
        initial_model_id: str | None = None,
        initial_thinking_level: str = "high",
    ):
        self._id = session_id
        self._cwd = cwd
        self._session_file = session_file
        self._persist = persist

        # In-memory state
        self._header: SessionHeader | None = None
        self._entries: list[SessionEntry] = []
        self._by_id: dict[str, SessionEntry] = {}
        self._leaf_id: str | None = None

        # Initial settings (used as fallback when no entries exist)
        self._initial_provider = initial_provider
        self._initial_model_id = initial_model_id
        self._initial_thinking_level = initial_thinking_level

        # Track disk persistence state. ``_disk_first_index`` is the index of
        # the first in-memory entry that belongs in the on-disk file; entries
        # before it are archived in shards (they are stitched back into memory
        # on load so the in-session tree still covers the full history).
        self._flushed = False
        self._persisted_entries_count = 0
        self._disk_first_index = 0

        # Headless (-p) runs set this False: rotation would move the session
        # into the shared current.jsonl, stealing the name from a live
        # interactive session in the same workspace. An isolated self keeps
        # its own file forever — its compaction entries still append (context
        # stays bounded), it just never rotates.
        self.shard_on_compaction = True

    @property
    def id(self) -> str:
        return self._id

    @property
    def cwd(self) -> str:
        return self._cwd

    @property
    def session_file(self) -> Path | None:
        return self._session_file

    @property
    def system_prompt(self) -> str | None:
        return self._header.system_prompt if self._header else None

    @property
    def tools(self) -> list[str] | None:
        return self._header.tools if self._header else None

    @property
    def created_at(self) -> str | None:
        return self._header.timestamp if self._header else None

    @property
    def leaf_id(self) -> str | None:
        return self._leaf_id

    def _generate_entry_id(self) -> str:
        for _ in range(100):
            entry_id = self.generate_id()
            if entry_id not in self._by_id:
                return entry_id
        return uuid.uuid4().hex

    def _append_entry(self, entry: SessionEntry) -> None:
        self._entries.append(entry)
        self._by_id[entry.id] = entry
        self._leaf_id = entry.target_id if isinstance(entry, LeafEntry) else entry.id
        self._persist_entry(entry)

    def _persist_entry(self, entry: SessionEntry) -> None:
        if not self._persist or not self._session_file:
            return

        has_assistant = any(
            isinstance(e, MessageEntry) and e.message.role == "assistant" for e in self._entries
        ) or isinstance(entry, LeafEntry)
        if not has_assistant:
            return

        # If earlier entries were skipped (e.g., pre-assistant user/custom messages),
        # rewrite to include the full sequence before appending incrementally again.
        if self._persisted_entries_count < len(self._entries) - 1:
            self._write_all()
            self._flushed = True
            self._persisted_entries_count = len(self._entries)
            return

        if not self._flushed:
            self._write_all()
            self._flushed = True
            self._persisted_entries_count = len(self._entries)
        else:
            with open(self._session_file, "a", encoding="utf-8") as f:
                f.write(self._persist_line(entry) + "\n")
            self._persisted_entries_count += 1

    def _persist_line(self, entry: SessionEntry) -> str:
        """Serialize one entry for the active file, externalizing image payloads.

        With sharding on, base64 image data never lands in the active JSONL:
        payloads go to content-hashed sidecars and the line records a ref
        (resolved back into memory on load — see image_store). Inline base64
        is the fallback when sharding is off or the sidecar write fails.
        """
        line = entry.model_dump_json()
        if self._session_file is not None and sharding_enabled():
            return externalize_entry_images(line, images_dir(self._session_file.parent))
        return line

    def _write_all(self) -> None:
        if not self._session_file:
            return

        self._session_file.parent.mkdir(parents=True, exist_ok=True)

        with open(self._session_file, "w", encoding="utf-8") as f:
            if self._header:
                f.write(self._header.model_dump_json() + "\n")
            # Only the current (post-shard) segment lives in the active file;
            # earlier entries are archived in shard files.
            for entry in self._entries[self._disk_first_index :]:
                f.write(self._persist_line(entry) + "\n")

    def ensure_persisted(self) -> None:
        if not self._persist or not self._session_file:
            return
        self._write_all()
        self._flushed = True
        self._persisted_entries_count = len(self._entries)

    def append_message(self, message: Message) -> str:
        entry = MessageEntry(
            id=self._generate_entry_id(),
            parent_id=self._leaf_id,
            timestamp=_now_iso(),
            message=message,
        )
        self._append_entry(entry)
        return entry.id

    def append_thinking_level_change(self, thinking_level: str) -> str:
        entry = ThinkingLevelChangeEntry(
            id=self._generate_entry_id(),
            parent_id=self._leaf_id,
            timestamp=_now_iso(),
            thinking_level=thinking_level,
        )
        self._append_entry(entry)
        return entry.id

    def append_model_change(
        self, provider: str, model_id: str, base_url: str | None = None
    ) -> str:
        entry = ModelChangeEntry(
            id=self._generate_entry_id(),
            parent_id=self._leaf_id,
            timestamp=_now_iso(),
            provider=provider,
            model_id=model_id,
            base_url=base_url,
        )
        self._append_entry(entry)
        return entry.id

    def append_compaction(
        self,
        summary: str,
        first_kept_entry_id: str,
        tokens_before: int,
        details: dict[str, Any] | None = None,
    ) -> str:
        # Layer A (PRD-002): stamp the effective settings into the boundary so
        # current.jsonl is self-describing — and settings keep resolving once
        # keep_shards stops stitching the shards that hold older
        # ModelChangeEntries. Nested under a reserved "settings" key so
        # caller-provided detail keys can never collide.
        details = dict(details) if details else {}
        settings: dict[str, Any] = {"thinking_level": self.thinking_level}
        model = self.model
        if model is not None:
            settings["model"] = {"provider": model[0], "id": model[1], "base_url": model[2]}
        details["settings"] = settings
        entry = CompactionEntry(
            id=self._generate_entry_id(),
            parent_id=self._leaf_id,
            timestamp=_now_iso(),
            summary=summary,
            first_kept_entry_id=first_kept_entry_id,
            tokens_before=tokens_before,
            details=details or None,
        )
        self._append_entry(entry)
        # Compaction is the session boundary: archive the pre-compaction
        # segment as a shard and rotate the active file to current.jsonl.
        self._shard_on_compaction(entry)
        return entry.id

    def append_vision_compaction(
        self, redacted: list[RedactedImageRef], *, kept: int, limit: int, reason: str
    ) -> str:
        entry = VisionCompactionEntry(
            id=self._generate_entry_id(),
            parent_id=self._leaf_id,
            timestamp=_now_iso(),
            redacted=redacted,
            kept=kept,
            limit=limit,
            reason=reason,
        )
        self._append_entry(entry)
        return entry.id

    def append_tool_compaction(
        self,
        redacted: list[RedactedToolRef],
        *,
        kept: int,
        limit: int,
        chars_redacted: int,
        reason: str,
    ) -> str:
        entry = ToolCompactionEntry(
            id=self._generate_entry_id(),
            parent_id=self._leaf_id,
            timestamp=_now_iso(),
            redacted=redacted,
            kept=kept,
            limit=limit,
            chars_redacted=chars_redacted,
            reason=reason,
        )
        self._append_entry(entry)
        return entry.id

    def _shard_on_compaction(self, boundary: CompactionEntry) -> None:
        """Archive the pre-compaction segment and rotate the active file.

        Purely archival: the in-memory tree (and therefore the context window,
        UI history, and branching) is untouched — only where entries live on
        disk changes. Skipped for in-memory sessions, for sessions with
        nothing on disk yet, and when ``[sessions] sharding = false``.
        """
        if not self._persist or self._session_file is None or not self._flushed:
            return
        if not sharding_enabled():
            return
        if not self.shard_on_compaction:
            return
        try:
            self._rotate_for_shard(boundary)
        except OSError:
            # Archival must never take down the agent; the monolithic file
            # stays authoritative until the next compaction retries.
            return

    def _rotate_for_shard(self, boundary: CompactionEntry) -> None:
        sessions_dir = self._session_file.parent if self._session_file else None
        if sessions_dir is None or self._header is None:
            return

        # Make sure the on-disk file reflects every entry so far.
        self.ensure_persisted()

        # The segment to archive: entries after the previous boundary, ending
        # at this compaction. The leading boundary entry of the current file
        # (if any) was archived by the previous rotation.
        start = self._disk_first_index
        if start < len(self._entries) and isinstance(self._entries[start], CompactionEntry):
            start += 1
        boundary_index = len(self._entries) - 1
        segment = self._entries[start : boundary_index + 1]

        current_path = sessions_dir / CURRENT_FILENAME
        if current_path.exists() and self._session_file != current_path:
            # current.jsonl belongs to a different session (e.g. the operator
            # started a new session in the same workspace): preserve its
            # content as a shard before this session takes the name over.
            self._archive_foreign_current(current_path)

        header_line = self._header.model_dump_json()

        # Write the shard(s). A resumed monolithic session can carry older
        # compaction boundaries in memory; split at all of them so every shard
        # covers exactly one compaction-bound segment.
        segment_lines = [entry.model_dump_json() for entry in segment]
        segments, _tail = split_compaction_segments(segment_lines)
        for seg in segments:
            if seg:
                write_shard(sessions_dir, header_line, seg)

        # Rotate: current.jsonl = header + boundary compaction (+ anything
        # already appended after it). The boundary entry is duplicated at the
        # head so the compacted context survives a resume. Image payloads are
        # externalized so the active file only carries refs.
        current_entries = self._entries[boundary_index:]
        tmp = current_path.with_name(current_path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(header_line + "\n")
            for entry in current_entries:
                f.write(self._persist_line(entry) + "\n")
        tmp.replace(current_path)

        old_file = self._session_file
        self._session_file = current_path
        self._disk_first_index = boundary_index
        self._flushed = True
        self._persisted_entries_count = boundary_index + 1
        if old_file is not None and old_file != current_path and old_file.exists():
            old_file.unlink()

        # The archived segment's images now live inline in its shard; drop
        # sidecars nothing references anymore (the active file's refs stay).
        prune_sidecars(sessions_dir)

    def _archive_foreign_current(self, current_path: Path) -> None:
        try:
            header, entries = read_jsonl(current_path)
        except OSError:
            return
        if header is None or not entries:
            return
        if header_id(header) == self._id:
            return  # ours; _rotate_for_shard rewrites it below
        archive_current_lines(current_path.parent, header, entries)

    def _stitch_shard_archives(self, path: Path) -> None:
        """Merge this session's shard archives into memory when loading current.jsonl.

        Shards are pure archives, but the in-session tree (UI history,
        branching, token totals) expects the full history. Stitched entries
        live only in memory — writes stay scoped to current.jsonl via
        ``_disk_first_index`` so the active file never regrows into a monolith.
        """
        if not is_current_file(path):
            return
        shards = find_session_shards(path.parent, self._id)
        if not shards:
            return

        # PRD-002 Layer A: bounded stitching — only the newest keep_shards
        # shards join the live chain (find_session_shards returns name order,
        # which is chronological). Older shards stay on disk, excluded from
        # the chain; raise keep_shards and restart to scroll further back.
        keep = keep_shards()
        if keep > 0 and len(shards) > keep:
            shards = shards[-keep:]

        archived: list[SessionEntry] = []
        for shard in shards:
            try:
                lines = read_shard_entry_lines(shard)
            except OSError:
                continue
            for line in lines:
                try:
                    entry = _parse_entry_data(json.loads(line))
                except (json.JSONDecodeError, ValueError):
                    continue
                if entry is not None:
                    archived.append(entry)
        if not archived:
            return

        file_entries = self._entries
        if (
            file_entries
            and isinstance(file_entries[0], CompactionEntry)
            and isinstance(archived[-1], CompactionEntry)
            and archived[-1].id == file_entries[0].id
        ):
            # Boundary compaction is duplicated (shard tail / current head);
            # keep a single copy in memory.
            self._entries = archived + file_entries[1:]
            self._disk_first_index = len(archived) - 1
        else:
            self._entries = archived + file_entries
            self._disk_first_index = len(archived)

        self._by_id = {e.id: e for e in self._entries}
        self._persisted_entries_count = len(self._entries)

    def append_custom_message(
        self,
        custom_type: str,
        content: str,
        display: bool = True,
        details: dict[str, Any] | None = None,
    ) -> str:
        entry = CustomMessageEntry(
            id=self._generate_entry_id(),
            parent_id=self._leaf_id,
            timestamp=_now_iso(),
            custom_type=custom_type,
            content=content,
            display=display,
            details=details,
        )
        self._append_entry(entry)
        return entry.id

    def append_session_info(self, name: str) -> str:
        entry = SessionInfoEntry(
            id=self._generate_entry_id(), parent_id=self._leaf_id, timestamp=_now_iso(), name=name
        )
        self._append_entry(entry)
        return entry.id

    def move_to(self, entry_id: str | None) -> None:
        if entry_id is not None and entry_id not in self._by_id:
            raise ValueError(f"Entry not found: {entry_id}")
        entry = LeafEntry(
            id=self._generate_entry_id(),
            parent_id=self._leaf_id,
            timestamp=_now_iso(),
            target_id=entry_id,
        )
        self._append_entry(entry)

    @property
    def entries(self) -> list[SessionEntry]:
        return self.active_entries

    @property
    def all_entries(self) -> list[SessionEntry]:
        return list(self._entries)

    def get_branch(self, leaf_id: str | None = None) -> list[SessionEntry]:
        path: list[SessionEntry] = []
        current_id = self._leaf_id if leaf_id is None else leaf_id
        while current_id:
            entry = self._by_id.get(current_id)
            if entry is None:
                break
            path.append(entry)
            current_id = entry.parent_id
        path.reverse()
        return path

    @property
    def active_entries(self) -> list[SessionEntry]:
        return self.get_branch()

    def get_tree(self) -> list[TreeNode]:
        tree_entries = [entry for entry in self._entries if not isinstance(entry, LeafEntry)]
        nodes = {entry.id: TreeNode(entry=entry) for entry in tree_entries}
        roots: list[TreeNode] = []
        for entry in tree_entries:
            node = nodes[entry.id]
            if entry.parent_id is None or entry.parent_id not in nodes:
                roots.append(node)
            else:
                nodes[entry.parent_id].children.append(node)
        for node in nodes.values():
            node.children.sort(key=lambda child: child.entry.timestamp)
        roots.sort(key=lambda node: node.entry.timestamp)
        return roots

    def get_entry(self, entry_id: str) -> SessionEntry | None:
        return self._by_id.get(entry_id)

    def _window_items(
        self,
    ) -> tuple[list[tuple[str | None, Message]], set[tuple[str, int]], set[str]]:
        """The LLM window as ``(entry_id, message)`` pairs plus redacted slots.

        The window is the post-compaction view: the synthetic summary pair plus
        every ``MessageEntry`` after the last ``CompactionEntry`` on the active
        branch (or, with no compaction yet, every message). ``entry_id`` is None
        for the synthetic pair. ``redacted_images`` collects ``(entry_id,
        item index)`` positions listed by ``VisionCompactionEntry`` markers
        inside the window — ``Session.messages`` swaps those images for
        placeholders. ``redacted_tools`` collects entry ids listed by
        ``ToolCompactionEntry`` markers — whole tool results swap for pointers.
        """
        entries = self.active_entries

        last_compaction_idx = -1
        for i in range(len(entries) - 1, -1, -1):
            if isinstance(entries[i], CompactionEntry):
                last_compaction_idx = i
                break

        redacted: set[tuple[str, int]] = set()
        redacted_tools: set[str] = set()
        for entry in entries[last_compaction_idx + 1 :]:
            if isinstance(entry, VisionCompactionEntry):
                redacted.update((ref.entry_id, ref.item) for ref in entry.redacted)
            elif isinstance(entry, ToolCompactionEntry):
                redacted_tools.update(ref.entry_id for ref in entry.redacted)

        if last_compaction_idx == -1:
            items: list[tuple[str | None, Message]] = [
                (e.id, e.message) for e in entries if isinstance(e, MessageEntry)
            ]
            return items, redacted, redacted_tools

        boundary = entries[last_compaction_idx]
        assert isinstance(boundary, CompactionEntry)
        items = [
            (None, UserMessage(content="What did we do so far?")),
            (
                None,
                AssistantMessage(
                    content=[TextContent(text=boundary.summary)], stop_reason=StopReason.STOP
                ),
            ),
        ]
        items.extend(
            (e.id, e.message)
            for e in entries[last_compaction_idx + 1 :]
            if isinstance(e, MessageEntry)
        )
        return items, redacted, redacted_tools

    @property
    def messages(self) -> list[Message]:
        """Messages for LLM context. If compaction exists, returns compacted view.

        Vision-compacted images are replaced by loud text placeholders and
        tool-compacted results by loud pointers: the provider sees at most
        the kept payloads, while the session file (and the UI history) keeps
        everything untouched.
        """
        items, redacted, redacted_tools = self._window_items()
        if not redacted and not redacted_tools:
            return [message for _, message in items]

        from .core.tool_compaction import redacted_tool_notice
        from .core.vision import redacted_content

        result: list[Message] = []
        for entry_id, message in items:
            if (
                entry_id is not None
                and entry_id in redacted_tools
                and isinstance(message, ToolResultMessage)
            ):
                # Whole-result pointer: the tool output (text and images
                # alike) leaves the view; vision markers on this entry
                # become moot because the content list is replaced.
                message = message.model_copy(
                    update={"content": [TextContent(text=redacted_tool_notice(message))]}
                )
            elif (
                entry_id is not None
                and isinstance(message, (UserMessage, ToolResultMessage))
                and isinstance(message.content, list)
            ):
                indexes = {i for i in range(len(message.content)) if (entry_id, i) in redacted}
                if indexes and any(
                    isinstance(item, ImageContent)
                    for i, item in enumerate(message.content)
                    if i in indexes
                ):
                    message = message.model_copy(
                        update={"content": redacted_content(message.content, indexes)}
                    )
            result.append(message)
        return result

    def compact_vision(
        self, *, keep_last: int, limit: int = 0, reason: str = "auto"
    ) -> VisionCompactionResult:
        """Redact all but the last ``keep_last`` visible images from the LLM view.

        Walks the current window (images already redacted by earlier markers
        don't count) and appends one ``VisionCompactionEntry`` covering every
        image except the trailing ``keep_last``. No-op when there is nothing
        to redact — empty markers are never written. The session file is not
        rewritten: the payload stays on disk (sidecar or inline) and only the
        context the model sees shrinks.
        """
        items, existing, _existing_tools = self._window_items()

        occurrences: list[RedactedImageRef] = []
        for entry_id, message in items:
            if entry_id is None:
                continue
            if not isinstance(message, (UserMessage, ToolResultMessage)):
                continue
            content = message.content
            if not isinstance(content, list):
                continue
            for i, item in enumerate(content):
                if isinstance(item, ImageContent) and (entry_id, i) not in existing:
                    occurrences.append(RedactedImageRef(entry_id=entry_id, item=i))

        total = len(occurrences)
        keep = max(0, keep_last)
        if total <= keep:
            return VisionCompactionResult(redacted=0, kept=total, total_before=total)

        to_redact = occurrences[: total - keep]
        self.append_vision_compaction(to_redact, kept=keep, limit=limit, reason=reason)
        return VisionCompactionResult(redacted=len(to_redact), kept=keep, total_before=total)

    def compact_tools(
        self, *, keep_last: int, min_chars: int = 0, limit: int = 0, reason: str = "auto"
    ) -> ToolCompactionResult:
        """Redact all but the last ``keep_last`` tool results from the LLM view.

        Walks the current window (results already redacted by earlier markers
        don't count) and appends one ``ToolCompactionEntry`` covering every
        tool result whose text is at least ``min_chars`` chars, except the
        trailing ``keep_last`` occurrences. No-op when there is nothing to
        redact — empty markers are never written. The session file is not
        rewritten: the verbatim output stays on disk and only the context
        the model sees shrinks.
        """
        from .core.tool_compaction import tool_result_chars

        items, _existing_images, existing = self._window_items()

        occurrences: list[tuple[str, int]] = []  # (entry_id, chars)
        chars_before = 0
        for entry_id, message in items:
            if entry_id is None or entry_id in existing:
                continue
            if not isinstance(message, ToolResultMessage):
                continue
            chars = tool_result_chars(message)
            if chars < min_chars:
                continue
            occurrences.append((entry_id, chars))
            chars_before += chars

        total = len(occurrences)
        keep = max(0, keep_last)
        if total <= keep:
            return ToolCompactionResult(
                redacted=0, kept=total, total_before=total, chars_before=chars_before
            )

        to_redact = occurrences[: total - keep]
        chars_redacted = sum(chars for _, chars in to_redact)
        self.append_tool_compaction(
            [RedactedToolRef(entry_id=entry_id) for entry_id, _ in to_redact],
            kept=keep,
            limit=limit,
            chars_redacted=chars_redacted,
            reason=reason,
        )
        return ToolCompactionResult(
            redacted=len(to_redact),
            kept=keep,
            total_before=total,
            chars_before=chars_before,
            chars_redacted=chars_redacted,
        )

    @property
    def all_messages(self) -> list[Message]:
        """All messages regardless of compaction (for UI rendering)."""
        return [e.message for e in self.active_entries if isinstance(e, MessageEntry)]

    @property
    def segment_messages(self) -> list[Message]:
        """Unredacted messages added since the most recent compaction boundary.

        The durable compaction source: one segment's growth, not the whole
        stitched shard history. ``all_messages`` crosses boundaries (every
        shard stitched back on load) — summarising it re-reads days of raw
        text that earlier compactions already distilled, so the request size
        grows monotonically with ``[sessions].keep_shards`` until no window
        can hold it (the deployment repeat-400 mechanism). The segment view stops
        at the boundary; older context re-enters via the previous summary
        (see ``last_summary``) instead of raw replay.
        """
        segment: list[Message] = []
        for entry in reversed(self.active_entries):
            if isinstance(entry, CompactionEntry):
                break
            if isinstance(entry, MessageEntry):
                segment.append(entry.message)
        segment.reverse()
        return segment

    @property
    def last_summary(self) -> str | None:
        """The most recent compaction boundary's briefing, if any.

        Threaded into the next summarisation request as iterative context
        (pi's shape): the segment bounds the request, the briefing carries
        the older history.
        """
        for entry in reversed(self.active_entries):
            if isinstance(entry, CompactionEntry):
                summary = entry.summary
                return summary if summary.strip() else None
        return None

    @property
    def has_entries_since_last_compaction(self) -> bool:
        """Whether any message follows the most recent compaction boundary.

        Guards manual rotation (``/newshard``): rotating a segment that has
        nothing new since the last boundary would archive an empty shard.
        """
        for entry in reversed(self.active_entries):
            if isinstance(entry, MessageEntry):
                return True
            if isinstance(entry, CompactionEntry):
                return False
        return bool(self.active_entries)

    def get_last_assistant_text(self) -> str | None:
        for message in reversed(self.messages):
            if not isinstance(message, AssistantMessage):
                continue
            if message.stop_reason == StopReason.INTERRUPTED and not message.content:
                continue

            text = "".join(
                part.text for part in message.content if isinstance(part, TextContent)
            ).strip()
            return text or None

        return None

    def last_assistant_prose(self) -> str | None:
        """The most recent assistant prose turn (text parts only).

        The sleep cycle's LAM capture: unlike
        ``get_last_assistant_text`` — which answers for the literal last
        assistant message even when it is all toolcall — this keeps walking
        backwards past toolcall-only and empty turns until it finds a turn
        that actually said something. Reasoning (ThinkingContent) and
        toolcall blocks are excluded by construction (only TextContent
        parts join), so the capture stays human-readable and
        register-honest: the one place the pipeline shouldn't edit.
        """
        for message in reversed(self.all_messages):
            if not isinstance(message, AssistantMessage):
                continue
            if message.stop_reason == StopReason.INTERRUPTED and not message.content:
                continue
            text = "".join(
                part.text for part in message.content if isinstance(part, TextContent)
            ).strip()
            if text:
                return text
        return None

    def token_totals(self) -> SessionTokenTotals:
        input_tokens = 0
        output_tokens = 0
        cache_read_tokens = 0
        cache_write_tokens = 0
        context_tokens = 0

        for entry in self.active_entries:
            if isinstance(entry, MessageEntry) and isinstance(entry.message, AssistantMessage):
                usage = entry.message.usage
                if usage is None:
                    continue
                input_tokens += usage.input_tokens
                output_tokens += usage.output_tokens
                cache_read_tokens += usage.cache_read_tokens
                cache_write_tokens += usage.cache_write_tokens
                context_tokens = (
                    usage.input_tokens
                    + usage.output_tokens
                    + usage.cache_read_tokens
                    + usage.cache_write_tokens
                )

        return SessionTokenTotals(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            context_tokens=context_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
        )

    def file_changes_summary(self) -> dict[str, tuple[int, int]]:
        file_changes: dict[str, tuple[int, int]] = {}
        for entry in self.active_entries:
            if isinstance(entry, MessageEntry) and isinstance(entry.message, ToolResultMessage):
                fc = entry.message.file_changes
                if fc:
                    prev_added, prev_removed = file_changes.get(fc.path, (0, 0))
                    file_changes[fc.path] = (prev_added + fc.added, prev_removed + fc.removed)
        return file_changes

    def message_counts(self) -> SessionMessageCounts:
        user_messages = 0
        assistant_messages = 0
        tool_calls = 0
        tool_results = 0

        for entry in self.active_entries:
            if not isinstance(entry, MessageEntry):
                continue
            message = entry.message
            if isinstance(message, UserMessage):
                user_messages += 1
            elif isinstance(message, AssistantMessage):
                assistant_messages += 1
                tool_calls += sum(1 for part in message.content if isinstance(part, ToolCall))
            elif isinstance(message, ToolResultMessage):
                tool_results += 1

        return SessionMessageCounts(
            user_messages=user_messages,
            assistant_messages=assistant_messages,
            tool_calls=tool_calls,
            tool_results=tool_results,
        )

    @property
    def name(self) -> str | None:
        for entry in reversed(self.active_entries):
            if isinstance(entry, SessionInfoEntry) and entry.name:
                return entry.name
        return None

    @property
    def thinking_level(self) -> str:
        for entry in reversed(self.active_entries):
            if isinstance(entry, ThinkingLevelChangeEntry):
                return entry.thinking_level
            if isinstance(entry, CompactionEntry):
                # Settings before the newest boundary are historical; the
                # boundary snapshot (Layer A) is what the window ran on.
                settings = (entry.details or {}).get("settings")
                if isinstance(settings, dict):
                    snapshot = settings.get("thinking_level")
                    if isinstance(snapshot, str):
                        return snapshot
                break
        return self._initial_thinking_level

    @property
    def model(self) -> tuple[str, str, str | None] | None:
        for entry in reversed(self.active_entries):
            if isinstance(entry, ModelChangeEntry):
                return (entry.provider, entry.model_id, entry.base_url)
            if isinstance(entry, CompactionEntry):
                # Settings before the newest boundary are historical; the
                # boundary snapshot (Layer A) is what the window ran on.
                settings = (entry.details or {}).get("settings")
                if isinstance(settings, dict):
                    snapshot = settings.get("model")
                    if (
                        isinstance(snapshot, dict)
                        and snapshot.get("provider")
                        and snapshot.get("id")
                    ):
                        return (snapshot["provider"], snapshot["id"], snapshot.get("base_url"))
                break

        if self._initial_provider and self._initial_model_id:
            return (self._initial_provider, self._initial_model_id, None)
        return None

    def refresh_system_prompt(self, system_prompt: str | None) -> bool:
        """Update the header's system prompt in the active file (Layer B).

        Rewrites only the header line of the session's file; shard archives
        keep the header they were written with (accurate attribution of what
        each window actually ran). Works for any persisted session file —
        the rotated current.jsonl and fixed-file sessions alike (headless
        isolated-self sessions and persona shards have no rotation, so their
        single file IS the active file). Returns True if anything changed.
        """
        if self._header is None or self._session_file is None:
            return False
        if (self._header.system_prompt or None) == (system_prompt or None):
            return False

        self._header = self._header.model_copy(update={"system_prompt": system_prompt})
        if not self._session_file.exists():
            # Not yet flushed (fresh session): the header is written by the
            # first persist, so updating memory is the whole job.
            return True
        text = self._session_file.read_text(encoding="utf-8")
        _old_header, sep, rest = text.partition("\n")
        tmp = self._session_file.with_name(self._session_file.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(self._header.model_dump_json())
            if sep:
                f.write("\n" + rest)
        tmp.replace(self._session_file)
        return True

    def set_model(self, provider: str, model_id: str, base_url: str | None = None) -> None:
        current = self.model
        if (
            current
            and current[0] == provider
            and current[1] == model_id
            and current[2] == base_url
        ):
            return
        self.append_model_change(provider, model_id, base_url)

    def set_thinking_level(self, thinking_level: str) -> None:
        if self.thinking_level == thinking_level:
            return
        self.append_thinking_level_change(thinking_level)

    @classmethod
    def create(
        cls,
        cwd: str,
        persist: bool = True,
        provider: str | None = None,
        model_id: str | None = None,
        thinking_level: str = "high",
        system_prompt: str | None = None,
        tools: list[str] | None = None,
        sessions_dir: str | Path | None = None,
    ) -> Session:
        session_id = str(uuid.uuid4())
        timestamp = _now_iso()

        session = cls(
            session_id=session_id,
            cwd=cwd,
            persist=persist,
            initial_provider=provider,
            initial_model_id=model_id,
            initial_thinking_level=thinking_level,
        )
        session._header = SessionHeader(
            id=session_id,
            timestamp=timestamp,
            cwd=cwd,
            system_prompt=system_prompt,
            tools=tools,
            initial_thinking_level=thinking_level,
        )

        if persist:
            file_timestamp = datetime.fromisoformat(timestamp).strftime("%Y-%m-%dT%H-%M-%S")
            if sessions_dir is not None:
                sessions_dir_path = cls.get_sessions_dir(cwd, sessions_dir)
            else:
                sessions_dir_path = cls.get_sessions_dir(cwd)
            session._session_file = sessions_dir_path / f"{file_timestamp}_{session_id}.jsonl"

        return session

    @classmethod
    def load(cls, path: Path | str) -> Session:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Session file not found: {path}")

        header: SessionHeader | None = None
        entries: list[SessionEntry] = []

        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if data.get("type") == "header":
                    header = SessionHeader.model_validate(data)
                    continue

                entry = _parse_entry_data(data)
                if entry is not None:
                    entries.append(entry)

        if not header:
            raise ValueError(f"Invalid session file (no header): {path}")

        session = cls(
            session_id=header.id,
            cwd=header.cwd,
            session_file=path,
            persist=True,
            initial_thinking_level=header.initial_thinking_level,
        )
        session._header = header
        session._entries = entries
        session._by_id = {e.id: e for e in entries}
        session._leaf_id = None
        for entry in entries:
            session._leaf_id = entry.target_id if isinstance(entry, LeafEntry) else entry.id
        session._flushed = True  # Already on disk
        session._persisted_entries_count = len(entries)
        # When loading the rotated active file, stitch this session's shard
        # archives back into memory (see _stitch_shard_archives).
        session._stitch_shard_archives(path)
        # Restore externalized image payloads (active-file refs -> base64).
        session._resolve_image_refs(path.parent)

        return session

    def _resolve_image_refs(self, sessions_dir: Path) -> None:
        """Populate image data from sidecar refs across all in-memory entries.

        In-memory messages must carry real base64: providers and the UI read
        ``data`` directly, and the ref/empty-data shape only ever exists on
        disk. Runs after shard stitching so shard entries (which are
        self-contained) pass through untouched.
        """
        img_dir = images_dir(sessions_dir)
        for entry in self._entries:
            if not isinstance(entry, MessageEntry):
                continue
            message = entry.message
            if isinstance(message, (UserMessage, ToolResultMessage)) and isinstance(
                message.content, list
            ):
                message.content = resolve_content_images(message.content, img_dir)

    @classmethod
    def continue_recent(
        cls,
        cwd: str,
        provider: str | None = None,
        model_id: str | None = None,
        thinking_level: str = "high",
        system_prompt: str | None = None,
        sessions_dir: str | Path | None = None,
    ) -> Session:
        sessions_dir_path = (
            cls.get_sessions_dir(cwd)
            if sessions_dir is None
            else cls.get_sessions_dir(cwd, sessions_dir)
        )

        jsonl_files = [p for p in sessions_dir_path.glob("*.jsonl") if not is_shard_file(p)]
        if not jsonl_files:
            return cls.create(
                cwd,
                provider=provider,
                model_id=model_id,
                thinking_level=thinking_level,
                system_prompt=system_prompt,
                sessions_dir=sessions_dir,
            )

        most_recent = max(jsonl_files, key=lambda p: p.stat().st_mtime)
        return cls.load(most_recent)

    @classmethod
    def continue_by_id(
        cls, cwd: str, session_id: str, sessions_dir: str | Path | None = None
    ) -> Session:
        normalized_id = session_id.strip().lower()
        if not normalized_id:
            raise ValueError("Session ID cannot be empty")

        sessions = cls.list(cwd, sessions_dir=sessions_dir)
        exact_matches = [s for s in sessions if s.id.lower() == normalized_id]
        if len(exact_matches) == 1:
            return cls.load(exact_matches[0].path)

        prefix_matches = [s for s in sessions if s.id.lower().startswith(normalized_id)]
        if len(prefix_matches) == 1:
            return cls.load(prefix_matches[0].path)
        if len(prefix_matches) > 1:
            raise ValueError(f"Session ID prefix is ambiguous: {session_id}")

        raise FileNotFoundError(f"Session not found: {session_id}")

    @classmethod
    def list(cls, cwd: str, sessions_dir: str | Path | None = None) -> list[SessionInfo]:
        resolved_dir = (
            cls.get_sessions_dir(cwd)
            if sessions_dir is None
            else cls.get_sessions_dir(cwd, sessions_dir)
        )
        if not resolved_dir.exists():
            return []

        sessions: list[SessionInfo] = []

        for path in resolved_dir.glob("*.jsonl"):
            if is_shard_file(path):
                continue  # dated shards are archives, not resumable sessions
            try:
                info = cls.build_session_info(path)
                if info:
                    sessions.append(info)
            except (OSError, json.JSONDecodeError, KeyError, ValueError):
                continue

        sessions.sort(key=lambda s: s.modified, reverse=True)
        return sessions

    @staticmethod
    def _extract_preview_from_user_message(content: str) -> str:
        text = content.strip()
        if not text:
            return ""

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            return text

        header_match = _SKILL_TRIGGER_HEADER_RE.match(lines[0])
        if not header_match:
            return text

        skill_name = header_match.group(1)
        query_marker_index = next(
            (i for i, line in enumerate(lines[1:], start=1) if line.lower() == "[query]"), -1
        )
        if query_marker_index == -1:
            return f"/{skill_name}"

        query = " ".join(lines[query_marker_index + 1 :]).strip()
        if not query:
            return f"/{skill_name}"

        return f"/{skill_name} {query}"

    @classmethod
    def build_session_info(cls, path: Path) -> SessionInfo | None:
        header: SessionHeader | None = None
        message_count = 0
        first_message = ""
        parent_session_id: str | None = None

        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue

                entry_type = data.get("type")
                if entry_type == "header":
                    header = SessionHeader.model_validate(data)
                elif entry_type == "message":
                    message_count += 1
                    msg = data.get("message", {})
                    if msg.get("role") == "user" and not first_message:
                        content = msg.get("content", "")
                        if isinstance(content, str):
                            first_message = cls._extract_preview_from_user_message(content)[:100]
                        elif isinstance(content, list) and content:
                            first_item = content[0]
                            if isinstance(first_item, dict) and first_item.get("type") == "text":
                                first_message = cls._extract_preview_from_user_message(
                                    first_item.get("text", "")
                                )[:100]
                elif (
                    entry_type == "custom_message"
                    and data.get("custom_type") == "handoff_backlink"
                ):
                    details = data.get("details") or {}
                    parent_session_id = details.get("target_session_id")

        if not header:
            return None

        stat = path.stat()
        return SessionInfo(
            id=header.id,
            path=path,
            cwd=header.cwd,
            created=datetime.fromisoformat(header.timestamp),
            modified=datetime.fromtimestamp(stat.st_mtime, tz=UTC),
            message_count=message_count,
            first_message=first_message or "(no messages)",
            parent_session_id=parent_session_id,
        )

    @classmethod
    def in_memory(
        cls,
        cwd: str = ".",
        provider: str | None = None,
        model_id: str | None = None,
        thinking_level: str = "high",
        system_prompt: str | None = None,
        tools: list[str] | None = None,
    ) -> Session:
        return cls.create(
            cwd,
            persist=False,
            provider=provider,
            model_id=model_id,
            thinking_level=thinking_level,
            system_prompt=system_prompt,
            tools=tools,
        )
