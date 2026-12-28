"""Sidecar storage for base64 image payloads in session JSONL files.

Vision-heavy sessions balloon the raw session file: every turn that touches
an image embeds the full base64 payload inline (multi-MB screenshots are
token-cheap but byte-huge), so between compaction boundaries the active file
grows without bound until providers start rejecting the raw request body.

When session sharding is enabled the active file (``current.jsonl``) never
stores base64 at all:

- persisting externalizes payloads into deduplicated sidecar files under
  ``<sessions>/images/`` and records a ``ref`` in the JSON entry instead
  (``data`` is written empty);
- loading resolves refs back into memory, so the model, providers and UI
  still see the real images;
- shard rotation writes **self-contained** shards (base64 restored inline —
  the image data lives on in the dated archive) and prunes sidecars that no
  live session file references anymore.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from .core.types import ImageContent, TextContent

IMAGES_DIRNAME = "images"
_REF_SUFFIX = ".b64"


def images_dir(sessions_dir: Path) -> Path:
    return sessions_dir / IMAGES_DIRNAME


def store_payload(img_dir: Path, payload: str) -> str:
    """Write one base64 payload as a content-hashed sidecar; returns the ref name.

    Content-addressed, so re-persisting the same image (resume, rewrite)
    reuses the existing sidecar instead of accumulating copies.
    """
    ref = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32] + _REF_SUFFIX
    path = img_dir / ref
    if not path.exists():
        img_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(path)
    return ref


def read_payload(img_dir: Path, ref: str) -> str | None:
    try:
        return (img_dir / ref).read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _image_items(entry: dict[str, Any]) -> list[dict[str, Any]]:
    message = entry.get("message")
    if not isinstance(message, dict):
        return []
    content = message.get("content")
    if not isinstance(content, list):
        return []
    return [item for item in content if isinstance(item, dict) and item.get("type") == "image"]


def externalize_entry_images(line: str, img_dir: Path) -> str:
    """Replace inline base64 image data in one JSONL entry line with sidecar refs.

    On any write failure the original line is returned unchanged — inline
    base64 is always a safe fallback; archival must never take down the agent.
    """
    try:
        entry = json.loads(line)
    except json.JSONDecodeError:
        return line
    if not isinstance(entry, dict):
        return line

    changed = False
    try:
        for item in _image_items(entry):
            data = item.get("data")
            if isinstance(data, str) and data:
                item["ref"] = store_payload(img_dir, data)
                item["data"] = ""
                changed = True
    except OSError:
        return line

    if not changed:
        return line
    return json.dumps(entry, separators=(",", ":"))


def inline_entry_images(line: str, img_dir: Path) -> str:
    """Restore base64 payloads from sidecar refs in one JSONL entry line.

    Shards are self-contained archives: refs are resolved (and dropped) so
    the dated file carries the image data even after the active file and its
    sidecars rotate away. Stale refs on items that already carry data are
    dropped. Unresolvable refs are left as-is (graceful degradation).
    """
    try:
        entry = json.loads(line)
    except json.JSONDecodeError:
        return line
    if not isinstance(entry, dict):
        return line

    changed = False
    for item in _image_items(entry):
        ref = item.get("ref")
        data = item.get("data")
        if not isinstance(ref, str) or not ref:
            continue
        if isinstance(data, str) and data:
            item.pop("ref", None)  # data already present; ref is stale
            changed = True
            continue
        payload = read_payload(img_dir, ref)
        if payload is None:
            continue
        item["data"] = payload
        item.pop("ref", None)
        changed = True

    if not changed:
        return line
    return json.dumps(entry, separators=(",", ":"))


def entry_image_refs(line: str) -> set[str]:
    """Sidecar refs referenced by one JSONL entry line."""
    try:
        entry = json.loads(line)
    except json.JSONDecodeError:
        return set()
    if not isinstance(entry, dict):
        return set()
    refs: set[str] = set()
    for item in _image_items(entry):
        ref = item.get("ref")
        if isinstance(ref, str) and ref:
            refs.add(ref)
    return refs


def prune_sidecars(sessions_dir: Path) -> None:
    """Delete sidecars no live session file references (best-effort).

    Live files are ``current.jsonl`` plus any named/monolithic session files
    (e.g. an isolated headless self keeps its own file forever and its refs
    must survive another session's rotation). Shards are skipped — they are
    written self-contained and never need sidecars.
    """
    from .sharding import is_shard_file

    img_dir = images_dir(sessions_dir)
    if not img_dir.is_dir():
        return

    keep: set[str] = set()
    try:
        for path in sessions_dir.iterdir():
            if path.suffix != ".jsonl" or is_shard_file(path):
                continue
            with open(path, encoding="utf-8") as f:
                for raw in f:
                    keep |= entry_image_refs(raw)
    except OSError:
        return

    try:
        for path in img_dir.iterdir():
            if path.is_file() and path.name not in keep:
                path.unlink(missing_ok=True)
    except OSError:
        pass


def resolve_content_images(
    content: list[TextContent | ImageContent], img_dir: Path
) -> list[TextContent | ImageContent]:
    """Populate ImageContent data from sidecar refs when loading a session.

    In-memory messages must always carry real base64 (providers and the UI
    read ``data`` directly). A ref whose sidecar is gone degrades to a text
    placeholder instead of an empty image, which APIs would reject.
    """
    resolved: list[TextContent | ImageContent] = []
    for item in content:
        if isinstance(item, ImageContent) and item.ref and not item.data:
            payload = read_payload(img_dir, item.ref)
            if payload is None:
                name = item.display_name or item.ref
                resolved.append(TextContent(text=f"[image unavailable: {name}]"))
                continue
            resolved.append(item.model_copy(update={"data": payload}))
        else:
            resolved.append(item)
    return resolved
