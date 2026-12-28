"""Base64 image payloads + sharding: the active session file stores refs, not data.

Vision-heavy sessions used to balloon ``current.jsonl`` (every turn that
touches an image embeds the full base64 payload inline — 30+ MB active files
hit provider request-body limits). With sharding on, image payloads are
externalized to content-hashed sidecars under ``<sessions>/images/`` and the
active file records a ``ref`` instead; shards are self-contained (base64
restored inline) and rotation prunes dead sidecars.
"""

import base64
import json
from pathlib import Path

import pytest

from kon import get_config
from kon.core.types import (
    AssistantMessage,
    ImageContent,
    StopReason,
    TextContent,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from kon.image_store import IMAGES_DIRNAME, images_dir, store_payload
from kon.session import Session
from kon.sharding import CURRENT_FILENAME, is_shard_file


@pytest.fixture
def sessions_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(Session, "get_sessions_dir", staticmethod(lambda cwd: tmp_path))
    return tmp_path


def _payload(seed: str, size: int = 200_000) -> str:
    """Deterministic base64 payload (~size chars decoded, unique per seed)."""
    raw = (seed * ((size // len(seed)) + 1))[:size].encode()
    return base64.b64encode(raw).decode()


def _assistant(text):
    return AssistantMessage(
        content=[TextContent(text=text)],
        usage=Usage(input_tokens=10, output_tokens=5),
        stop_reason=StopReason.STOP,
    )


def _image_turn(session, label: str, payload: str):
    session.append_message(
        UserMessage(
            content=[
                TextContent(text=f"{label} question"),
                ImageContent(data=payload, mime_type="image/png", display_name=f"{label}.png"),
            ]
        )
    )
    session.append_message(
        ToolResultMessage(
            tool_call_id="tc1",
            tool_name="read",
            content=[ImageContent(data=payload, mime_type="image/png")],
        )
    )
    session.append_message(_assistant(f"{label} answer"))


def _compact(session, summary):
    session.append_compaction(
        summary=summary, first_kept_entry_id=session.leaf_id or "", tokens_before=1000
    )


def _shards(directory: Path) -> list[Path]:
    return sorted(p for p in directory.iterdir() if is_shard_file(p))


def _image_items(path: Path) -> list[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        data = json.loads(line)
        message = data.get("message")
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        items.extend(
            item for item in content if isinstance(item, dict) and item.get("type") == "image"
        )
    return items


def _sidecars(directory: Path) -> set[str]:
    img_dir = images_dir(directory)
    if not img_dir.is_dir():
        return set()
    return {p.name for p in img_dir.iterdir() if p.is_file()}


# =================================================================================================
# Persist: active file holds refs, sidecars hold payloads
# =================================================================================================


def test_active_file_stores_refs_not_base64(sessions_dir):
    session = Session.create("/ws")
    payload = _payload("alpha")
    _image_turn(session, "shot", payload)

    active = session.session_file
    assert active is not None
    text = active.read_text(encoding="utf-8")
    assert payload not in text  # no inline base64 anywhere in the file

    items = _image_items(active)
    assert len(items) == 2  # user message image + tool result image (same payload -> one sidecar)
    refs = {item["ref"] for item in items}
    assert len(refs) == 1
    assert all(item["data"] == "" for item in items)
    assert all(ref.endswith(".b64") for ref in refs)

    sidecars = _sidecars(sessions_dir)
    assert sidecars == refs
    assert (images_dir(sessions_dir) / refs.pop()).read_text(encoding="utf-8") == payload

    # The in-memory session still carries the real base64 (model/UI untouched)
    user_entry = session.messages[0]
    assert isinstance(user_entry, UserMessage)
    image = next(p for p in user_entry.content if isinstance(p, ImageContent))
    assert image.data == payload


def test_ten_images_current_under_1mb_shards_hold_data(sessions_dir):
    session = Session.create("/ws")

    # 5 image turns, then a compaction boundary (session rotates to current.jsonl)
    for i in range(5):
        _image_turn(session, f"pre{i}", _payload(f"pre-seed-{i}"))
    _compact(session, "first boundary")

    current = sessions_dir / CURRENT_FILENAME
    assert session.session_file == current
    assert current.stat().st_size < 1_000_000

    # 5 more image turns land in the freshly rotated current.jsonl
    post_payloads = [_payload(f"post-seed-{i}") for i in range(5)]
    for i, payload in enumerate(post_payloads):
        _image_turn(session, f"post{i}", payload)
    assert current.stat().st_size < 1_000_000  # 1MB of base64 never hits the active file

    # Final rotation archives everything; shards carry the payloads inline
    _compact(session, "second boundary")
    shards = _shards(sessions_dir)
    assert len(shards) == 2
    shard_text = "\n".join(shard.read_text(encoding="utf-8") for shard in shards)
    for i in range(5):
        assert _payload(f"pre-seed-{i}") in shard_text
        assert post_payloads[i] in shard_text
    assert not any(
        "ref" in item and item.get("ref")
        for item in _image_items(shards[0]) + _image_items(shards[1])
    )

    # Active file is just the boundary; every sidecar is pruned (nothing references them)
    assert current.stat().st_size < 100_000
    assert _sidecars(sessions_dir) == set()


def test_resume_resolves_sidecar_refs_and_stitches_shards(sessions_dir):
    session = Session.create("/ws")
    pre_payload = _payload("archived")
    _image_turn(session, "archived", pre_payload)
    _compact(session, "boundary")
    post_payload = _payload("active")
    _image_turn(session, "active", post_payload)

    loaded = Session.load(sessions_dir / CURRENT_FILENAME)

    images = [
        part
        for message in loaded.all_messages
        for part in (
            message.content
            if isinstance(message.content, list)
            else [message.content]
            if isinstance(message.content, ImageContent)
            else []
        )
        if isinstance(part, ImageContent)
    ]
    assert {image.data for image in images} == {pre_payload, post_payload}

    # Continuing the session persists new image turns with refs again
    fresh = _payload("fresh")
    _image_turn(loaded, "fresh", fresh)
    assert fresh not in (sessions_dir / CURRENT_FILENAME).read_text(encoding="utf-8")


def test_missing_sidecar_degrades_to_placeholder(sessions_dir):
    session = Session.create("/ws")
    _image_turn(session, "archived", _payload("archived"))
    _compact(session, "boundary")
    _image_turn(session, "live", _payload("live"))

    # The live image's ref is in current.jsonl; its sidecar vanishes
    # (operator cleanup, partial restore)
    img_dir = images_dir(sessions_dir)
    assert img_dir.is_dir()
    for path in list(img_dir.iterdir()):
        if path.is_file():
            path.unlink()

    loaded = Session.load(sessions_dir / CURRENT_FILENAME)
    parts = [
        part
        for message in loaded.all_messages
        if isinstance(message.content, list)
        for part in message.content
    ]
    # Archived image survived via its self-contained shard
    assert any(
        isinstance(part, ImageContent) and part.data == _payload("archived") for part in parts
    )
    # The live ref degraded to a placeholder instead of an empty image
    assert any(
        isinstance(part, TextContent) and "image unavailable" in part.text for part in parts
    )
    assert not any(isinstance(part, ImageContent) and not part.data for part in parts)


# =================================================================================================
# Config + rotation interactions
# =================================================================================================


def test_sharding_disabled_keeps_base64_inline(sessions_dir):
    get_config()._parsed.sessions.sharding = False

    session = Session.create("/ws")
    payload = _payload("inline")
    _image_turn(session, "inline", payload)

    active = session.session_file
    assert active is not None
    assert payload in active.read_text(encoding="utf-8")
    assert not (sessions_dir / IMAGES_DIRNAME).exists()


def test_foreign_current_refs_archive_into_self_contained_shard(sessions_dir):
    # Session A rotates, then adds an image turn to its active segment (ref'd
    # in current.jsonl)
    a = Session.create("/ws")
    _image_turn(a, "a-pre", _payload("a-pre"))
    _compact(a, "A boundary")
    _image_turn(a, "a-img", _payload("foreign"))
    assert {item["ref"] for item in _image_items(sessions_dir / CURRENT_FILENAME)}

    # Session B takes over current.jsonl: A's ref-bearing lines must be
    # archived with the base64 resolved inline (sidecars may be pruned after)
    b = Session.create("/ws")
    _image_turn(b, "b-turn", "plain text turn")
    _compact(b, "B boundary")

    shard_text = "\n".join(shard.read_text(encoding="utf-8") for shard in _shards(sessions_dir))
    assert _payload("foreign") in shard_text


def test_isolated_session_sidecars_survive_foreign_rotation(sessions_dir):
    # A headless-style isolated session keeps its own named file forever
    isolated = Session.create("/ws")
    isolated.shard_on_compaction = False
    _image_turn(isolated, "iso", _payload("isolated"))
    iso_file = isolated.session_file
    assert iso_file is not None and iso_file.name != CURRENT_FILENAME
    iso_refs = {item["ref"] for item in _image_items(iso_file)}
    assert iso_refs

    # Another session rotates in the same workspace: pruning must keep refs
    # that live session files still reference
    other = Session.create("/ws")
    _image_turn(other, "other", _payload("other"))
    _compact(other, "other boundary")

    assert _sidecars(sessions_dir) == iso_refs | {
        item["ref"] for item in _image_items(sessions_dir / CURRENT_FILENAME)
    }


def test_migration_externalizes_current_tail_and_keeps_shards_self_contained(tmp_path):
    from kon.sharding import migrate_sessions_dir

    payload = _payload("legacy")
    header = json.dumps(
        {
            "type": "header",
            "id": "sess-legacy-img",
            "version": 1,
            "timestamp": "2026-08-01T00:00:00+00:00",
            "cwd": "/ws",
            "system_prompt": None,
            "tools": None,
            "initial_thinking_level": "high",
        }
    )
    image_message = json.dumps(
        {
            "type": "message",
            "id": "m1",
            "parent_id": None,
            "timestamp": "2026-08-01T01:00:00+00:00",
            "message": {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {
                        "type": "image",
                        "data": payload,
                        "mime_type": "image/png",
                        "display_name": None,
                    },
                ],
            },
        }
    )
    compaction = json.dumps(
        {
            "type": "compaction",
            "id": "c1",
            "parent_id": "m1",
            "timestamp": "2026-08-01T02:00:00+00:00",
            "summary": "summarized",
            "first_kept_entry_id": "",
            "tokens_before": 1,
        }
    )
    tail = json.dumps(
        {
            "type": "message",
            "id": "m2",
            "parent_id": "c1",
            "timestamp": "2026-08-01T03:00:00+00:00",
            "message": {
                "role": "user",
                "content": [
                    {"type": "text", "text": "tail"},
                    {
                        "type": "image",
                        "data": _payload("tail-img"),
                        "mime_type": "image/png",
                        "display_name": None,
                    },
                ],
            },
        }
    )
    monolith = tmp_path / "2026-08-01T00-00-00_legacy.jsonl"
    monolith.write_text(
        "\n".join([header, image_message, compaction, tail]) + "\n", encoding="utf-8"
    )

    result = migrate_sessions_dir(tmp_path)
    assert result.migrated

    # Shard is self-contained: the pre-boundary image stayed inline
    shard = next(p for p in tmp_path.iterdir() if is_shard_file(p))
    assert payload in shard.read_text(encoding="utf-8")

    # The migrated active file externalizes its tail image
    current = tmp_path / CURRENT_FILENAME
    assert _payload("tail-img") not in current.read_text(encoding="utf-8")
    tail_refs = {item["ref"] for item in _image_items(current)}
    assert len(tail_refs) == 1
    assert _sidecars(tmp_path) == tail_refs

    # And the image resolves again on resume
    loaded = Session.load(current)
    images = [
        part
        for message in loaded.all_messages
        if isinstance(message.content, list)
        for part in message.content
        if isinstance(part, ImageContent)
    ]
    assert {image.data for image in images} == {payload, _payload("tail-img")}


# =================================================================================================
# image_store primitives
# =================================================================================================


def test_store_payload_dedupes_by_content(tmp_path):
    img_dir = images_dir(tmp_path)
    ref1 = store_payload(img_dir, "AAAA")
    ref2 = store_payload(img_dir, "AAAA")
    ref3 = store_payload(img_dir, "BBBB")
    assert ref1 == ref2 != ref3
    assert {p.name for p in img_dir.iterdir()} == {ref1, ref3}
