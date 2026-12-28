"""Tests for compaction-bound session sharding (kon/sharding.py + Session rotation)."""

import json
from pathlib import Path

import pytest

from kon import get_config
from kon.core.types import AssistantMessage, StopReason, TextContent, Usage, UserMessage
from kon.onboard import run_onboard
from kon.session import Session
from kon.sharding import (
    CURRENT_FILENAME,
    SHARD_RE,
    is_shard_file,
    migrate_sessions_dir,
    next_shard_path,
    shard_filename,
    split_compaction_segments,
    timestamp_date,
)


@pytest.fixture
def sessions_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(Session, "get_sessions_dir", staticmethod(lambda cwd: tmp_path))
    return tmp_path


def _user(text):
    return UserMessage(content=text)


def _assistant(text):
    return AssistantMessage(
        content=[TextContent(text=text)],
        usage=Usage(input_tokens=10, output_tokens=5),
        stop_reason=StopReason.STOP,
    )


def _turn(session, question, answer):
    session.append_message(_user(question))
    session.append_message(_assistant(answer))


def _compact(session, summary):
    session.append_compaction(
        summary=summary, first_kept_entry_id=session.leaf_id or "", tokens_before=1000
    )


def _shards(directory: Path) -> list[Path]:
    return sorted(p for p in directory.iterdir() if is_shard_file(p))


def _text(message) -> str:
    from kon.core.types import TextContent

    content = message.content
    if isinstance(content, str):
        return content
    return "".join(part.text for part in content if isinstance(part, TextContent))


# =================================================================================================
# Naming / splitting primitives
# =================================================================================================


def test_shard_filename_format():
    from datetime import date

    assert (
        shard_filename(date(2026, 7, 10), date(2026, 8, 1), 1)
        == "2026-07-10-2026-08-01-0001.jsonl"
    )
    assert (
        shard_filename(date(2026, 8, 1), date(2026, 8, 1), 42)
        == "2026-08-01-2026-08-01-0042.jsonl"
    )


def test_is_shard_file():
    assert is_shard_file(Path("/x/2026-07-10-2026-08-01-0001.jsonl"))
    assert is_shard_file("2026-08-01-2026-08-01-0042.jsonl")
    assert not is_shard_file("current.jsonl")
    assert not is_shard_file("2026-07-10T07-36-19_abc.jsonl")
    assert not is_shard_file("2026-07-10-2026-08-01-1.jsonl")  # sequence must be 4 digits
    assert not is_shard_file("not-a-shard.jsonl")


def test_next_shard_path_increments_sequence(tmp_path):
    from datetime import date

    start, end = date(2026, 8, 1), date(2026, 8, 1)
    first = next_shard_path(tmp_path, start, end)
    assert first.name == "2026-08-01-2026-08-01-0001.jsonl"
    first.write_text("{}\n")
    second = next_shard_path(tmp_path, start, end)
    assert second.name == "2026-08-01-2026-08-01-0002.jsonl"

    # A different date range starts fresh
    other = next_shard_path(tmp_path, date(2026, 8, 2), end)
    assert other.name == "2026-08-02-2026-08-01-0001.jsonl"


def test_timestamp_date():
    parsed = timestamp_date("2026-08-22T03:51:39.970147+00:00")
    assert parsed is not None
    assert parsed.isoformat() == "2026-08-22"
    assert timestamp_date("garbage") is None
    assert timestamp_date(None) is None


def test_split_compaction_segments():
    def line(i, kind):
        return json.dumps({"type": kind, "id": i, "parent_id": None, "timestamp": "2026-08-01"})

    lines = [
        line("m1", "message"),
        line("c1", "compaction"),
        line("m2", "message"),
        line("m3", "message"),
    ]
    segments, tail = split_compaction_segments(lines)
    assert len(segments) == 1
    assert [json.loads(line)["id"] for line in segments[0]] == ["m1", "c1"]
    assert [json.loads(line)["id"] for line in tail] == ["m2", "m3"]


# =================================================================================================
# Live sharding: compaction rotates the active session into shards
# =================================================================================================


def test_compaction_creates_shard_and_rotates_current(sessions_dir):
    session = Session.create("/ws")
    original_file = session.session_file
    assert original_file is not None
    _turn(session, "Q1", "A1")
    _compact(session, "first summary")

    shards = _shards(sessions_dir)
    assert len(shards) == 1
    assert SHARD_RE.match(shards[0].name)

    # current.jsonl = header + boundary compaction; old named file removed
    current = sessions_dir / CURRENT_FILENAME
    assert session.session_file == current
    assert current.exists()
    assert not original_file.exists()

    lines = [json.loads(line) for line in current.read_text().splitlines()]
    assert [e["type"] for e in lines] == ["header", "compaction"]
    assert lines[1]["summary"] == "first summary"

    # Shard holds the pre-compaction turns plus the boundary compaction
    shard_lines = [json.loads(line) for line in shards[0].read_text().splitlines()]
    assert [e["type"] for e in shard_lines] == ["header", "message", "message", "compaction"]
    assert shard_lines[0]["id"] == lines[0]["id"]  # same session header

    # The in-memory session is untouched (purely archival)
    assert len(session.all_entries) == 3
    summary = session.messages[1].content[0]
    assert isinstance(summary, TextContent)
    assert summary.text == "first summary"

    # New turns go to current.jsonl, not a new shard
    _turn(session, "Q2", "A2")
    assert len(_shards(sessions_dir)) == 1
    current_lines = [json.loads(line) for line in current.read_text().splitlines()]
    assert [e["type"] for e in current_lines] == ["header", "compaction", "message", "message"]


def test_same_day_multiple_compactions_increment_sequence(sessions_dir):
    session = Session.create("/ws")
    _turn(session, "Q1", "A1")
    _compact(session, "one")
    _turn(session, "Q2", "A2")
    _compact(session, "two")

    names = [p.name for p in _shards(sessions_dir)]
    assert len(names) == 2
    assert names[0] != names[1]
    start = names[0].rsplit("-", 1)[0]
    assert all(name.startswith(start + "-") for name in names)
    assert names[0].endswith("-0001.jsonl")
    assert names[1].endswith("-0002.jsonl")


def test_resume_from_current_stitches_full_history(sessions_dir):
    session = Session.create("/ws")
    _turn(session, "Q1", "A1")
    _compact(session, "first")
    _turn(session, "Q2", "A2")
    _compact(session, "second")

    loaded = Session.load(sessions_dir / CURRENT_FILENAME)

    # Full history is stitched back (UI tree / all_messages view)
    assert [_text(m) for m in loaded.all_messages] == ["Q1", "A1", "Q2", "A2"]

    # Context window is the compacted view: synthetic pair + post-compaction turns
    ctx = loaded.messages
    assert len(ctx) == 2
    assert ctx[0].content == "What did we do so far?"
    assert _text(ctx[1]) == "second"

    # Continuing after resume compacts into a NEW shard without duplicating old ones
    _turn(loaded, "Q3", "A3")
    _compact(loaded, "third")
    assert len(_shards(sessions_dir)) == 3

    reloaded = Session.load(sessions_dir / CURRENT_FILENAME)
    assert [_text(m) for m in reloaded.all_messages] == ["Q1", "A1", "Q2", "A2", "Q3", "A3"]
    assert _text(reloaded.messages[1]) == "third"


def test_resume_then_write_does_not_regrow_monolith(sessions_dir):
    session = Session.create("/ws")
    _turn(session, "Q1", "A1")
    _compact(session, "first")
    _turn(session, "Q2", "A2")

    loaded = Session.load(sessions_dir / CURRENT_FILENAME)
    _turn(loaded, "Q3", "A3")
    loaded.ensure_persisted()

    current_lines = [
        json.loads(line) for line in (sessions_dir / CURRENT_FILENAME).read_text().splitlines()
    ]
    assert [e["type"] for e in current_lines] == [
        "header",
        "compaction",
        "message",
        "message",
        "message",
        "message",
    ]


def test_shards_excluded_from_list_and_continue(sessions_dir):
    session = Session.create("/ws")
    _turn(session, "Q1", "A1")
    _compact(session, "first")

    listed = Session.list("/ws")
    assert len(listed) == 1
    assert listed[0].path.name == CURRENT_FILENAME
    assert listed[0].id == session.id

    resumed = Session.continue_recent("/ws")
    resumed_file = resumed.session_file
    assert resumed_file is not None
    assert resumed_file.name == CURRENT_FILENAME
    assert [_text(m) for m in resumed.all_messages] == ["Q1", "A1"]


def test_resume_legacy_monolith_then_compact_splits_at_all_boundaries(tmp_path, monkeypatch):
    """A legacy monolithic session resumed after the upgrade shards at every
    historical compaction boundary the next time it compacts."""
    monkeypatch.setattr(Session, "get_sessions_dir", staticmethod(lambda cwd: tmp_path))

    monolith = tmp_path / "2026-07-10T07-36-19_legacy.jsonl"
    _build_monolith(
        monolith,
        "sess-legacy",
        start="2026-07-10T07:36:19+00:00",
        compactions=[
            ("2026-07-10T08:00:00+00:00", "2026-08-01T10:00:00+00:00", "summary one"),
            ("2026-08-02T09:00:00+00:00", "2026-08-15T10:00:00+00:00", "summary two"),
        ],
        tail=[("2026-08-20T10:00:00+00:00", "user", "legacy tail turn")],
    )

    session = Session.load(monolith)
    _turn(session, "new turn", "new answer")
    _compact(session, "summary three")

    from datetime import UTC, datetime

    # Entry timestamps (and thus shard end dates) are UTC (_now_iso); a local
    # date.today() runs ahead of UTC east of Greenwich and fails the compare.
    today = datetime.now(UTC).date().strftime("%Y-%m-%d")
    shard_names = [p.name for p in _shards(tmp_path)]
    assert shard_names == [
        "2026-07-10-2026-08-01-0001.jsonl",
        "2026-08-02-2026-08-15-0001.jsonl",
        f"2026-08-20-{today}-0001.jsonl",
    ]
    # legacy tail turn sits in the third shard (start date = its timestamp)
    third = [json.loads(line) for line in (tmp_path / shard_names[2]).read_text().splitlines()]
    assert any(
        e.get("type") == "message" and e["message"]["content"] == "legacy tail turn" for e in third
    )

    # Monolith rotated away; current.jsonl holds the new boundary only
    assert not monolith.exists()
    current = [json.loads(line) for line in (tmp_path / CURRENT_FILENAME).read_text().splitlines()]
    assert [e["type"] for e in current] == ["header", "compaction"]
    assert current[1]["summary"] == "summary three"

    # Full history still resumable via stitching
    loaded = Session.load(tmp_path / CURRENT_FILENAME)
    texts = [_text(m) for m in loaded.all_messages]
    assert "legacy tail turn" in texts and "new turn" in texts
    assert _text(loaded.messages[1]) == "summary three"


def test_in_memory_sessions_do_not_shard(tmp_path):
    session = Session.in_memory("/ws")
    _turn(session, "Q1", "A1")
    _compact(session, "first")
    assert session.session_file is None


def test_sharding_disabled_via_config(sessions_dir):
    get_config()._parsed.sessions.sharding = False

    session = Session.create("/ws")
    _turn(session, "Q1", "A1")
    _compact(session, "first")

    # Monolithic behaviour: single file, no shards, no current.jsonl
    assert not _shards(sessions_dir)
    assert not (sessions_dir / CURRENT_FILENAME).exists()
    assert session.session_file is not None
    lines = [json.loads(line) for line in session.session_file.read_text().splitlines()]
    assert [e["type"] for e in lines] == ["header", "message", "message", "compaction"]


def test_compaction_before_any_persisted_write_skips_rotation(sessions_dir):
    # Compaction arriving before the first assistant message (nothing on disk
    # yet) must not rotate; the later full write keeps everything in one file.
    session = Session.create("/ws")
    session.append_message(_user("hello"))
    _compact(session, "nothing persisted yet")
    assert not _shards(sessions_dir)
    assert not (sessions_dir / CURRENT_FILENAME).exists()

    session.append_message(_assistant("hi"))
    monolith = session.session_file
    assert monolith is not None
    lines = [json.loads(line) for line in monolith.read_text().splitlines()]
    assert [e["type"] for e in lines] == ["header", "message", "compaction", "message"]


def test_foreign_current_jsonl_is_archived_before_takeover(sessions_dir):
    # Session A rotates into current.jsonl...
    a = Session.create("/ws")
    _turn(a, "AQ1", "AA1")
    _compact(a, "A summary")
    _turn(a, "AQ2", "AA2")
    assert (sessions_dir / CURRENT_FILENAME).exists()

    # ...then session B starts in the same workspace and compacts.
    b = Session.create("/ws")
    _turn(b, "BQ1", "BA1")
    _compact(b, "B summary")

    shards = _shards(sessions_dir)
    assert len(shards) == 3  # A's first segment + A's active tail + B's segment

    # B now owns current.jsonl (header + its boundary compaction only)
    current_lines = [
        json.loads(line) for line in (sessions_dir / CURRENT_FILENAME).read_text().splitlines()
    ]
    assert [e["type"] for e in current_lines] == ["header", "compaction"]
    assert current_lines[1]["summary"] == "B summary"
    assert current_lines[0]["id"] == b.id

    # A's post-compaction turns survive in an archive shard
    user_texts = []
    for shard in shards:
        for line in shard.read_text().splitlines():
            data = json.loads(line)
            if data.get("type") == "message" and data["message"]["role"] == "user":
                user_texts.append(data["message"]["content"])
    assert "AQ1" in user_texts and "AQ2" in user_texts and "BQ1" in user_texts
    assert not any(
        p.name.endswith(".jsonl") and not is_shard_file(p) and p.name != CURRENT_FILENAME
        for p in sessions_dir.iterdir()
    )


# =================================================================================================
# Migration: monolithic kon/eva files -> sharded format
# =================================================================================================


def _build_monolith(
    path: Path,
    session_id: str,
    *,
    start: str,
    compactions: list[tuple[str, str, str]],
    tail: list[tuple[str, str, str]] | None = None,
):
    """Write a realistic monolithic session file with chained parent ids.

    compactions: (turn_ts, compaction_ts, summary) — a user turn is written
    at turn_ts immediately before each compaction. tail: optional
    (timestamp, role, text) entries after the last compaction.
    """
    lines = [
        json.dumps(
            {
                "type": "header",
                "id": session_id,
                "version": 1,
                "timestamp": start,
                "cwd": "/ws",
                "system_prompt": None,
                "tools": None,
                "initial_thinking_level": "high",
            }
        )
    ]
    parent = None
    counter = 0

    def _entry(kind, ts, **extra):
        nonlocal counter, parent
        counter += 1
        entry_id = f"e{counter}"
        data = {"type": kind, "id": entry_id, "parent_id": parent, "timestamp": ts, **extra}
        lines.append(json.dumps(data))
        parent = entry_id

    for turn_ts, compaction_ts, summary in compactions:
        _entry("message", turn_ts, message={"role": "user", "content": f"question at {turn_ts}"})
        _entry(
            "compaction", compaction_ts, summary=summary, first_kept_entry_id="", tokens_before=1
        )

    for ts, role, text in tail or []:
        _entry("message", ts, message={"role": role, "content": text})

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_migrate_monolithic_splits_at_compactions(tmp_path):
    _build_monolith(
        tmp_path / "2026-07-10T07-36-19_deadbeef.jsonl",
        "sess-legacy",
        start="2026-07-10T07:36:19+00:00",
        compactions=[
            ("2026-07-10T08:00:00+00:00", "2026-08-01T10:00:00+00:00", "summary one"),
            ("2026-08-02T09:00:00+00:00", "2026-08-15T10:00:00+00:00", "summary two"),
        ],
        tail=[("2026-08-20T10:00:00+00:00", "user", "active tail turn")],
    )

    result = migrate_sessions_dir(tmp_path)

    assert result.skipped_reason is None
    assert len(result.files) == 1
    fm = result.files[0]
    assert [p.name for p in fm.shards] == [
        "2026-07-10-2026-08-01-0001.jsonl",
        "2026-08-02-2026-08-15-0001.jsonl",
    ]
    assert fm.current == tmp_path / CURRENT_FILENAME

    # Original backed up, only shards + current.jsonl remain
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "2026-07-10-2026-08-01-0001.jsonl",
        "2026-08-02-2026-08-15-0001.jsonl",
        "backup",
        CURRENT_FILENAME,
    ]
    backup = tmp_path / "backup" / "2026-07-10T07-36-19_deadbeef.jsonl"
    assert backup.exists()

    # current.jsonl = header + boundary compaction (summary two) + tail
    current_lines = [
        json.loads(line) for line in (tmp_path / CURRENT_FILENAME).read_text().splitlines()
    ]
    assert [e["type"] for e in current_lines] == ["header", "compaction", "message"]
    assert current_lines[0]["id"] == "sess-legacy"
    assert current_lines[1]["summary"] == "summary two"

    # Resuming current.jsonl stitches the shards back and keeps compacted context
    loaded = Session.load(tmp_path / CURRENT_FILENAME)
    ctx = loaded.messages
    assert ctx[0].content == "What did we do so far?"
    assert _text(ctx[1]) == "summary two"
    assert _text(ctx[2]) == "active tail turn"


def test_migrate_most_recent_without_compactions_becomes_current(tmp_path):
    _build_monolith(
        tmp_path / "2026-08-20T00-00-00_fresh.jsonl",
        "sess-fresh",
        start="2026-08-20T00:00:00+00:00",
        compactions=[],
        tail=[("2026-08-20T01:00:00+00:00", "user", "hello")],
    )

    result = migrate_sessions_dir(tmp_path)

    assert result.files[0].shards == []
    assert result.files[0].current == tmp_path / CURRENT_FILENAME
    loaded = Session.load(tmp_path / CURRENT_FILENAME)
    assert [_text(m) for m in loaded.all_messages] == ["hello"]
    assert (tmp_path / "backup" / "2026-08-20T00-00-00_fresh.jsonl").exists()


def test_migrate_skips_already_migrated_dir(tmp_path):
    (tmp_path / CURRENT_FILENAME).write_text("{}\n")
    result = migrate_sessions_dir(tmp_path)
    assert result.skipped_reason is not None
    assert not result.files


def test_migrate_dry_run_writes_nothing(tmp_path):
    _build_monolith(
        tmp_path / "2026-07-10T07-36-19_deadbeef.jsonl",
        "sess-legacy",
        start="2026-07-10T07:36:19+00:00",
        compactions=[("2026-07-10T08:00:00+00:00", "2026-08-01T10:00:00+00:00", "summary one")],
        tail=[("2026-08-20T10:00:00+00:00", "user", "tail")],
    )
    before = sorted(p.name for p in tmp_path.iterdir())

    result = migrate_sessions_dir(tmp_path, dry_run=True)

    assert sorted(p.name for p in tmp_path.iterdir()) == before
    fm = result.files[0]
    assert [p.name for p in fm.shards] == ["2026-07-10-2026-08-01-0001.jsonl"]
    assert fm.current == tmp_path / CURRENT_FILENAME


def test_migrate_same_day_compactions_use_increasing_sequence(tmp_path):
    _build_monolith(
        tmp_path / "2026-08-01T00-00-00_multi.jsonl",
        "sess-multi",
        start="2026-08-01T00:00:00+00:00",
        compactions=[
            ("2026-08-01T05:00:00+00:00", "2026-08-01T06:00:00+00:00", "morning"),
            ("2026-08-01T17:00:00+00:00", "2026-08-01T18:00:00+00:00", "evening"),
        ],
    )
    result = migrate_sessions_dir(tmp_path)
    names = [p.name for p in result.files[0].shards]
    assert names == ["2026-08-01-2026-08-01-0001.jsonl", "2026-08-01-2026-08-01-0002.jsonl"]


# =================================================================================================
# CLI: eva onboard migrate kon sessions
# =================================================================================================


def _args(targets, dry_run=False, dir=None):
    import argparse

    return argparse.Namespace(onboard_action="migrate", targets=targets, dry_run=dry_run, dir=dir)


def test_migrate_root_walks_all_workspaces(tmp_path):
    for ws in ("ws-one", "ws-two"):
        ws_dir = tmp_path / ws
        ws_dir.mkdir()
        _build_monolith(
            ws_dir / f"2026-07-10T07-36-19_{ws}.jsonl",
            f"sess-{ws}",
            start="2026-07-10T07:36:19+00:00",
            compactions=[
                ("2026-07-10T08:00:00+00:00", "2026-08-01T10:00:00+00:00", f"{ws} summary")
            ],
        )
    # Non-directory entries and backup dirs are ignored
    (tmp_path / "backup").mkdir()
    (tmp_path / "notes.txt").write_text("not a session dir")

    from kon.sharding import migrate_sessions_root

    results = migrate_sessions_root(tmp_path)

    assert len(results) == 2
    assert all(r.migrated for r in results)
    for ws in ("ws-one", "ws-two"):
        assert (tmp_path / ws / CURRENT_FILENAME).exists()
        assert any(is_shard_file(p) for p in (tmp_path / ws).iterdir())


def test_onboard_migrates_via_cli(tmp_path, capsys):
    _build_monolith(
        tmp_path / "2026-07-10T07-36-19_deadbeef.jsonl",
        "sess-legacy",
        start="2026-07-10T07:36:19+00:00",
        compactions=[("2026-07-10T08:00:00+00:00", "2026-08-01T10:00:00+00:00", "summary one")],
        tail=[("2026-08-20T10:00:00+00:00", "user", "tail")],
    )

    code = run_onboard(_args(["kon", "sessions"], dir=str(tmp_path)))
    assert code == 0
    assert (tmp_path / CURRENT_FILENAME).exists()
    out = capsys.readouterr().out
    assert "2026-07-10-2026-08-01-0001.jsonl" in out


def test_onboard_dry_run_writes_nothing(tmp_path, capsys):
    _build_monolith(
        tmp_path / "2026-07-10T07-36-19_deadbeef.jsonl",
        "sess-legacy",
        start="2026-07-10T07:36:19+00:00",
        compactions=[("2026-07-10T08:00:00+00:00", "2026-08-01T10:00:00+00:00", "summary one")],
    )
    before = sorted(p.name for p in tmp_path.iterdir())

    code = run_onboard(_args(["sessions"], dry_run=True, dir=str(tmp_path)))

    assert code == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert "would migrate" in capsys.readouterr().out


def test_onboard_rejects_unknown_target(capsys):
    code = run_onboard(_args(["users"]))
    assert code == 2
    assert "unknown migrate target" in capsys.readouterr().err


def test_cli_parser_accepts_onboard_migrate_kon_sessions():
    from kon.cli import build_parser

    args = build_parser().parse_args(["onboard", "migrate", "kon", "sessions", "--dry-run"])
    assert args.subcommand == "onboard"
    assert args.onboard_action == "migrate"
    assert args.targets == ["kon", "sessions"]
    assert args.dry_run is True


def test_cli_parser_rejects_onboard_without_action():
    from kon.cli import build_parser

    with pytest.raises(SystemExit):
        build_parser().parse_args(["onboard"])


# =================================================================================================
# keep_shards: bounded stitching (PRD-002 Layer A)
# =================================================================================================


def test_keep_shards_bounds_stitching(sessions_dir, monkeypatch):
    import kon.session as session_mod

    session = Session.create("/ws")
    _turn(session, "Q1", "A1")
    _compact(session, "shard one")
    _turn(session, "Q2", "A2")
    _compact(session, "shard two")
    _turn(session, "Q3", "A3")
    _compact(session, "shard three")
    _turn(session, "Q4", "A4")  # live in current.jsonl

    assert len(_shards(sessions_dir)) == 3

    current = sessions_dir / CURRENT_FILENAME
    live_entries = len([json.loads(line) for line in current.read_text().splitlines()])

    # Default (0): full stitching — every shard's entries join the chain.
    monkeypatch.setattr(session_mod, "keep_shards", lambda: 0)
    reloaded = Session.load(current)
    full_count = len(reloaded._entries)
    assert full_count > live_entries

    # Bounded: newest 2 shards + current.jsonl only.
    monkeypatch.setattr(session_mod, "keep_shards", lambda: 2)
    reloaded = Session.load(current)
    bounded_count = len(reloaded._entries)
    assert live_entries < bounded_count < full_count

    # The oldest shard's first turn is gone from the chain; the newest survives.
    all_ids = {e.id for e in reloaded._entries}
    oldest_lines = [json.loads(line) for line in _shards(sessions_dir)[0].read_text().splitlines()]
    oldest_ids = [d["id"] for d in oldest_lines if d.get("type") == "message"]
    assert oldest_ids and all(i not in all_ids for i in oldest_ids)
    newest_lines = [
        json.loads(line) for line in _shards(sessions_dir)[-1].read_text().splitlines()
    ]
    newest_ids = [d["id"] for d in newest_lines if d.get("type") == "message"]
    assert newest_ids and all(i in all_ids for i in newest_ids)
