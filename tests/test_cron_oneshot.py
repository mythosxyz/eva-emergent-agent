"""Tests for one-shot timestamp CRON.md entries (parsing + archiving)."""

import os
from datetime import datetime

import pytest

from kon.context.cron import (
    archive_one_shot,
    looks_like_one_shot,
    parse_cron_content,
    parse_one_shot_line,
    parse_one_shot_timestamp,
)

# ---------------------------------------------------------------------
# looks_like_one_shot
# ---------------------------------------------------------------------


def test_looks_like_one_shot_accepts_timestamp_lines():
    assert looks_like_one_shot("2026-08-25 Remind about domain renewal") is True
    assert looks_like_one_shot("2026-08-25-18-00-00 fire at six sharp") is True
    assert looks_like_one_shot("  2026-08-25 leading whitespace") is True


def test_looks_like_one_shot_rejects_cron_and_other_lines():
    assert looks_like_one_shot("* * * * * every minute") is False
    assert looks_like_one_shot("*/5 * * * * every five") is False
    assert looks_like_one_shot("0 9 * * 1-5 weekdays REQ") is False
    # 4 digits without a dash are a (nonsensical) minute field, not a date
    assert looks_like_one_shot("2026 8 25 not a timestamp") is False
    # 3-digit day / 1-digit month are not the documented format
    assert looks_like_one_shot("2026-8-25 single digit month") is False
    # Comments and blanks never count
    assert looks_like_one_shot("# 2026-08-25 archived") is False
    assert looks_like_one_shot("") is False
    assert looks_like_one_shot("   ") is False


# ---------------------------------------------------------------------
# parse_one_shot_timestamp
# ---------------------------------------------------------------------


def test_timestamp_full_precision():
    assert parse_one_shot_timestamp("2026-08-25-18-00-00") == datetime(2026, 8, 25, 18, 0, 0)


def test_timestamp_optional_time_components_default_to_midnight():
    assert parse_one_shot_timestamp("2026-08-25") == datetime(2026, 8, 25)
    assert parse_one_shot_timestamp("2026-08-25-09") == datetime(2026, 8, 25, 9)
    assert parse_one_shot_timestamp("2026-08-25-09-30") == datetime(2026, 8, 25, 9, 30)


def test_timestamp_rejects_invalid_values():
    assert parse_one_shot_timestamp("2026-02-30") is None  # no Feb 30
    assert parse_one_shot_timestamp("2026-08-25-25") is None  # hour 25
    assert parse_one_shot_timestamp("2026-08-25-18-99") is None  # minute 99
    assert parse_one_shot_timestamp("2026-13-01") is None  # month 13
    assert parse_one_shot_timestamp("2026-08-25-18-00-00-00") is None  # 4 components
    assert parse_one_shot_timestamp("2026-08") is None  # 1 component


# ---------------------------------------------------------------------
# parse_one_shot_line
# ---------------------------------------------------------------------


def test_parse_full_timestamp_line():
    result = parse_one_shot_line("2026-08-25-18-00-00 Remind the operator about dispute")
    assert result == (
        "2026-08-25-18-00-00",
        datetime(2026, 8, 25, 18, 0, 0),
        "Remind the operator about dispute",
        False,
        "",
        "",
        False,
    )


def test_parse_date_only_line():
    result = parse_one_shot_line("2026-08-30 Remind about domain renewal REQ")
    assert result == (
        "2026-08-30",
        datetime(2026, 8, 30, 0, 0, 0),
        "Remind about domain renewal",
        True,
        "",
        "",
        False,
    )


def test_parse_partial_time_line():
    result = parse_one_shot_line("2026-08-26-09-30 Send morning status REQ")
    assert result == (
        "2026-08-26-09-30",
        datetime(2026, 8, 26, 9, 30),
        "Send morning status",
        True,
        "",
        "",
        False,
    )


def test_parse_sys_tag_implies_required():
    result = parse_one_shot_line("2026-08-25 Curate the vault SYS")
    assert result is not None
    assert result[2] == "Curate the vault"
    assert result[3] is True
    assert result[6] is True


def test_parse_req_only_recognised_as_tag():
    result = parse_one_shot_line("2026-08-25 do the thing REQ")
    assert result is not None
    assert result[2] == "do the thing"
    assert result[3] is True


def test_parse_req_word_inside_prompt_is_not_a_tag():
    result = parse_one_shot_line("2026-08-25 explain REQ formats in detail")
    assert result is not None
    assert result[2] == "explain REQ formats in detail"
    assert result[3] is False


def test_parse_rejects_blank_comment_and_cron_lines():
    assert parse_one_shot_line("") is None
    assert parse_one_shot_line("# 2026-08-25 archived") is None
    assert parse_one_shot_line("* * * * * hello world") is None
    assert parse_one_shot_line("*/5 * * * * hello world") is None


def test_parse_rejects_invalid_timestamp():
    assert parse_one_shot_line("2026-02-30 fix the calendar") is None
    assert parse_one_shot_line("2026-08-25-99 bad hour") is None


def test_parse_rejects_missing_prompt():
    assert parse_one_shot_line("2026-08-25") is None


def test_parse_req_alone_is_prompt_not_tag():
    # Mirrors the cron parser: "REQ" with nothing before it is a prompt.
    result = parse_one_shot_line("2026-08-25 REQ")
    assert result is not None
    assert result[2] == "REQ"
    assert result[3] is False


# ---------------------------------------------------------------------
# parse_cron_content dispatch
# ---------------------------------------------------------------------


def test_mixed_content_parses_both_kinds():
    content = """# header
*/10 * * * * recurring check
2026-08-25-18-00-00 Remind the operator about the hosting dispute
2026-08-30 Remind about domain renewal REQ
0 9 * * 1-5 weekly digest REQ
"""
    jobs = parse_cron_content(content, "/tmp/CRON.md")
    assert len(jobs) == 4

    recurring = [j for j in jobs if j.kind == "cron"]
    oneshots = [j for j in jobs if j.kind == "oneshot"]
    assert len(recurring) == 2
    assert len(oneshots) == 2

    first = oneshots[0]
    assert first.cron_expr == "2026-08-25-18-00-00"
    assert first.run_at == datetime(2026, 8, 25, 18, 0, 0)
    assert first.prompt == "Remind the operator about the hosting dispute"
    assert first.required is False
    assert first.line_no == 3
    assert first.raw_line == "2026-08-25-18-00-00 Remind the operator about the hosting dispute"
    assert first.key.startswith("oneshot 2026-08-25-18-00-00")

    second = oneshots[1]
    assert second.required is True
    assert second.run_at == datetime(2026, 8, 30)


def test_one_shot_key_differs_from_recurring_key():
    # A one-shot timestamp can never collide with a 5-field cron expression,
    # but the key namespace is separated explicitly.
    content = "2026-08-25 hello\n0 9 * * * hello\n"
    jobs = parse_cron_content(content, "/tmp/CRON.md")
    assert jobs[0].key != jobs[1].key


def test_timestamp_line_with_many_tokens_is_not_misparsed_as_cron():
    # 6+ tokens would parse shape-wise as a cron line; the timestamp
    # prefix must win.
    content = "2026-08-25-18-00-00 a prompt with five extra tokens here\n"
    jobs = parse_cron_content(content, "/tmp/CRON.md")
    assert len(jobs) == 1
    assert jobs[0].kind == "oneshot"
    assert jobs[0].prompt == "a prompt with five extra tokens here"


def test_invalid_one_shot_lines_are_skipped_silently():
    content = """2026-02-30 impossible date
2026-08-25-99 bad hour
2026-08-25
*/5 * * * * still works
"""
    jobs = parse_cron_content(content, "/tmp/CRON.md")
    assert len(jobs) == 1
    assert jobs[0].kind == "cron"


# ---------------------------------------------------------------------
# archive_one_shot
# ---------------------------------------------------------------------


def _write(path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def test_archive_delivered_format(tmp_path):
    f = tmp_path / "CRON.md"
    _write(
        f,
        "# header\n"
        "2026-08-25-18-00-00 Remind the operator about the hosting dispute REQ\n"
        "*/5 * * * * keep running\n",
    )
    ok = archive_one_shot(
        str(f),
        "2026-08-25-18-00-00 Remind the operator about the hosting dispute REQ",
        "delivered",
        datetime(2026, 8, 25, 18, 0, 3),
    )
    assert ok is True
    content = f.read_text(encoding="utf-8")
    assert (
        "# 2026-08-25-18-00-00 Remind the operator about the hosting dispute REQ\n"
        "# (executed 2026-08-25 18:00:03, delivered)\n"
    ) in content
    assert "*/5 * * * * keep running" in content
    assert "# header" in content


def test_archive_skipped_busy_format(tmp_path):
    f = tmp_path / "CRON.md"
    _write(f, "2026-08-25-18-00-00 Remind the operator about the hosting dispute\n")
    ok = archive_one_shot(
        str(f),
        "2026-08-25-18-00-00 Remind the operator about the hosting dispute",
        "skipped-busy",
        datetime(2026, 8, 25, 18, 0, 1),
    )
    assert ok is True
    content = f.read_text(encoding="utf-8")
    assert (
        "# 2026-08-25-18-00-00 Remind the operator about the hosting dispute\n"
        "# (skipped: agent busy)\n" in content
    )


def test_archive_queued_and_queue_full_formats(tmp_path):
    f = tmp_path / "CRON.md"
    _write(f, "2026-08-26-09-30-00 Send morning status REQ\n")
    assert (
        archive_one_shot(
            str(f),
            "2026-08-26-09-30-00 Send morning status REQ",
            "queued",
            datetime(2026, 8, 26, 9, 31, 0),
        )
        is True
    )
    assert "# (executed 2026-08-26 09:31:00, queued)" in f.read_text(encoding="utf-8")

    _write(f, "2026-08-26-09-30-00 Send morning status REQ\n")
    assert (
        archive_one_shot(
            str(f),
            "2026-08-26-09-30-00 Send morning status REQ",
            "queue-full",
            datetime(2026, 8, 26, 9, 31, 0),
        )
        is True
    )
    assert "# (skipped: queue full)" in f.read_text(encoding="utf-8")


def test_archive_preserves_trailing_newline_state(tmp_path):
    f = tmp_path / "CRON.md"
    _write(f, "2026-08-25 task\n")  # trailing newline
    archive_one_shot(str(f), "2026-08-25 task", "delivered", datetime(2026, 8, 25))
    assert f.read_text(encoding="utf-8").endswith("\n")

    _write(f, "2026-08-25 task")  # no trailing newline
    archive_one_shot(str(f), "2026-08-25 task", "delivered", datetime(2026, 8, 25))
    assert not f.read_text(encoding="utf-8").endswith("\n")


def test_archive_matches_stripped_line(tmp_path):
    f = tmp_path / "CRON.md"
    _write(f, "  2026-08-25 indented entry  \n")
    assert (
        archive_one_shot(str(f), "2026-08-25 indented entry", "delivered", datetime.now()) is True
    )


def test_archive_returns_false_when_line_missing(tmp_path):
    f = tmp_path / "CRON.md"
    _write(f, "*/5 * * * * something else\n")
    assert archive_one_shot(str(f), "2026-08-25 gone", "delivered", datetime.now()) is False
    # File untouched
    assert f.read_text(encoding="utf-8") == "*/5 * * * * something else\n"


@pytest.mark.skipif(
    os.getuid() == 0, reason="chmod 0444 cannot stop root: precondition needs a non-root CI seat"
)
def test_archive_returns_false_on_missing_or_unwritable_file(tmp_path):
    assert (
        archive_one_shot(str(tmp_path / "nope.md"), "2026-08-25 x", "delivered", datetime.now())
        is False
    )

    f = tmp_path / "CRON.md"
    _write(f, "2026-08-25 x\n")
    f.chmod(0o444)
    try:
        assert archive_one_shot(str(f), "2026-08-25 x", "delivered", datetime.now()) is False
    finally:
        f.chmod(0o644)


def test_archived_entries_never_reparse_as_jobs(tmp_path):
    f = tmp_path / "CRON.md"
    _write(
        f,
        "# 2026-08-25-18-00-00 Remind the operator about the hosting dispute REQ\n"
        "# (executed 2026-08-25 18:00:03, delivered)\n"
        "# 2026-08-25-18-00-00 Remind the operator about the hosting dispute\n"
        "# (skipped: agent busy)\n",
    )
    jobs = parse_cron_content(f.read_text(encoding="utf-8"), str(f))
    assert jobs == []
