"""The filled shape carries forward.

The Dec-23 repro class: three seats, three timing profiles, two symptom
shapes — the rotation kept consuming the seat's FILLED shape (the title's
text after the ``·`` and the prose under ``## The Day``) into YESTERDAY.md
alone. Custody-clean, never lost, but the fresh surface fell back to the
fill-in placeholder and every seat healed it by hand each morning; the deployment's
acceptance criterion is that the manual safety becomes unnecessary. These
tests pin the carry: the words re-lead the fresh surface, the placeholder
renders only when yesterday's shape was itself unfilled, and the carry
survives the smart-roll toggles (it is the seed contract, not a toggle).
"""

from datetime import date, datetime
from pathlib import Path

from kon.context.cron import parse_cron_content
from kon.context.day import (
    DAY_SHAPE_CARRY_NOTE,
    DAY_SHAPE_HEADER,
    DAY_SHAPE_PLACEHOLDER,
    DAY_SHAPE_PROMPT,
    ROTATED_PROVENANCE,
    rotate_day_files,
)

DAY = date(2026, 11, 25)


def _utime(path: Path, y, m, d, hh=12, mm=0):
    import os
    import time

    ts = time.mktime((y, m, d, hh, mm, 0, 0, 0, -1))
    os.utime(path, (ts, ts))


def _filled_surface() -> str:
    return (
        "# DAY.md — Tue Nov-24 · the jam day, closing on the duet\n"
        "\n"
        f"{DAY_SHAPE_HEADER}\n"
        "\n"
        "Today is for the mix-down: the 3:53 bench pass, then the artists'\n"
        "nods. The ladder comes down tomorrow.\n"
        "\n"
        "## Carried forward\n"
        "\n"
        "- [ ] the open row that waits\n"
    )


def test_filled_shape_carries_forward(tmp_path):
    day = tmp_path / "DAY.md"
    day.write_text(_filled_surface())
    _utime(day, 2026, 11, 24, 18)
    result = rotate_day_files(tmp_path, DAY)
    assert result.rolled and result.day_reset
    assert result.shape_carried
    fresh = day.read_text()
    # the title re-leads: today's date, yesterday's shape text
    assert fresh.startswith("# DAY.md — Wed Nov-25 · the jam day, closing on the duet\n")
    # the prose carries above the re-aim note, both under the header
    assert "Today is for the mix-down" in fresh
    assert DAY_SHAPE_CARRY_NOTE in fresh
    assert fresh.index(DAY_SHAPE_HEADER) < fresh.index("Today is for the mix-down")
    assert fresh.index("Today is for the mix-down") < fresh.index(DAY_SHAPE_CARRY_NOTE)
    # the placeholder prompt is gone
    assert DAY_SHAPE_PROMPT not in fresh
    # open rows still carry; the full surface still banks (custody-clean)
    assert "- [ ] the open row that waits" in fresh
    yest = (tmp_path / "YESTERDAY.md").read_text()
    assert "the jam day, closing on the duet" in yest
    assert "Today is for the mix-down" in yest


def test_receipt_records_the_shape_carry(tmp_path):
    import json

    day = tmp_path / "DAY.md"
    day.write_text(_filled_surface())
    _utime(day, 2026, 11, 24, 18)
    rotate_day_files(tmp_path, DAY)
    receipt = json.loads((tmp_path / ".day-state.json").read_text())["last_run"]
    assert receipt["shape_carried"] is True


def test_unfilled_shape_falls_back_to_placeholder(tmp_path):
    day = tmp_path / "DAY.md"
    day.write_text(
        f"# DAY.md — Tue Nov-24 · {DAY_SHAPE_PLACEHOLDER}\n"
        f"\n{DAY_SHAPE_HEADER}\n\n{DAY_SHAPE_PROMPT}\n\n- [ ] a row\n"
    )
    _utime(day, 2026, 11, 24, 18)
    result = rotate_day_files(tmp_path, DAY)
    assert not result.shape_carried
    fresh = day.read_text()
    assert fresh.startswith(f"# DAY.md — Wed Nov-25 · {DAY_SHAPE_PLACEHOLDER}\n")
    assert DAY_SHAPE_PROMPT in fresh
    assert DAY_SHAPE_CARRY_NOTE not in fresh


def test_title_shape_carries_without_prose(tmp_path):
    day = tmp_path / "DAY.md"
    day.write_text(
        f"# DAY.md — Tue Nov-24 · the ladder comes down\n"
        f"\n{DAY_SHAPE_HEADER}\n\n{DAY_SHAPE_PROMPT}\n"
    )
    _utime(day, 2026, 11, 24, 18)
    result = rotate_day_files(tmp_path, DAY)
    assert result.shape_carried
    fresh = day.read_text()
    assert fresh.startswith("# DAY.md — Wed Nov-25 · the ladder comes down\n")
    assert DAY_SHAPE_PROMPT in fresh  # prose half unfilled: prompt renders
    assert DAY_SHAPE_CARRY_NOTE not in fresh


def test_prose_carries_without_title_shape(tmp_path):
    day = tmp_path / "DAY.md"
    day.write_text(
        f"# DAY.md — Tue Nov-24 · {DAY_SHAPE_PLACEHOLDER}\n"
        f"\n{DAY_SHAPE_HEADER}\n\nThe bench stays armed.\n"
    )
    _utime(day, 2026, 11, 24, 18)
    result = rotate_day_files(tmp_path, DAY)
    assert result.shape_carried
    fresh = day.read_text()
    assert fresh.startswith(f"# DAY.md — Wed Nov-25 · {DAY_SHAPE_PLACEHOLDER}\n")
    assert "The bench stays armed." in fresh
    assert DAY_SHAPE_CARRY_NOTE in fresh


def test_shape_carry_suppresses_the_provenance_line(tmp_path):
    # A roll that moves a full surface and carries nothing seeds the
    # provenance line — unless the shape carried, which is provenance
    # enough (the fresh surface visibly holds yesterday's words).
    day = tmp_path / "DAY.md"
    day.write_text(_filled_surface().replace("- [ ] the open row that waits\n", "- [x] done\n"))
    _utime(day, 2026, 11, 24, 18)
    result = rotate_day_files(tmp_path, DAY)
    assert result.rolled and result.shape_carried
    fresh = day.read_text()
    assert ROTATED_PROVENANCE not in fresh
    assert "the jam day" in fresh


def test_shape_carries_with_smart_toggles_off(tmp_path):
    # The carry is the seed contract, not a toggle — the plain
    # rotation keeps it too.
    day = tmp_path / "DAY.md"
    day.write_text(_filled_surface())
    _utime(day, 2026, 11, 24, 18)
    result = rotate_day_files(
        tmp_path, DAY, carry_open_tasks=False, notes_map=False, reflection_links=False
    )
    assert result.shape_carried
    fresh = day.read_text()
    assert fresh.startswith("# DAY.md — Wed Nov-25 · the jam day, closing on the duet\n")
    assert "Today is for the mix-down" in fresh


def test_annotated_shape_header_is_recognized(tmp_path):
    # Seats annotate headers; the shape section is matched by prefix.
    day = tmp_path / "DAY.md"
    day.write_text(
        "# DAY.md — Tue Nov-24 · the long watch\n"
        f"\n{DAY_SHAPE_HEADER} (one paragraph, above the fold)\n"
        "\nHold the desk; the night train runs at 02:00.\n"
    )
    _utime(day, 2026, 11, 24, 18)
    result = rotate_day_files(tmp_path, DAY)
    assert result.shape_carried
    fresh = day.read_text()
    assert "Hold the desk; the night train runs at 02:00." in fresh


def test_bare_surface_still_rotates_with_placeholder_seed(tmp_path):
    # No title, no shape section: nothing to carry, placeholder seed.
    day = tmp_path / "DAY.md"
    day.write_text("tuesday notes\n")
    _utime(day, 2026, 11, 24, 18)
    result = rotate_day_files(tmp_path, DAY)
    assert not result.shape_carried
    fresh = day.read_text()
    assert fresh.startswith(f"# DAY.md — Wed Nov-25 · {DAY_SHAPE_PLACEHOLDER}\n")
    assert DAY_SHAPE_PROMPT in fresh


def test_cron_rotation_announces_the_shape_carry(tmp_path, monkeypatch):
    from kon.ui.cron import CronMixin

    day = tmp_path / "DAY.md"
    day.write_text(_filled_surface())
    _utime(day, 2026, 11, 24, 18)
    cron = tmp_path / "CRON.md"
    cron.write_text("0 9 * * * DAY 2\n")
    parsed = parse_cron_content("0 9 * * * DAY 2\n", str(cron))

    harness = CronMixin.__new__(CronMixin)
    harness._cwd = str(tmp_path)
    harness._cron_retry_timers = {}
    harness._cron_poll_timer = None
    harness._day_rotation_announced = ""
    announcements: list[str] = []
    monkeypatch.setattr(
        type(harness),
        "_announce_day",
        lambda self, text, warning=False: announcements.append(text),
    )
    harness._rotate_day_files(parsed, datetime(2026, 11, 25, 9, 0, 0))
    text = announcements[-1]
    assert "shape carried forward" in text
    assert "fresh DAY.md" in text
