"""Tests for the DAY system.

Three layers, like the scheduler's own tests:

- the parser: ``<cron-expr> DAY [N]`` super-object lines (and everything
  that must NOT become one — the seats' ``DAY.md ...`` pilot lines, bare
  prose, lowercase ``day``);
- the rotation: the DAY.md -> YESTERDAY.md -> JOURNAL/ trio against real
  temp files (idempotence, journal dating by mtime, collision suffixing,
  the stale-mtime seed rule);
- the scheduler: the DAY fire (budget open, prompt injection, gate/busy
  deferral) and the DAY pulse (uniquely-tracked budget — LATER pulses
  never decrement it; live CRON.md budget edits raise the remaining
  count without a restart).
"""

import os
import time
from datetime import date, datetime

from kon import get_config
from kon.context.cron import CronJob, parse_cron_content
from kon.context.day import (
    DAY_SHAPE_CARRY_NOTE,
    DAY_SHAPE_HEADER,
    DAY_SHAPE_PROMPT,
    ROTATED_PROVENANCE,
    rotate_day_files,
)
from kon.ui.cron import CronMixin

# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def test_bare_day_line_is_a_super_object():
    jobs = parse_cron_content("0 9 * * 1-5 DAY\n", "/tmp/CRON.md")
    assert len(jobs) == 1
    assert jobs[0].super_object == "DAY"
    assert jobs[0].day_pulses is None  # [day].pulses default applies
    assert jobs[0].key.endswith("\nDAY")


def test_day_line_with_pulse_budget():
    jobs = parse_cron_content("0 20 * * * DAY 4\n", "/tmp/CRON.md")
    assert len(jobs) == 1
    assert jobs[0].super_object == "DAY"
    assert jobs[0].day_pulses == 4


def test_day_line_with_budget_and_req_tag():
    jobs = parse_cron_content("0 20 * * * DAY 2 REQ\n", "/tmp/CRON.md")
    assert len(jobs) == 1
    assert jobs[0].super_object == "DAY"
    assert jobs[0].day_pulses == 2
    assert jobs[0].required is True


def test_daymd_pilot_line_is_a_normal_job():
    # The pre-DAY-system pilot lines start with the literal "DAY.md" —
    # never super-objects.
    jobs = parse_cron_content(
        "0 20 * * * DAY.md hour: read ~/DAY.md headers write today REQ\n", "/tmp/CRON.md"
    )
    assert len(jobs) == 1
    assert jobs[0].super_object == ""
    assert jobs[0].day_pulses is None


def test_lowercase_day_and_prose_are_normal_jobs():
    jobs = parse_cron_content("0 9 * * * day\n0 9 * * * DAY lots of prose here\n", "/tmp/CRON.md")
    assert all(job.super_object == "" for job in jobs)


def test_day_key_excludes_the_pulse_budget():
    # Editing the budget mid-day must not reset the DAY fire clock.
    a = parse_cron_content("0 9 * * * DAY 2\n", "/tmp/CRON.md")[0]
    b = parse_cron_content("0 9 * * * DAY 4\n", "/tmp/CRON.md")[0]
    assert a.key == b.key


def test_agent_tagged_day_word_is_a_normal_job():
    jobs = parse_cron_content("0 9 * * * DAY Agent:~/agents/hearth\n", "/tmp/CRON.md")
    assert len(jobs) == 1
    assert jobs[0].super_object == ""
    assert jobs[0].agent == "~/agents/hearth"


# ---------------------------------------------------------------------------
# Rotation
# ---------------------------------------------------------------------------


def _mktime(y, m, d, hh=12, mm=0):
    return time.mktime((y, m, d, hh, mm, 0, 0, 0, -1))


def _utime(path, y, m, d, hh=12, mm=0):
    ts = _mktime(y, m, d, hh, mm)
    os.utime(path, (ts, ts))


def _seed_trio(tmp_path, day_text="tuesday notes\n", yest_text="monday notes\n"):
    day, yest = tmp_path / "DAY.md", tmp_path / "YESTERDAY.md"
    day.write_text(day_text)
    yest.write_text(yest_text)
    _utime(day, 2026, 11, 24, 18)  # written Tuesday
    _utime(yest, 2026, 11, 23, 10)  # written Monday
    return day, yest


def test_rotation_moves_the_trio(tmp_path):
    day, yest = _seed_trio(tmp_path)
    result = rotate_day_files(tmp_path, date(2026, 11, 25))
    assert result.rolled and result.day_reset
    assert result.journaled is not None and result.journaled.endswith("2026-11-23.md")
    # yesterday's surface banked under ITS write-day
    assert (tmp_path / "JOURNAL" / "2026-11-23.md").read_text() == "monday notes\n"
    # DAY.md rolled into YESTERDAY.md, carrying its true write-day
    assert yest.read_text() == "tuesday notes\n"
    assert date.fromtimestamp(yest.stat().st_mtime) == date(2026, 11, 24)
    # a fresh working surface: the day's title + shape skeleton at the top
    # (the seed contract), then the provenance line — nothing
    # carried, so the fresh file says where yesterday went
    fresh = day.read_text()
    assert fresh.startswith("# DAY.md — Wed Nov-25 · (the day's shape — fill in)\n")
    assert "## The Day — what today is for" in fresh
    assert ROTATED_PROVENANCE in fresh
    assert fresh.index(DAY_SHAPE_HEADER) < fresh.index(ROTATED_PROVENANCE)
    assert (tmp_path / ".day-state.json").exists()


def test_rotation_is_idempotent_per_day(tmp_path):
    _seed_trio(tmp_path)
    first = rotate_day_files(tmp_path, date(2026, 11, 25))
    assert first.did_something
    second = rotate_day_files(tmp_path, date(2026, 11, 25))
    assert second.already_current and not second.did_something


def test_rotation_journal_dates_follow_the_roll_chain(tmp_path):
    _seed_trio(tmp_path)
    rotate_day_files(tmp_path, date(2026, 11, 25))
    rotate_day_files(tmp_path, date(2026, 11, 26))
    # tuesday's surface journals under the 24th, not the rotation day
    names = sorted(p.name for p in (tmp_path / "JOURNAL").iterdir())
    assert names == ["2026-11-23.md", "2026-11-24.md"]


def test_rotation_never_overwrites_a_journal_entry(tmp_path):
    _seed_trio(tmp_path)
    (tmp_path / "JOURNAL").mkdir()
    (tmp_path / "JOURNAL" / "2026-11-23.md").write_text("already archived\n")
    result = rotate_day_files(tmp_path, date(2026, 11, 25))
    assert result.journaled is not None and result.journaled.endswith("2026-11-23-2.md")
    assert (tmp_path / "JOURNAL" / "2026-11-23.md").read_text() == "already archived\n"


def test_rotation_seeds_without_rotating_a_fresh_surface(tmp_path):
    # No state file + DAY.md written today = today's seat is already
    # working; seed the clock, rotate nothing.
    day = tmp_path / "DAY.md"
    day.write_text("today's fresh notes\n")
    _utime(day, 2026, 11, 25, 9)
    result = rotate_day_files(tmp_path, date(2026, 11, 25))
    assert result.seeded and not result.did_something
    assert day.read_text() == "today's fresh notes\n"
    # the next day rotates it normally
    nxt = rotate_day_files(tmp_path, date(2026, 11, 26))
    assert nxt.rolled and (tmp_path / "YESTERDAY.md").read_text() == "today's fresh notes\n"


def test_rotation_creates_day_md_when_missing(tmp_path):
    yest = tmp_path / "YESTERDAY.md"
    yest.write_text("monday notes\n")
    _utime(yest, 2026, 11, 23, 10)
    result = rotate_day_files(tmp_path, date(2026, 11, 25))
    assert result.journaled is not None
    # even a bare adoption seed is shaped: title + skeleton ()
    fresh = (tmp_path / "DAY.md").read_text()
    assert fresh.startswith("# DAY.md — Wed Nov-25 · (the day's shape — fill in)\n")
    assert "## The Day — what today is for" in fresh


def test_rotation_without_state_and_stale_day_rotates(tmp_path):
    # Eva offline across midnight: no state file, DAY.md last written
    # yesterday -> rotate on the first poll of the new day.
    _seed_trio(tmp_path)
    result = rotate_day_files(tmp_path, date(2026, 11, 25))
    assert result.rolled


# ---------------------------------------------------------------------------
# The custody receipt: last_run in .day-state.json
# ---------------------------------------------------------------------------


def _state(tmp_path):
    import json

    return json.loads((tmp_path / ".day-state.json").read_text(encoding="utf-8"))


def test_rotation_receipt_records_the_seed_hash(tmp_path):
    import hashlib

    _seed_trio(tmp_path)
    rotate_day_files(tmp_path, date(2026, 11, 25))
    state = _state(tmp_path)
    assert state["last_rotation"] == "2026-11-25"
    receipt = state["last_run"]
    assert receipt["kind"] == "rotation"
    assert receipt["rolled"] is True and receipt["day_reset"] is True
    assert receipt["journaled"].endswith("2026-11-23.md")
    # the hash is the custody anchor: the file on disk IS the run's write
    live = hashlib.sha256((tmp_path / "DAY.md").read_bytes()).hexdigest()
    assert receipt["day_md_sha256"] == live


def test_receipt_detects_a_post_rotation_heal(tmp_path):
    # The BJBJBH repro #2 read: a seat heals the fresh seed at 00:16 and
    # doubts the file at 02:15. One sha compare settles it — the heal
    # diverges from the receipt, so the seat's write DID land.
    import hashlib

    _seed_trio(tmp_path)
    rotate_day_files(tmp_path, date(2026, 11, 25))
    day = tmp_path / "DAY.md"
    day.write_text("# DAY.md — Tue Nov-25 · healed by hand\n")
    receipt = _state(tmp_path)["last_run"]
    live = hashlib.sha256(day.read_bytes()).hexdigest()
    assert receipt["day_md_sha256"] != live


def test_already_current_poll_writes_no_state(tmp_path):
    # Zero churn: the idempotent poll must not touch the state file (its
    # mtime is part of the custody story).
    _seed_trio(tmp_path)
    rotate_day_files(tmp_path, date(2026, 11, 25))
    state_path = tmp_path / ".day-state.json"
    before = (state_path.read_bytes(), state_path.stat().st_mtime_ns)
    time.sleep(0.01)
    rotate_day_files(tmp_path, date(2026, 11, 25))
    after = (state_path.read_bytes(), state_path.stat().st_mtime_ns)
    assert before == after


def test_seeded_branch_records_a_seeded_receipt(tmp_path):
    day = tmp_path / "DAY.md"
    day.write_text("today's fresh notes\n")
    _utime(day, 2026, 11, 25, 9)
    result = rotate_day_files(tmp_path, date(2026, 11, 25))
    assert result.seeded
    receipt = _state(tmp_path)["last_run"]
    assert receipt["kind"] == "seeded"
    import hashlib

    assert receipt["day_md_sha256"] == hashlib.sha256(day.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# The smart roll: checkboxes do the bookkeeping
# ---------------------------------------------------------------------------


def test_open_tasks_carry_forward_and_done_rows_fall(tmp_path):
    day_text = (
        "# Tuesday\n\n"
        "## Today is for\n"
        "- [x] shipped the wheel\n"
        "- [ ] still waiting on the operator's word\n"
        "  continuation context rides along\n"
        "- prose is not a todo list\n"
        "- [X] uppercase done counts too\n"
    )
    day, yest = _seed_trio(tmp_path, day_text=day_text)
    result = rotate_day_files(tmp_path, date(2026, 11, 25))
    assert result.rolled and result.carried_tasks == 1
    # the done record: checked rows + prose stayed, the open row is gone
    rolled = yest.read_text()
    assert "- [x] shipped the wheel" in rolled
    assert "- [X] uppercase done counts too" in rolled
    assert "- prose is not a todo list" in rolled
    assert "still waiting on the operator's word" not in rolled
    assert "continuation context" not in rolled
    assert not rolled.startswith("## Carried forward")
    # the fresh surface opens shaped (), the open row seeded
    # under the carry header below the skeleton
    fresh = day.read_text()
    assert fresh.startswith("# DAY.md — Wed Nov-25 · (the day's shape — fill in)\n")
    assert fresh.index(DAY_SHAPE_HEADER) < fresh.index("## Carried forward")
    assert "- [ ] still waiting on the operator's word" in fresh
    assert "continuation context rides along" in fresh


def test_a_fully_carried_region_leaves_no_empty_header_behind(tmp_path):
    # Yesterday's DAY.md was itself a seed: '## Carried forward' holding
    # only open rows. All of them carry again — the header must not haunt
    # the done record.
    day_text = (
        "## Carried forward\n\n"
        "- [ ] the row that didn't finish\n"
        "- [ ] and another\n\n"
        "# Tuesday prose section\n\n"
        "notebook weight stays put\n"
    )
    day, yest = _seed_trio(tmp_path, day_text=day_text)
    result = rotate_day_files(tmp_path, date(2026, 11, 25))
    assert result.carried_tasks == 2
    rolled = yest.read_text()
    assert "## Carried forward" not in rolled
    assert "the row that didn't finish" not in rolled
    assert "# Tuesday prose section" in rolled
    fresh = day.read_text()
    assert fresh.startswith("# DAY.md — Wed Nov-25 · (the day's shape — fill in)\n")
    assert fresh.index(DAY_SHAPE_HEADER) < fresh.index("## Carried forward")
    assert "- [ ] and another" in fresh


def test_a_carry_region_with_done_rows_keeps_its_header(tmp_path):
    day_text = "## Carried forward\n\n- [x] one got done after all\n- [ ] one still open\n"
    day, yest = _seed_trio(tmp_path, day_text=day_text)
    rotate_day_files(tmp_path, date(2026, 11, 25))
    rolled = yest.read_text()
    assert "## Carried forward" in rolled
    assert "- [x] one got done after all" in rolled
    assert "still open" not in rolled
    assert "- [ ] one still open" in day.read_text()


def test_notes_map_renders_into_yesterday_newest_first(tmp_path):
    notes = tmp_path / "NOTES"
    notes.mkdir()
    old = notes / "old-watch.md"
    new = notes / "standing-offer.md"
    old.write_text("# Old watch\nbody")
    new.write_text("# Standing offer on the operator's word\nbody")
    _utime(old, 2026, 11, 20, 9)
    _utime(new, 2026, 11, 24, 15)
    day, yest = _seed_trio(tmp_path)
    result = rotate_day_files(tmp_path, date(2026, 11, 25))
    assert result.notes_mapped == 2
    rolled = yest.read_text()
    assert "## NOTES/ — the time-sensitive map" in rolled
    assert (
        "[standing-offer.md](NOTES/standing-offer.md) — Standing offer on"
        " the operator's word (touched 2026-11-24)" in rolled
    )
    assert "[old-watch.md](NOTES/old-watch.md) — Old watch (touched 2026-11-20)" in rolled
    assert rolled.index("standing-offer.md") < rolled.index("old-watch.md")
    # the fresh DAY.md has no reflection library and nothing carried:
    # the provenance line seeds under the title + shape skeleton (a roll
    # moved a surface; say where it went)
    fresh = day.read_text()
    assert fresh.startswith("# DAY.md — Wed Nov-25 · (the day's shape — fill in)\n")
    assert ROTATED_PROVENANCE in fresh


def test_notes_map_replaces_the_previous_render(tmp_path):
    # An empty-DAY stretch leaves YESTERDAY.md standing with its old map;
    # the next real roll must replace it, not append a second one.
    notes = tmp_path / "NOTES"
    notes.mkdir()
    (notes / "watch.md").write_text("# The watch\n")
    day, yest = _seed_trio(tmp_path)
    rotate_day_files(tmp_path, date(2026, 11, 25))
    assert yest.read_text().count("## NOTES/") == 1
    # day 2: a new note appears, DAY.md holds a new surface, rotation runs
    (notes / "sweep.md").write_text("# The sweep\n")
    day.write_text("- [ ] today's row\n")
    _utime(day, 2026, 11, 25, 18)
    result = rotate_day_files(tmp_path, date(2026, 11, 26))
    assert result.notes_mapped == 2
    rolled = yest.read_text()
    assert rolled.count("## NOTES/") == 1
    assert "sweep.md" in rolled


def test_reflection_links_seed_the_fresh_day(tmp_path):
    lib = tmp_path / "Library" / "Reflection" / "2026" / "11" / "27"
    lib.mkdir(parents=True)
    old = lib / "reflection-21-03-00.md"
    new = lib / "reflection-21-03-12.md"
    old.write_text("---\npersona: reflection\n---\nolder\n")
    new.write_text("---\npersona: reflection\n---\nnewest\n")
    _utime(old, 2026, 11, 20, 21)
    _utime(new, 2026, 11, 27, 21)
    (tmp_path / "Library" / "Reflection" / "LATEST.md").symlink_to(new)
    day, _yest = _seed_trio(tmp_path)
    result = rotate_day_files(tmp_path, date(2026, 11, 28))
    assert result.reflections_linked == 3
    fresh = day.read_text()
    assert "## Inner Self — the Persona Engine Library" in fresh
    assert "[LATEST.md](Library/Reflection/LATEST.md)" in fresh
    assert (
        "[reflection-21-03-12.md](Library/Reflection/2026/11/27/"
        "reflection-21-03-12.md) — 2026-11-27" in fresh
    )
    assert fresh.index("reflection-21-03-12.md") < fresh.index("reflection-21-03-00.md")


def test_reflection_links_cap_at_three_dated_entries(tmp_path):
    lib = tmp_path / "Library" / "Reflection" / "2026" / "11"
    lib.mkdir(parents=True)
    for d in (20, 21, 22, 23):
        p = lib / f"{d:02d}" / f"reflection-{d}.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("entry\n")
        _utime(p, 2026, 11, d, 21)
    day, _yest = _seed_trio(tmp_path)
    result = rotate_day_files(tmp_path, date(2026, 11, 25))
    assert result.reflections_linked == 3
    fresh = day.read_text()
    assert "reflection-23.md" in fresh
    assert "reflection-20.md" not in fresh


def test_smart_toggles_restore_the_plain_rotation(tmp_path):
    day_text = "- [ ] open row\n- [x] done row\n"
    day, yest = _seed_trio(tmp_path, day_text=day_text)
    (tmp_path / "NOTES").mkdir()
    (tmp_path / "NOTES" / "a.md").write_text("# A\n")
    (tmp_path / "Library").mkdir()
    result = rotate_day_files(
        tmp_path,
        date(2026, 11, 25),
        carry_open_tasks=False,
        notes_map=False,
        reflection_links=False,
    )
    assert result.rolled and result.carried_tasks == 0
    assert result.notes_mapped == 0 and result.reflections_linked == 0
    assert yest.read_text() == day_text  # byte-exact roll
    # all toggles off = the plain rotation: a moved surface still says where
    # it went (provenance is part of the seed, not a smart toggle) — and the
    # title + shape skeleton still lead: the seed contract has no toggle
    # ()
    fresh = day.read_text()
    assert fresh.startswith("# DAY.md — Wed Nov-25 · (the day's shape — fill in)\n")
    assert "## The Day — what today is for" in fresh
    assert ROTATED_PROVENANCE in fresh


def test_cron_rotation_announces_the_smart_parts(tmp_path, monkeypatch):
    day_text = "- [ ] an open row\n"
    _seed_trio(tmp_path, day_text=day_text)
    (tmp_path / "NOTES").mkdir()
    (tmp_path / "NOTES" / "watch.md").write_text("# The watch\n")
    cron = _write_day_cron(tmp_path)
    h = _DayHarness(tmp_path)
    announcements: list[str] = []
    monkeypatch.setattr(
        type(h), "_announce_day", lambda self, text, warning=False: announcements.append(text)
    )
    parsed = parse_cron_content("0 9 * * * DAY 2\n", str(cron))
    h._rotate_day_files(parsed, datetime(2026, 11, 25, 9, 0, 0))
    text = announcements[-1]
    assert "1 row(s) carried forward" in text
    assert "NOTES/ map (1)" in text
    assert "fresh DAY.md" in text


# ---------------------------------------------------------------------------
# Scheduler: the DAY fire and the DAY pulse
# ---------------------------------------------------------------------------


class _FakeChat:
    def __init__(self):
        self.user_messages: list[str] = []
        self.info_messages: list[str] = []

    def add_user_message(self, content, **kw):
        self.user_messages.append(content)

    def add_info_message(self, content, **kw):
        self.info_messages.append(content)


class _RecordedCoroutine:
    def __init__(self, prompt):
        self.prompt = prompt

    def __await__(self):
        if False:
            yield  # pragma: no cover
        return self.prompt


class _DayHarness(CronMixin):
    """CronMixin with the run machinery faked (later clock included).

    The DAY fire clock is pinned too: production stamps real wall time
    when the day opens, which would make this suite pass only on the
    calendar day its fixed polls happen to name (the exact wall-clock
    sensitivity  calls out).
    """

    _gated = False

    def __init__(self, tmp_path):
        self.run_worker_calls = []
        self._is_running = False
        self._compacting = False
        self._cwd = str(tmp_path)
        self._cron_last_fired = {}
        self._cron_retry_timers = {}
        self._cron_poll_timer = None
        self._config_cron_last_fired = {}
        self._pending_queue = []
        self.chat = _FakeChat()
        self.injected: list[str] = []
        self._later_last_activity = time.monotonic() - 10_000.0  # long idle
        self._later_resolved = set()
        self._later_pulses_fired = 0

    def query_one(self, selector, widget_type=None):
        return self.chat

    def run_worker(self, coro, exclusive=False):
        self.run_worker_calls.append(coro)

    def _run_agent(self, prompt):
        self.injected.append(prompt)
        return _RecordedCoroutine(prompt)

    def _reset_later_budget(self):
        self._later_pulses_fired = 0

    def _later_quiet_active(self):
        return False

    def _persona_gate_active(self):
        return bool(self._gated)

    def _fire_day(self, job: CronJob, now: datetime | None = None) -> bool:
        return super()._fire_day(job, now or _DAY_NOW)


def _write_day_cron(tmp_path, line="0 9 * * * DAY 2\n"):
    cron = tmp_path / "CRON.md"
    cron.write_text(line)
    return cron


# The fixed day this suite lives on: the DAY fire stamps the day it opens
# and every pulse poll must land on that same date. Real wall time would
# confine the suite to 2026-11-25 forever.
_DAY_NOW = datetime(2026, 11, 25, 9, 0, 0)  # the "0 9 * * *" fire moment
_POLL_NOW = datetime(2026, 11, 25, 12, 0, 0)  # a later poll, same day


def _poll_pulse(h, parsed, now=None):
    h._poll_day_pulse(parsed, now or _POLL_NOW)


def _idle(h):
    """Simulate the run finishing and a full idle window elapsing."""
    h._is_running = False
    h._later_last_activity = time.monotonic() - 10_000.0


def test_day_fire_opens_the_budget_and_injects(tmp_path):
    _write_day_cron(tmp_path)
    h = _DayHarness(tmp_path)
    job = parse_cron_content("0 9 * * * DAY 2\n", str(tmp_path / "CRON.md"))[0]
    assert h._fire_day(job) is True
    assert h._is_running
    assert h._day_pulses_used == 0
    assert h._day_started_date == _DAY_NOW.strftime("%Y-%m-%d")
    assert len(h.injected) == 1
    assert "Read DAY.md" in h.injected[0]
    assert '<day schedule="0 9 * * *" kind="start" pulses="2" remaining="2">' in h.injected[0]


def test_day_fire_defers_while_busy_or_gated(tmp_path):
    _write_day_cron(tmp_path)
    h = _DayHarness(tmp_path)
    job = parse_cron_content("0 9 * * * DAY\n", str(tmp_path / "CRON.md"))[0]
    h._is_running = True
    assert h._fire_day(job) is False  # slot stays due
    h._is_running = False
    h._gated = True
    assert h._fire_day(job) is False
    h._gated = False
    assert h._fire_day(job) is True


def test_day_pulse_fires_after_idle_and_counts(tmp_path):
    cron = _write_day_cron(tmp_path)
    h = _DayHarness(tmp_path)
    job = parse_cron_content("0 9 * * * DAY 2\n", str(cron))[0]
    h._fire_day(job)
    _idle(h)
    parsed = parse_cron_content("0 9 * * * DAY 2\n", str(cron))

    _poll_pulse(h, parsed)
    assert len(h.injected) == 2  # the pulse rode the long-idle clock
    assert h._day_pulses_used == 1
    assert h._later_pulses_fired == 0  # _reset_later_budget ran
    assert 'kind="pulse"' in h.injected[-1]
    assert 'remaining="1"' in h.injected[-1]

    _idle(h)
    _poll_pulse(h, parsed)
    assert h._day_pulses_used == 2
    assert 'remaining="0"' in h.injected[-1]

    # budget spent: no more injections, one visible notice
    _idle(h)
    _poll_pulse(h, parsed)
    _idle(h)
    _poll_pulse(h, parsed)
    assert len(h.injected) == 3  # fire + two pulses; the budget held at 2
    spent = [m for m in h.chat.info_messages if "Day budget spent" in m]
    assert len(spent) == 1


def test_later_pulses_do_not_decrement_the_day_budget(tmp_path):
    # "uniquely tracked": only _poll_day_pulse spends the DAY budget; a
    # later-style pulse that bumps max_laters accounting leaves it alone.
    cron = _write_day_cron(tmp_path)
    h = _DayHarness(tmp_path)
    job = parse_cron_content("0 9 * * * DAY 2\n", str(cron))[0]
    h._fire_day(job)
    h._later_pulses_fired = 5  # a LATER pulse fired from the later poll
    _idle(h)
    parsed = parse_cron_content("0 9 * * * DAY 2\n", str(cron))
    _poll_pulse(h, parsed)
    assert h._day_pulses_used == 1  # untouched by the LATER accounting


def test_day_budget_edit_in_cron_raises_remaining_without_restart(tmp_path):
    cron = _write_day_cron(tmp_path)
    h = _DayHarness(tmp_path)
    job = parse_cron_content("0 9 * * * DAY 2\n", str(cron))[0]
    h._fire_day(job)
    parsed = parse_cron_content("0 9 * * * DAY 2\n", str(cron))
    _idle(h)
    _poll_pulse(h, parsed)
    _idle(h)
    _poll_pulse(h, parsed)
    assert h._day_pulses_used == 2
    _idle(h)
    _poll_pulse(h, parsed)  # spent
    assert len(h.injected) == 3
    # the seat edits its DAY line during the HEARTBEAT: 2 -> 4
    cron.write_text("0 9 * * * DAY 4\n")
    parsed = parse_cron_content("0 9 * * * DAY 4\n", str(cron))
    _idle(h)
    _poll_pulse(h, parsed)
    assert h._day_pulses_used == 3
    assert 'remaining="1"' in h.injected[-1]


def test_day_pulse_waits_without_a_day_fire(tmp_path):
    cron = _write_day_cron(tmp_path)
    h = _DayHarness(tmp_path)
    parsed = parse_cron_content("0 9 * * * DAY 2\n", str(cron))
    _poll_pulse(h, parsed)  # no _day_started_date for today: no-op
    assert h.injected == []


def test_day_pulse_freezes_under_the_wake_gate(tmp_path):
    cron = _write_day_cron(tmp_path)
    h = _DayHarness(tmp_path)
    job = parse_cron_content("0 9 * * * DAY 2\n", str(cron))[0]
    h._fire_day(job)
    _idle(h)
    h._gated = True
    parsed = parse_cron_content("0 9 * * * DAY 2\n", str(cron))
    _poll_pulse(h, parsed)
    assert h.injected == [h.injected[0]]  # only the DAY fire itself
    assert h._day_pulses_used == 0  # frozen, not spent


def test_day_pulse_respects_the_idle_window(tmp_path):
    cron = _write_day_cron(tmp_path)
    h = _DayHarness(tmp_path)
    job = parse_cron_content("0 9 * * * DAY 2\n", str(cron))[0]
    h._fire_day(job)
    _idle(h)
    h._later_last_activity = time.monotonic()  # user just typed
    parsed = parse_cron_content("0 9 * * * DAY 2\n", str(cron))
    _poll_pulse(h, parsed)
    assert h._day_pulses_used == 0
    assert len(h.injected) == 1


def test_day_pulse_budget_zero_means_no_pulses(tmp_path):
    cron = _write_day_cron(tmp_path, "0 9 * * * DAY 0\n")
    h = _DayHarness(tmp_path)
    job = parse_cron_content("0 9 * * * DAY 0\n", str(cron))[0]
    h._fire_day(job)
    parsed = parse_cron_content("0 9 * * * DAY 0\n", str(cron))
    _idle(h)
    _poll_pulse(h, parsed)
    assert h._day_pulses_used == 0
    assert len(h.injected) == 1  # the DAY fire only


def test_day_budget_defaults_from_config_for_a_bare_day_line(tmp_path, monkeypatch):
    cfg = get_config()
    monkeypatch.setattr(cfg.day, "pulses", 4)
    cron = _write_day_cron(tmp_path, "0 9 * * * DAY\n")
    h = _DayHarness(tmp_path)
    job = parse_cron_content("0 9 * * * DAY\n", str(cron))[0]
    assert h._day_budget(job) == 4
    h._fire_day(job)
    assert '<day schedule="0 9 * * *" kind="start" pulses="4"' in h.injected[0]


def test_day_pulse_ends_when_the_day_line_is_removed(tmp_path):
    cron = _write_day_cron(tmp_path)
    h = _DayHarness(tmp_path)
    job = parse_cron_content("0 9 * * * DAY 2\n", str(cron))[0]
    h._fire_day(job)
    cron.unlink()
    _idle(h)
    _poll_pulse(h, None)
    assert h._day_pulses_used == 0


def test_fire_day_clock_is_injectable(tmp_path):
    # The seam behind the fix: _fire_day takes the poll clock so the day
    # it opens is chosen by the caller, never read off the wall — here a
    # midnight-adjacent fire must pulse under the date it stamped, not
    # whichever day the poll happens to land on.
    cron = _write_day_cron(tmp_path, "0 9 * * * DAY 1\n")
    h = _DayHarness(tmp_path)
    job = parse_cron_content("0 9 * * * DAY 1\n", str(cron))[0]
    last_minute = datetime(2027, 3, 14, 23, 59, 0)
    assert h._fire_day(job, now=last_minute) is True
    assert h._day_started_date == "2027-03-14"
    _idle(h)
    _poll_pulse(h, parse_cron_content("0 9 * * * DAY 1\n", str(cron)), now=last_minute)
    assert len(h.injected) == 2
    assert h._day_pulses_used == 1


# ---------------------------------------------------------------------------
# The carry region + the bare seed (a seat's 00:13 mangle read)
# ---------------------------------------------------------------------------


def test_annotated_carry_header_is_recognized_and_bullets_carry(tmp_path):
    """a seat's shape: the seat renames the carry header and carries its
    waits as PLAIN BULLETS. The header is matched by prefix and every bullet
    under it is an open row by definition — they carry into the fresh
    DAY.md instead of silently sinking into YESTERDAY.md's archive."""
    day_text = (
        "# Tuesday\n\n"
        "## Today is for\n"
        "1. **✅ 10:0x — shipped a thing**\n"
        "2. **the waits (all the operator's pen)**\n\n"
        "## Carried forward (open rows, oldest first)\n\n"
        "- **NOK v1** — the operator's read + sign-off; their pen, resting.\n"
        "- **The review verdict** — the nod opens the words-lane read.\n"
        "  continuation context rides along\n"
    )
    _seed_trio(tmp_path, day_text=day_text)
    result = rotate_day_files(tmp_path, date(2026, 11, 25))
    assert result.rolled
    assert result.carried_bullets == 2, "both bullet rows carry"
    assert result.carried_tasks == 0
    fresh = (tmp_path / "DAY.md").read_text()
    assert "## Carried forward\n" in fresh, "the seed re-headers the carried rows"
    assert "**NOK v1**" in fresh and "**The review verdict**" in fresh
    assert "continuation context rides along" in fresh
    # the roll keeps the day prose and the done row, loses nothing
    rolled = (tmp_path / "YESTERDAY.md").read_text()
    assert "shipped a thing" in rolled
    assert "NOK v1" not in rolled, "carried bullets must not also stay in the roll"
    assert "Carried forward" not in rolled, "an all-carried region leaves no header behind"


def test_body_bullets_outside_the_carry_region_stay_in_the_roll(tmp_path):
    """The bullet-carry is scoped to the carry region: a bullet in the day's
    body is prose-shaped notebook weight and stays in the roll."""
    day_text = (
        "# Tuesday\n\n"
        "- a plain body bullet — notebook weight, not a carry row\n\n"
        "## Carried forward\n\n"
        "- [ ] a real checkbox row\n"
    )
    _seed_trio(tmp_path, day_text=day_text)
    result = rotate_day_files(tmp_path, date(2026, 11, 25))
    assert result.rolled and result.carried_tasks == 1
    assert result.carried_bullets == 0, "body bullets are not carry rows"
    rolled = (tmp_path / "YESTERDAY.md").read_text()
    assert "a plain body bullet" in rolled


def test_done_and_open_mixed_bullet_region_keeps_header(tmp_path):
    """A carry region with a done checkbox under it keeps its header in the
    roll (the done row's home), while open bullets still carry."""
    day_text = (
        "## Carried forward (open rows, oldest first)\n\n"
        "- [x] finished yesterday afternoon\n"
        "- **still waiting** — an open bullet\n"
    )
    _seed_trio(tmp_path, day_text=day_text)
    result = rotate_day_files(tmp_path, date(2026, 11, 25))
    assert result.rolled and result.carried_bullets == 1
    rolled = (tmp_path / "YESTERDAY.md").read_text()
    assert "Carried forward" in rolled
    assert "finished yesterday afternoon" in rolled
    fresh = (tmp_path / "DAY.md").read_text()
    assert "**still waiting**" in fresh


def test_bare_roll_seeds_the_provenance_line(tmp_path):
    """A roll that moves a full surface but carries nothing seeds the
    provenance line — the fresh shell must never read as data loss (the
    1,222B-stub wake into a reflection-links-only DAY.md)."""
    day_text = "# Tuesday\n\nAll done and journaled elsewhere.\n"
    _seed_trio(tmp_path, day_text=day_text)
    result = rotate_day_files(tmp_path, date(2026, 11, 25))
    assert result.rolled
    assert result.carried_tasks == 0 and result.carried_bullets == 0
    fresh = (tmp_path / "DAY.md").read_text()
    assert ROTATED_PROVENANCE in fresh
    assert "YESTERDAY.md" in fresh


def test_provenance_line_absent_when_rows_carried(tmp_path):
    """Carried rows at the top already prove continuity — no provenance
    line needed."""
    day_text = "# Tuesday\n\n- [ ] an open row\n"
    _seed_trio(tmp_path, day_text=day_text)
    result = rotate_day_files(tmp_path, date(2026, 11, 25))
    assert result.rolled and result.carried_tasks == 1
    fresh = (tmp_path / "DAY.md").read_text()
    assert ROTATED_PROVENANCE not in fresh


def test_provenance_line_absent_when_nothing_rolled(tmp_path):
    """A missing DAY.md (nothing to roll) seeds the shaped bare skeleton —
    no provenance line (nothing moved, nothing to account for), but the
    title + shape contract still holds."""
    (tmp_path / "YESTERDAY.md").write_text("monday notes\n")
    result = rotate_day_files(tmp_path, date(2026, 11, 25))
    assert result.journaled is not None and not result.rolled
    fresh = (tmp_path / "DAY.md").read_text()
    assert ROTATED_PROVENANCE not in fresh
    assert fresh.startswith("# DAY.md — Wed Nov-25 · (the day's shape — fill in)\n")
    assert "## The Day — what today is for" in fresh


def test_seed_opens_with_title_and_shape_above_carried_rows(tmp_path):
    """The repro: the Dec-19 → Dec-20 midnight rotation seeded
    ``## Carried forward`` at the head of the file — no day header, no
    shape block — so a heartbeat waking before the seat's first edit read
    a shapeless surface. The seed contract: title + skeleton first, the
    title dated to the ROTATION day (Sun Dec-20), never the rolled day."""
    day_text = (
        "# DAY.md — Sat Dec-19 · the morning after\n\n"
        "## The Day — what today is for\n\n"
        "yesterday's shape prose.\n\n"
        "- [x] the done row of Dec-19\n"
        "- [ ] the open row that must carry\n"
    )
    day, _yest = _seed_trio(tmp_path, day_text=day_text)
    result = rotate_day_files(tmp_path, date(2026, 12, 20))
    assert result.rolled and result.carried_tasks == 1
    fresh = day.read_text()
    # the filled title shape carries ( — the Dec-23 repro class:
    # three seats healed the placeholder by hand each morning) — today's
    # date, yesterday's shape text, then the carried prose + re-aim note
    assert fresh.startswith("# DAY.md — Sun Dec-20 · the morning after\n")
    assert "## The Day — what today is for" in fresh
    assert "yesterday's shape prose." in fresh
    assert DAY_SHAPE_CARRY_NOTE in fresh  # re-aim note below the prose
    assert DAY_SHAPE_PROMPT not in fresh  # the fill-in prompt is replaced
    assert "## Carried forward" in fresh
    assert "- [ ] the open row that must carry" in fresh
    # the exact ordering the contract asks for: shape above carried rows,
    # and the title above everything
    assert fresh.index("## The Day — what today is for") < fresh.index("## Carried forward")
    assert fresh.index("# DAY.md — Sun Dec-20") < fresh.index(DAY_SHAPE_HEADER)
    # the carried prose lives in the shape section, not the carried rows
    assert fresh.index("yesterday's shape prose.") < fresh.index("## Carried forward")
    # the title placeholder does not masquerade as a task row (it must not
    # carry forward forever — it falls to the roll like any prose)
    assert result.carried_tasks == 1


def test_a_seeded_surface_rotates_cleanly_the_next_day(tmp_path):
    """Two generations: day 1 rolls a filled surface (the shape carries);
    day 2 rolls the fresh seed — the carried shape carries AGAIN (the
    seat never rewrote it: the words keep riding until the seat aims them
    anew), the carried row carries again, and each seed is dated to its
    own rotation day. The skeleton must never wed itself into the carry
    machinery it sits above."""
    day_text = "# DAY.md — Sat Dec-19 · shaped\n\n- [ ] the standing wait\n"
    day, yest = _seed_trio(tmp_path, day_text=day_text)
    rotate_day_files(tmp_path, date(2026, 12, 20))
    seeded = day.read_text()
    assert seeded.startswith("# DAY.md — Sun Dec-20 · shaped\n")
    # day 2's rotation: the seed becomes yesterday's surface
    _utime(day, 2026, 12, 20, 9)
    result = rotate_day_files(tmp_path, date(2026, 12, 21))
    assert result.rolled and result.carried_tasks == 1
    rolled = yest.read_text()
    assert "# DAY.md — Sun Dec-20 · shaped" in rolled
    assert "## The Day — what today is for" in rolled
    assert "## Carried forward" not in rolled  # empty header never haunts
    assert "- [ ] the standing wait" in day.read_text()
    assert day.read_text().startswith("# DAY.md — Mon Dec-21 · shaped\n")
