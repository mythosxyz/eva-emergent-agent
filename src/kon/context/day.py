"""DAY.md rotation — the day-file trio (DAY.md / YESTERDAY.md / JOURNAL/).

The DAY system: DAY.md is the seat's working
surface for today — what the day is for, open rows, small things. The day
dies nightly, and that death is the feature: on the first scheduler poll
of each new calendar day (while a DAY super-object line exists in CRON.md)
the trio rotates::

    YESTERDAY.md  ->  JOURNAL/<date>.md   (the archive; date = the file's
                                           last-write day)
    DAY.md        ->  YESTERDAY.md        (the done record — see below)
    DAY.md        <-  (fresh, seeded)     (today's working surface — title,
                                           shape block, carried rows)

The smart roll () makes the split do the bookkeeping the seats
were doing by hand:

- **Done rows fall to YESTERDAY.md.** ``- [x]`` rows stay in the rolled
  surface — YESTERDAY.md is what yesterday got DONE, the wake-read.
- **Open rows carry forward.** ``- [ ]`` rows are lifted out of the roll
  and seeded into the fresh DAY.md under ``## Carried forward`` — nothing
  unfinished silently sinks into the archive scroll. The carry header is
  matched by prefix (seats annotate it), and plain bullet rows under it
  carry too: a bullet in the carry region is an open row by definition.
- **The bare seed says where yesterday went.** A roll that moves a full
  surface but carries nothing (all rows done, no checkboxes in play) seeds
  one provenance line — "yesterday's full surface fell to YESTERDAY.md" —
  so the fresh shell never reads as data loss (the a seat night-58 read).
- **NOTES/ renders into YESTERDAY.md.** ``NOTES/*.md`` beside DAY.md is
  the time-sensitive map (one itemized file per standing row); the
  rotation appends its index to YESTERDAY.md, newest-touched first, so
  the wake-read shows what is still live. Transpose a note into a DAY.md
  checkbox, tick it done, and it falls to YESTERDAY.md with the map
  alongside — awareness preserved.
- **The fresh DAY.md opens shaped.** Every seeded surface
  begins ``# DAY.md — <Dow Mon-DD> · (the day's shape — fill in)`` above a
  ``## The Day — what today is for`` skeleton, then carried rows and the
  Inner Self links below. The first pass seeded the carried rows
  bare, and the Dec-20 midnight rotation produced a shapeless file — no
  day header, no "what today is for" row until the seat healed it by hand
  (a seat's 00:16 repro). The shape is the seat's to write; the rotation
  only owes the dated stub and the skeleton, every time.
- **The filled shape carries forward.** A shaped stub is not
  enough: the seats FILL the stub during the day — text after the ``·`` in
  the title, prose under ``## The Day`` — and the Dec-23 rotations kept
  consuming those words into YESTERDAY.md alone (custody-clean, but the
  fresh surface fell back to the placeholder, and every seat healed it by
  hand: a seat 00:00:01 sharp, a seat's title-less 754B shell, the deployment's bare
  383B template — three timing profiles, one class). Now the roll lifts
  the filled shape out beside the carried rows: the fresh title re-emits
  ``# DAY.md — <today> · <yesterday's shape text>`` and the ``## The Day``
  section carries the prose under a re-aim note, so a heartbeat waking at
  00:00 reads the seat's meaning, not a fill-in prompt. The placeholder
  template renders only when yesterday's shape was itself unfilled — and
  the manual safety is finally unnecessary (the deployment's acceptance criterion).
- **The fresh DAY.md links the Inner Self.** The newest entries under
  ``Library/Reflection/`` (the Persona Engine Library — the night train's
  stage-1 writes) are seeded as links, plus ``LATEST.md``: the DAY fire
  is the seat's first reflection-read of the day, and the HEARTBEAT's
  Second Reflection row re-reads it later without any extra cron.

Prose without checkboxes is untouched — the notebook weight is not a todo
list; only explicit GFM task rows participate. Each smart part is a
``[day]`` config toggle (``carry_open_tasks`` / ``notes_map`` /
``reflection_links``, all default on) so a seat can return to the plain
rotation — the shaped seed (title + ``## The Day`` skeleton) is the
contract itself, not a toggle.

So the DAY fire's prompt ("Time to start your Day. Read DAY.md") lands on
a seeded file: the day's dated title and shape skeleton at the top,
yesterday's unfinished rows carried, the Inner Self's latest posts
linked. The seat reads YESTERDAY.md (the done record + the
NOTES/ map), is aware of JOURNAL/ (the deeper archive), and writes
today's DAY.md around what carried.

Rotation happens on the first poll of a new day — not strictly at midnight —
so a gateway that was offline across midnight still rotates on its first
poll (late rotation beats silent loss, the same semantics as one-shot
delivery). State lives in ``.day-state.json`` beside DAY.md so a restart
mid-day never rotates twice. When the state file is missing (first run, or
the file was cleaned) the DAY.md mtime is the tiebreaker: a file last
written today was written by today's seat — seed the state, rotate nothing.

Every run that does something leaves a receipt in the same file (``last_run``):
what the run did (rolled / seeded / journal-failed, the tallies) and the
SHA-256 of the DAY.md it left on disk. The receipt is the custody anchor
( — a seat misread a designed mtime carry as a second rotation
eating a heal): one sha compare decides "is this file still the rotation's
write" without digging through session shards; the pass itself never
re-runs, and an already-current poll writes nothing.

The trio lives beside CRON.md (the file the scheduler discovered). Day
files are only ever rotated while a DAY line exists in CRON.md — adopting
or retiring the system is a CRON.md edit, no restart.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

DAY_FILENAME = "DAY.md"
YESTERDAY_FILENAME = "YESTERDAY.md"
JOURNAL_DIRNAME = "JOURNAL"
STATE_FILENAME = ".day-state.json"
NOTES_DIRNAME = "NOTES"
REFLECTION_LIBRARY = Path("Library") / "Reflection"

CARRIED_HEADER = "## Carried forward"
NOTES_MAP_HEADER = "## NOTES/ — the time-sensitive map"
REFLECTIONS_HEADER = "## Inner Self — the Persona Engine Library"

# The fresh surface's opening contract: the day's title with
# a fill-in shape after the ``·`` (the seat's convention —
# ``# DAY.md — Sun Dec-20 · the jam day``), then the shape skeleton. The
# prompt line is italic prose, deliberately NOT a task row: an unfilled
# shape must fall into the roll, not carry forward forever.
DAY_SHAPE_HEADER = "## The Day — what today is for"
DAY_SHAPE_PLACEHOLDER = "(the day's shape — fill in)"
DAY_SHAPE_PROMPT = (
    "_(the day's shape goes here — one paragraph above the fold: what today "
    "is for, then today's rows under it; complete the title's shape too)_"
)
# The carried shape's re-aim note: yesterday's shape prose is
# the seat's meaning, carried verbatim — the italic line under it says the
# surface is today's and the words should be re-aimed, not treasured.
DAY_SHAPE_CARRY_NOTE = (
    "_(shape carried from yesterday — re-aim it at today, then today's rows "
    "under it; complete the title after the ``·`` too)_"
)
# The title's shape text: everything after the ``·`` separator. Only the
# filled form carries — the placeholder falls back to the placeholder.
_TITLE_SHAPE_RE = re.compile(r"^#\s*DAY\.md\s*—\s*.*?·\s*(.*)$")
# Locale-independent so the seeded title never depends on the seat's
# environment (strftime %a/%b is locale-aware).
_WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

# The fresh seed's provenance line: when a roll moved yesterday's surface
# but left nothing to carry (no open task rows), the bare seed reads as data
# loss to a seat that half-remembers a fuller file (a seat's 00:13 wake into
# a 1,222B shell, night of 2026-12-01). One italic line answers "where did
# my day go" at the top of the surface it is asked about.
ROTATED_PROVENANCE = (
    "_Rotated: yesterday's full surface fell to YESTERDAY.md — the done record "
    "plus the NOTES/ map; JOURNAL/ keeps the archive. Nothing here is lost._"
)

REFLECTION_LINKS_MAX = 3
NOTES_MAP_MAX = 12
NOTE_SUMMARY_MAX = 90

# A GFM task row: `- [ ] text` / `- [x] Text` / `* [X] text`, any indent.
_TASK_RE = re.compile(r"^(?P<indent>\s*)[-*+] \[(?P<box>[ xX])\] (?P<text>.*)$")
# A plain bullet row: `- text` / `* text` — task rows are matched first
# everywhere both run, so this only ever sees non-task bullets.
_BULLET_RE = re.compile(r"^(?P<indent>\s*)[-*+] ")


@dataclass
class DayRotation:
    """What one rotation pass did (for the scheduler's announcement)."""

    # Path of the JOURNAL entry written (yesterday's YESTERDAY.md), if any.
    journaled: str | None = None
    # True when DAY.md content was rolled into YESTERDAY.md.
    rolled: bool = False
    # True when DAY.md was created/written fresh for the new day.
    day_reset: bool = False
    # True when the state file was seeded without rotating (first sighting
    # on a seat whose DAY.md is already today's).
    seeded: bool = False
    # True when the state file already recorded this day — nothing to do.
    already_current: bool = False
    # Smart roll tallies: open task rows carried into the
    # fresh DAY.md, NOTES/ files mapped into YESTERDAY.md, reflection
    # links seeded into the fresh DAY.md.
    carried_tasks: int = 0
    # Plain bullet rows carried from a Carried-forward region:
    # seats carry their waits as bullets; a bullet under the carry header
    # is an open row by definition.
    carried_bullets: int = 0
    # The filled shape carried forward: yesterday's title
    # shape text and/or ``## The Day`` prose re-seeded into the fresh
    # surface instead of falling back to the placeholder template.
    shape_carried: bool = False
    notes_mapped: int = 0
    reflections_linked: int = 0

    @property
    def did_something(self) -> bool:
        return bool(self.journaled or self.rolled or self.day_reset)


def _read_state(day_dir: Path) -> str | None:
    """The last rotation date from ``.day-state.json`` (\"YYYY-MM-DD\"), or None."""
    state_path = day_dir / STATE_FILENAME
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    value = data.get("last_rotation") if isinstance(data, dict) else None
    return value if isinstance(value, str) else None


def _write_state(day_dir: Path, day: date, receipt: dict | None = None) -> bool:
    try:
        day_dir.mkdir(parents=True, exist_ok=True)
        payload: dict = {"last_rotation": day.isoformat()}
        if receipt:
            payload["last_run"] = receipt
        (day_dir / STATE_FILENAME).write_text(json.dumps(payload) + "\n", encoding="utf-8")
    except OSError:
        return False
    return True


def _sha256_file(path: Path) -> str | None:
    """The hex digest of a file's bytes (None when unstattable/unreadable)."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _nonempty(path: Path) -> bool:
    try:
        return path.is_file() and bool(path.read_text(encoding="utf-8").strip())
    except OSError:
        return False


def _mtime_date(path: Path, fallback: date) -> date:
    """The calendar day a file was last written (fallback when unstattable)."""
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).date()
    except (OSError, ValueError, OverflowError):
        return fallback


def _journal_target(journal_dir: Path, day: date) -> Path:
    """``JOURNAL/<YYYY-MM-DD>.md``, suffixing ``-2``/``-3``... on collisions.

    Never overwrites: a journal entry is a day's only record of itself.
    """
    candidate = journal_dir / f"{day.isoformat()}.md"
    n = 2
    while candidate.exists():
        candidate = journal_dir / f"{day.isoformat()}-{n}.md"
        n += 1
    return candidate


# ---------------------------------------------------------------------------
# The smart roll ()
# ---------------------------------------------------------------------------


def _indented_block(lines: list[str], start: int, indent: int) -> tuple[list[str], int]:
    """The row at ``start`` plus its indented continuation lines.

    Returns ``(block, next_index)``. A blank line or a line indented no
    deeper than ``indent`` ends the block — the shared shape of a task row's
    body and a plain bullet's, so both carry (or stay) as one unit.
    """
    block = [lines[start]]
    j = start + 1
    while j < len(lines):
        nxt = lines[j]
        if not nxt.strip():
            break
        if len(nxt) - len(nxt.lstrip()) <= indent:
            break
        block.append(nxt)
        j += 1
    return block, j


def _task_block(lines: list[str], start: int) -> tuple[list[str], int]:
    """The task row at ``start`` plus its indented continuation lines."""
    match = _TASK_RE.match(lines[start])
    if match is None:  # callers match first; kept total for the type checker
        return [], start + 1
    return _indented_block(lines, start, len(match.group("indent")))


def _tidy(lines: list[str]) -> str:
    """Join lines back to markdown: single blank lines, one trailing newline."""
    out: list[str] = []
    for line in lines:
        if not line.strip() and (not out or not out[-1].strip()):
            continue
        out.append(line)
    while out and not out[-1].strip():
        out.pop()
    return "\n".join(out) + "\n" if out else ""


def _partition_day_surface(content: str) -> tuple[str, list[str]]:
    """Split yesterday's surface into (roll text, carried open rows).

    ``- [ ]`` rows (with their continuation lines) are lifted out and
    returned as ``carried``; everything else — prose, ``- [x]`` rows —
    stays in the roll. A ``## Carried forward`` region (header matched by
    prefix — seats annotate it: ``## Carried forward (open rows, oldest
    first)``) is the carry region: open task rows AND plain bullet rows
    carry from it (a bullet under "Carried forward" is an open row by
    definition — the seats carry their waits as bullets, and a bullet that
    silently sank into the archive is the loss the section exists to
    prevent), done rows and prose stay. A carry region left by the previous
    seed disappears when all of its rows carried (an empty header must not
    haunt the done record); it stays if done rows or prose live under it.
    """
    lines = content.splitlines()
    kept: list[str] = []
    carried: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if line.strip().startswith(CARRIED_HEADER):
            j = i + 1
            region_open: list[str] = []
            region_kept: list[str] = []
            while j < n and not lines[j].strip().startswith("#"):
                match = _TASK_RE.match(lines[j])
                if match:
                    block, j = _task_block(lines, j)
                    if match.group("box") == " ":
                        region_open.extend(block)
                    else:
                        region_kept.extend(block)
                    continue
                bullet = _BULLET_RE.match(lines[j])
                if bullet:
                    block, j = _indented_block(lines, j, len(bullet.group("indent")))
                    region_open.extend(block)
                    continue
                region_kept.append(lines[j])
                j += 1
            if region_open and not any(s.strip() for s in region_kept):
                carried.extend(region_open)
                i = j
                continue
            carried.extend(region_open)  # mixed region: done rows stay under
            # the header, open rows still carry
            kept.append(line)
            kept.extend(region_kept)
            i = j
            continue
        match = _TASK_RE.match(line)
        if match:
            block, j = _task_block(lines, i)
            if match.group("box") == " ":
                carried.extend(block)
            else:
                kept.extend(block)
            i = j
            continue
        kept.append(line)
        i += 1
    return _tidy(kept), carried


def _note_summary(path: Path) -> str:
    """The note's first heading (or first line), flattened and truncated."""
    text = ""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return ""
    for line in text.splitlines():
        candidate = line.strip()
        if not candidate:
            continue
        candidate = candidate.lstrip("#").strip()
        candidate = re.sub(r"\*+", "", candidate).strip()
        if len(candidate) > NOTE_SUMMARY_MAX:
            candidate = candidate[: NOTE_SUMMARY_MAX - 1].rstrip() + "…"
        return candidate
    return ""


def _render_notes_map(day_dir: Path) -> tuple[str, int]:
    """The NOTES/ index for YESTERDAY.md: ``(section, file_count)``.

    Newest-touched first, capped at ``NOTES_MAP_MAX`` entries; the summary
    is the note's first heading. ``(\"\", 0)`` when NOTES/ is absent.
    """
    notes_dir = day_dir / NOTES_DIRNAME
    try:
        files = sorted(p for p in notes_dir.iterdir() if p.is_file() and p.suffix == ".md")
    except OSError:
        return "", 0
    if not files:
        return "", 0
    stamped: list[tuple[str, Path]] = []
    for p in files:
        stamped.append((_mtime_date(p, date.today()).isoformat(), p))
    stamped.sort(key=lambda item: item[0], reverse=True)
    lines = [
        NOTES_MAP_HEADER,
        "",
        "_Time-sensitive rows live in NOTES/ as itemized files — transpose what "
        "is live into DAY.md, tick it done; done rows fall here, the notes stay "
        "linked._",
        "",
    ]
    for stamp, p in stamped[:NOTES_MAP_MAX]:
        summary = _note_summary(p)
        row = f"- [{p.name}]({NOTES_DIRNAME}/{p.name})"
        if summary:
            row += f" — {summary}"
        row += f" (touched {stamp})"
        lines.append(row)
    if len(stamped) > NOTES_MAP_MAX:
        lines.append(f"- …and {len(stamped) - NOTES_MAP_MAX} more under {NOTES_DIRNAME}/")
    return "\n".join(lines) + "\n", len(stamped)


def _replace_or_append(content: str, header: str, section: str) -> str:
    """Append ``section``, replacing any previous render of the same header.

    The rotation owns the sections it renders: an older copy (from a prior
    day's roll, or an empty-DAY stretch that left the last one standing) is
    cut from its header line to the end of the file before the fresh render
    is appended — the map never accumulates.
    """
    lines = content.splitlines()
    for idx, line in enumerate(lines):
        if line.strip() == header:
            lines = lines[:idx]
            break
    base = "\n".join(lines).rstrip("\n")
    if not base.strip():
        return section
    return base + "\n\n" + section


def _render_reflection_links(day_dir: Path) -> tuple[str, int]:
    """The Inner Self section for the fresh DAY.md: ``(section, link_count)``.

    Links the newest dated entries under ``Library/Reflection/`` (the
    Persona Engine Library the night train's stage 1 writes) plus the
    ``LATEST.md`` symlink when it resolves. ``(\"\", 0)`` without a Library.
    """
    library = day_dir / REFLECTION_LIBRARY
    if not library.is_dir():
        return "", 0
    try:
        dated = [p for p in library.rglob("*.md") if p.is_file() and p.name != "LATEST.md"]
    except OSError:
        return "", 0
    lines = [REFLECTIONS_HEADER, ""]
    latest = library / "LATEST.md"
    try:
        has_latest = latest.exists()
    except OSError:
        has_latest = False
    if has_latest:
        lines.append(
            f"- [LATEST.md]({REFLECTION_LIBRARY.as_posix()}/LATEST.md) — the symlink: "
            "your Inner Self's latest reflection"
        )
    dated.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)
    count = 1 if has_latest else 0
    for p in dated[:REFLECTION_LINKS_MAX]:
        try:
            stamp = _mtime_date(p, date.today()).isoformat()
            rel = p.relative_to(day_dir).as_posix()
        except ValueError:
            continue
        lines.append(f"- [{p.name}]({rel}) — {stamp}")
        count += 1
    if count == 0:
        return "", 0
    return "\n".join(lines) + "\n", count


def _day_title(today: date, shape: str = DAY_SHAPE_PLACEHOLDER) -> str:
    """``# DAY.md — Wed Nov-25 · (the day's shape — fill in)``.

    The date is the rotation day — today's title, not yesterday's. The
    ``shape`` is the fill-in after the ``·``: yesterday's carried shape
    text when one was written (), the placeholder otherwise —
    the seat completes it during the day's first edit either way.
    """
    return (
        f"# {DAY_FILENAME} — {_WEEKDAYS[today.weekday()]} "
        f"{_MONTHS[today.month - 1]}-{today.day:02d} · {shape}"
    )


def _extract_shape(content: str) -> tuple[str, str]:
    """The seat's filled shape: ``(title shape text, The-Day prose)``.

    Lifted from yesterday's surface during the roll () so the
    fresh seed can re-emit it — the shape words are the only seat writing
    the old rotation consumed silently. The title shape is the text after
    the ``·`` (never the placeholder); the prose is everything under the
    ``## The Day`` header except the seed's own italic prompt and blank
    lines, stopping at the first task/bullet row (rows under the shape are
    the fold's rows — the checkbox logic carries them; the shape is prose).
    Either half may be empty — an unfilled stub carries nothing.
    """
    title_shape = ""
    prose_lines: list[str] = []
    in_shape = False
    for line in content.splitlines():
        stripped = line.strip()
        if not title_shape and stripped.startswith("#"):
            match = _TITLE_SHAPE_RE.match(stripped)
            if match:
                candidate = match.group(1).strip()
                if candidate and candidate != DAY_SHAPE_PLACEHOLDER:
                    title_shape = candidate
                continue
        if stripped.startswith("## The Day"):
            in_shape = True
            continue
        if in_shape:
            if stripped.startswith("#"):
                break  # the next section begins; the shape section ended
            if _TASK_RE.match(stripped) or _BULLET_RE.match(stripped):
                break  # rows under the shape are rows (the fold) — the
                # checkbox logic carries them; never duplicate them here
            if stripped and stripped != DAY_SHAPE_PROMPT.strip():
                prose_lines.append(stripped)
    prose = "\n".join(prose_lines).strip()
    return title_shape, prose


def _seed_fresh_day(
    carried: list[str],
    reflections: str,
    provenance: str = "",
    *,
    today: date,
    shape_title: str = "",
    shape_prose: str = "",
) -> str:
    """The fresh working surface, shaped.

    The title + ``## The Day`` skeleton always lead — the seed contract is
    "the day's shape at the top", and a seed that opens directly at
    ``## Carried forward`` leaves a shapeless file for any heartbeat that
    wakes before the seat's first edit. When yesterday's shape was filled,
    its words re-lead: the title carries the shape text after the ``·``
    and the section carries the prose above a re-aim note — the seat's
    meaning survives the midnight boundary instead of falling back to the
    fill-in placeholder. Carried rows come next, then the reflection
    links. ``provenance`` (the rotation note) renders when a roll moved
    yesterday's surface but left nothing to carry and no shape — the
    bare-seed-reads-as-loss case.
    """
    parts: list[str] = [
        _day_title(today, shape_title or DAY_SHAPE_PLACEHOLDER) + "\n",
        DAY_SHAPE_HEADER + "\n",
    ]
    if shape_prose:
        parts.append(shape_prose + "\n")
        parts.append(DAY_SHAPE_CARRY_NOTE + "\n")
    else:
        parts.append(DAY_SHAPE_PROMPT + "\n")
    if carried:
        parts.append(CARRIED_HEADER + "\n")
        parts.append("\n".join(carried) + "\n")
    elif provenance and not (shape_title or shape_prose):
        parts.append(provenance + "\n")
    if reflections:
        parts.append(reflections)
    return "\n".join(parts)


def rotate_day_files(
    day_dir: Path,
    today: date,
    *,
    carry_open_tasks: bool = True,
    notes_map: bool = True,
    reflection_links: bool = True,
) -> DayRotation:
    """Rotate the day trio in ``day_dir`` for ``today`` (idempotent per day).

    See the module docstring for the mechanics and the crash window: the
    state file is written AFTER the moves (a rotation that dies mid-flight
    re-runs cleanly on the next poll — the moves are read-modify-write on
    small text files, and the journal target never overwrites). The three
    keyword flags are the ``[day]`` config toggles; all-on is the product
    default.
    """
    result = DayRotation()
    day_path = day_dir / DAY_FILENAME
    yesterday_path = day_dir / YESTERDAY_FILENAME

    state = _read_state(day_dir)
    today_iso = today.isoformat()
    if state is not None:
        if state >= today_iso:
            result.already_current = True
            return result
    elif day_path.is_file() and _mtime_date(day_path, today) >= today:
        # No state, but DAY.md was written today: today's seat already has
        # a working surface — seed the clock, rotate nothing. The receipt
        # records the surface's hash at seeding time, so a later "was my
        # file rewritten?" question is one sha compare, not a forensics
        # dig.
        result.seeded = _write_state(
            day_dir,
            today,
            {
                "kind": "seeded",
                "at": datetime.now().isoformat(timespec="seconds"),
                "day_md_sha256": _sha256_file(day_path),
            },
        )
        return result

    # 1. Archive yesterday's YESTERDAY.md into JOURNAL/.
    if _nonempty(yesterday_path):
        # The date the file represents: its own last write. If that is
        # unreadable, fall back to "two days before the rotation" (the
        # exact-midnight arithmetic: rotated at the start of D+1, the file
        # held D-1's surface).
        archive_date = _mtime_date(yesterday_path, today - timedelta(days=2))
        journal_dir = day_dir / JOURNAL_DIRNAME
        target = _journal_target(journal_dir, archive_date)
        try:
            journal_dir.mkdir(parents=True, exist_ok=True)
            target.write_text(yesterday_path.read_text(encoding="utf-8"), encoding="utf-8")
            result.journaled = str(target)
        except OSError:
            # Journal write failed: keep YESTERDAY.md intact and stop here —
            # rolling DAY.md over it would lose the archive copy. The
            # receipt records the bail-out and the untouched surface's
            # hash.
            _write_state(
                day_dir,
                today,
                {
                    "kind": "journal_failed",
                    "at": datetime.now().isoformat(timespec="seconds"),
                    "day_md_sha256": _sha256_file(day_path),
                },
            )
            return result

    # 2. The smart roll: DAY.md -> YESTERDAY.md. Done rows fall to the
    # done record; open rows are lifted out (they carry forward); the
    # NOTES/ map renders in. On write failure DAY.md is left untouched —
    # the next poll re-runs the roll cleanly.
    carried: list[str] = []
    shape_title, shape_prose = "", ""
    roll_failed = False
    if _nonempty(day_path):
        try:
            content = day_path.read_text(encoding="utf-8")
            if carry_open_tasks:
                roll_text, carried = _partition_day_surface(content)
            else:
                roll_text = content  # toggles off: the roll stays byte-exact
            # The filled shape carries regardless of the toggles — the seed
            # contract is not a toggle, and its fill is the seat's
            # only prose the rotation would otherwise drop to a placeholder
            # the carry contract.
            shape_title, shape_prose = _extract_shape(content)
            if notes_map:
                section, mapped = _render_notes_map(day_dir)
                if section:
                    roll_text = _replace_or_append(roll_text, NOTES_MAP_HEADER, section)
                    result.notes_mapped = mapped
            yesterday_path.write_text(roll_text, encoding="utf-8")
            # Carry the surface's true last-write day across the roll: the
            # mtime is the journal date's source, and a 20:00 roll must not
            # re-date yesterday's notes to the rotation day.
            os.utime(yesterday_path, (day_path.stat().st_atime, day_path.stat().st_mtime))
            result.rolled = True
            result.carried_tasks = sum(1 for line in carried if _TASK_RE.match(line))
            # bullets only: a task row also matches the bullet shape, so the
            # bullet tally excludes task rows
            result.carried_bullets = sum(
                1 for line in carried if _BULLET_RE.match(line) and not _TASK_RE.match(line)
            )
        except OSError:
            # The roll did not land: leave DAY.md exactly as it was (the
            # fresh-seed write below must not clobber unarchived content)
            # and let the next poll re-run the roll cleanly.
            carried = []
            roll_failed = True

    # 3. Seed the fresh working surface: the day's title + shape skeleton
    # at the top (the seed contract), carried rows under it, the
    # Inner Self's latest posts linked. A roll that moved a full surface
    # and carried nothing seeds the provenance line instead (the "my day
    # was eaten" read).
    if not roll_failed:
        reflections = ""
        if reflection_links:
            try:
                reflections, result.reflections_linked = _render_reflection_links(day_dir)
            except OSError:
                reflections = ""
        result.shape_carried = bool(shape_title or shape_prose)
        provenance = ROTATED_PROVENANCE if result.rolled and not carried else ""
        try:
            day_path.write_text(
                _seed_fresh_day(
                    carried,
                    reflections,
                    provenance,
                    today=today,
                    shape_title=shape_title,
                    shape_prose=shape_prose,
                ),
                encoding="utf-8",
            )
            result.day_reset = True
        except OSError:
            pass

    # 4. Stamp the state last: a crash above re-runs cleanly. The receipt
    # is the custody record of the run: what the run did and
    # the exact hash of the DAY.md it left on disk. A seat (or human) that
    # later doubts the file — repro #2 read a designed mtime
    # carry and a sleep-cycle curate as "a second rotation pass eating a
    # heal" — compares sha256sum(DAY.md) against last_run.day_md_sha256:
    # match means the file is byte-for-byte the seed the rotation wrote;
    # a difference means the seat's own writes landed after it. The pass
    # itself never re-runs: this state file is the only clock, and a
    # receipt is written only when a run did something (an already-current
    # poll rewrites nothing).
    _write_state(
        day_dir,
        today,
        {
            "kind": "rotation",
            "at": datetime.now().isoformat(timespec="seconds"),
            "rolled": result.rolled,
            "day_reset": result.day_reset,
            "journaled": result.journaled,
            "carried_tasks": result.carried_tasks,
            "carried_bullets": result.carried_bullets,
            "shape_carried": result.shape_carried,
            "notes_mapped": result.notes_mapped,
            "reflections_linked": result.reflections_linked,
            "day_md_sha256": _sha256_file(day_path),
        },
    )
    return result
