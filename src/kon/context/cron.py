"""CRON.md discovery and parsing.

Walks cwd up to git root (or home) looking for the configured cron filename.
Each non-comment, non-blank line is parsed as one of two formats:

Recurring cron jobs::

    <cron-expr> <prompt> [REQ] [SYS]

The cron expression is standard 5-field syntax (minute hour day-of-month
month day-of-week) understood by ``croniter``. The prompt is the rest of the
line after the cron expression. A trailing ``REQ`` token (case-sensitive,
matching the user's spec) marks the job as required: if the agent is busy
when the job is due, it will be retried before falling back to force-enqueue.

A trailing ``SYS`` token marks the job as a SYSTEM event: seat machinery
(memory curation, the nightly train) that must never be silently dropped —
``SYS`` implies ``REQ`` delivery (defer, retry, force-enqueue) and is
surfaced as ``sys="true"`` in the dispatched ``<cron>`` block. The
designation goes on the scheduler super-object lines too (``SLEEP SYS``,
``DAY 4 SYS``) where it is readable documentation of the night train — the
super-objects already defer, never drop.

One-shot jobs (run once at a fixed time, then self-archive)::

    YYYY-MM-DD[-HH[-MM[-SS]]] <prompt> [REQ]

Time components default to midnight when omitted. When a one-shot job is
resolved (delivered, queued, or skipped) its line is commented out in the
source file together with an execution note, so it never runs again but the
audit trail stays readable.

Later jobs (driven by the LATER pulse, not the cron poll — see
:mod:`kon.ui.later`)::

    LATER <prompt> [ONE] [REQ] [SYS] [Agent:<path>] [Persona:<name>]

Fire on the later cadence (once agent and user have been idle for
``later.idle_timeout_minutes``). ``ONE`` runs once and self-archives like a
timestamp one-shot; without it the job recurs on every later pulse. ``REQ``
forces delivery regardless of ``later.max_later_crons`` and
``later.skip_later_crons`` (``SYS`` implies it).

Comment lines (starting with ``#`` after optional whitespace) and blank
lines are ignored.

Scheduler super-objects — a recurring line whose prompt is exactly one of
the super-object keywords fires a built-in scheduler pass instead of
injecting a prompt (the timer promotion: timers live in CRON.md, mechanics
stay in config.toml)::

    <cron-expr> HEARTBEAT
    <cron-expr> COMPACTION
    <cron-expr> SLEEP
    <cron-expr> DAY [N]

- ``HEARTBEAT`` — fires the HEARTBEAT.md wake contract at the scheduled
  times (the CRON.md owner of what ``[heartbeat].cron`` used to be;
  ``[heartbeat]`` mechanics still apply).
- ``COMPACTION`` — fires a scheduled compaction (the CRON.md owner of
  ``[compaction].cron``; ``[compaction]`` mechanics — delegate route,
  ``cron_fill_skip`` — still apply).
- ``SLEEP`` — the sleep cycle: persona night-watch write (wake-gated),
  main-lane wake-read + MEMORY.md curate, compaction, heartbeat wake
  (see ``[sleep]`` in config.toml). Requires ``[sleep] enabled = true``.
- ``DAY [N]`` — the day-start: fires the DAY.md wake ("Time to start your
  Day") and opens the day-file rotation (DAY.md -> YESTERDAY.md ->
  ``JOURNAL/YYYY-MM-DD.md``, done on the first poll of each new calendar
  day while a DAY line exists). The optional integer ``N`` is the DAY
  PULSE budget — N uniquely-tracked idle pulses for the rest of the day
  that re-wake the seat to continue its day; LATER pulses never decrement
  them and vice versa (mechanics: ``[day]`` in config.toml).

All four defer, never drop: a slot that lands while the agent is busy (or
while the wake-gate holds for a pending persona dispatch) stays due and
fires at the first idle poll after its time. Never combine a super-object
line with the matching config.toml timer — that would run the wake family
twice (wake-family uniqueness).

Directives — non-job lines that tune scheduler behavior::

    QUIET-HOURS HH:MM-HH:MM

During a quiet window the LATER pulse is suppressed (its idle clock
freezes; the pulse fires after the window ends if tasks are waiting).
Windows may wrap midnight (``23:00-06:30``). Several lines are allowed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, time
from pathlib import Path
from typing import Literal, NamedTuple

from croniter import croniter

from ..config import get_config

LATER_CRON_EXPR = "LATER"

# Scheduler super-objects: a recurring CRON.md line whose prompt (after tag
# stripping) is exactly one of these keywords fires a built-in scheduler pass
# instead of injecting a prompt. Case-sensitive, like LATER/ONE/REQ. The
# timer promotion: the heartbeat and compaction TIMERS live in
# CRON.md as first-class lines the seat can edit without a restart; the
# contract MECHANICS stay in config.toml ([heartbeat] behavior, [compaction]
# thresholds/delegate, [sleep] stage prompts).
SUPER_OBJECT_HEARTBEAT = "HEARTBEAT"
SUPER_OBJECT_COMPACTION = "COMPACTION"
SUPER_OBJECT_SLEEP = "SLEEP"
SUPER_OBJECT_DAY = "DAY"
SUPER_OBJECTS = frozenset(
    {SUPER_OBJECT_HEARTBEAT, SUPER_OBJECT_COMPACTION, SUPER_OBJECT_SLEEP, SUPER_OBJECT_DAY}
)

# A DAY super-object prompt: the bare keyword or the keyword plus an
# optional integer day-pulse budget (``DAY`` / ``DAY 4``). Case-sensitive,
# like the other super-objects; a prompt that merely STARTS with "DAY"
# (the seats' ``DAY.md hour: ...`` pilot lines) is a normal job.
_DAY_PROMPT_RE = re.compile(r"^" + SUPER_OBJECT_DAY + r"(?:\s+(\d+))?$")


def parse_day_prompt(prompt: str) -> tuple[str, int | None] | None:
    """Parse a DAY super-object prompt ("DAY" or "DAY <pulses>").

    Returns ``("DAY", pulses)`` where ``pulses`` is the parsed integer or
    ``None`` for the bare keyword (the ``[day].pulses`` config default
    applies), or ``None`` when the prompt is not a DAY super-object.
    """
    match = _DAY_PROMPT_RE.match(prompt.strip())
    if match is None:
        return None
    pulses = int(match.group(1)) if match.group(1) is not None else None
    return SUPER_OBJECT_DAY, pulses


# Quiet-hours directive: ``QUIET-HOURS HH:MM-HH:MM`` — during the window the
# LATER pulse is suppressed (frozen, not dropped). Case-sensitive prefix.
# A trailing ``# comment`` is tolerated (seat annotation) — a seat's adopt
# line carried one for weeks while the strict regex silently ignored the
# whole directive.
QUIET_HOURS_PREFIX = "QUIET-HOURS"
_QUIET_HOURS_RE = re.compile(
    r"^" + QUIET_HOURS_PREFIX + r"\s+(\d{1,2}):(\d{2})-(\d{1,2}):(\d{2})(?:\s+#.*)?\s*$"
)


class QuietWindow(NamedTuple):
    """A LATER-pulse quiet window from a QUIET-HOURS directive line.

    ``end <= start`` means the window wraps midnight (23:00-06:30).
    """

    start: time
    end: time


def parse_quiet_hours_line(line: str) -> QuietWindow | None:
    """Parse a ``QUIET-HOURS HH:MM-HH:MM`` directive line, or return None."""
    match = _QUIET_HOURS_RE.match(line.strip())
    if match is None:
        return None
    start_h, start_m, end_h, end_m = (int(g) for g in match.groups())
    try:
        return QuietWindow(start=time(start_h, start_m), end=time(end_h, end_m))
    except ValueError:
        return None


def quiet_window_active(window: QuietWindow, now: datetime) -> bool:
    """Whether ``now`` falls inside a quiet window (wrap-midnight aware)."""
    current = now.time()
    if window.start <= window.end:
        return window.start <= current <= window.end
    return current >= window.start or current <= window.end


# Sub-agent routing tag: ``Agent:/path/to/workspace``. Case-sensitive prefix,
# matching the user's spec; the value is any non-empty path (absolute, or
# relative to the CRON.md file's directory).
AGENT_TAG_PREFIX = "Agent:"

# Persona routing tag: ``Persona:<name>`` — dispatch to a named
# ``[personas.<name>]`` delegate instead of this agent. Same trailing-tag
# rules as ``Agent:``; the two are mutually exclusive on one entry (last tag
# wins — writing both on a line is a config mistake).
PERSONA_TAG_PREFIX = "Persona:"


def _looks_like_agent_tag(token: str) -> bool:
    return token.startswith(AGENT_TAG_PREFIX) and len(token) > len(AGENT_TAG_PREFIX)


def _looks_like_persona_tag(token: str) -> bool:
    return token.startswith(PERSONA_TAG_PREFIX) and len(token) > len(PERSONA_TAG_PREFIX)


def _parse_trailing_tags(text: str) -> tuple[str, bool, str, str, bool]:
    """Strip trailing ``REQ`` / ``SYS`` / ``Agent:<path>`` / ``Persona:<name>`` tags.

    Tags may appear in any order and are all optional. Returns
    ``(prompt, required, agent_path, persona_name, system)``; ``SYS`` implies
    ``required`` (system events are deferred-never-dropped). An ``Agent:`` or
    ``Persona:`` token with an empty value is NOT a tag (it stays part of
    the prompt).
    """
    required = False
    system = False
    agent = ""
    persona = ""
    rest = text.rstrip()
    while rest:
        if rest.endswith(" REQ"):
            rest = rest[: -len(" REQ")]
            required = True
            continue
        if rest.endswith(" SYS"):
            rest = rest[: -len(" SYS")]
            system = True
            required = True
            continue
        token = rest.rsplit(" ", 1)[-1] if " " in rest else rest
        if _looks_like_agent_tag(token):
            agent = token[len(AGENT_TAG_PREFIX) :]
            rest = rest[: len(rest) - len(token)].rstrip()
            continue
        if _looks_like_persona_tag(token):
            persona = token[len(PERSONA_TAG_PREFIX) :]
            rest = rest[: len(rest) - len(token)].rstrip()
            continue
        break
    return rest.strip(), required, agent, persona, system


@dataclass(frozen=True)
class CronJob:
    """A parsed CRON.md entry.

    ``key`` is a stable identity (schedule + prompt text) used for
    deduplication and last-fired tracking. ``line_no`` is 1-based for
    diagnostics. ``kind`` distinguishes recurring cron jobs, one-shot
    timestamp jobs and LATER jobs; for one-shots, ``cron_expr`` holds the
    raw timestamp token (e.g. ``2026-08-25-18-00-00``), ``run_at`` the
    parsed fire time, and ``raw_line`` the original (stripped) line used
    for archiving. For LATER jobs ``cron_expr`` is the literal ``LATER``
    and ``one_shot`` carries the ``ONE`` flag (runs once, then comments
    out — same archive trail as timestamp one-shots). ``agent`` carries
    the ``Agent:<path>`` sub-agent routing tag when present (empty string
    otherwise).
    """

    cron_expr: str
    prompt: str
    required: bool
    line_no: int
    source_path: str
    key: str
    kind: Literal["cron", "oneshot", "later"] = "cron"
    run_at: datetime | None = None
    raw_line: str = ""
    one_shot: bool = False
    agent: str = ""
    persona: str = ""
    # ``SYS`` trailing tag: a designated SYSTEM event. Implies ``required``
    # (deferred-never-dropped delivery); documentation-grade on the
    # super-object lines, load-bearing on plain jobs.
    system: bool = False
    # Scheduler super-object keyword ("HEARTBEAT" / "COMPACTION" / "SLEEP" /
    # "DAY") when the prompt is exactly that keyword (DAY optionally plus an
    # integer pulse budget): the line fires a built-in scheduler pass instead
    # of injecting a prompt. Empty = a normal job.
    super_object: str = ""
    # DAY super-object only: the day-pulse budget parsed from ``DAY N``.
    # ``None`` = the bare ``DAY`` keyword — the ``[day].pulses`` config
    # default applies. The budget is live-read every poll, so a seat editing
    # the N during its HEARTBEAT raises the remaining budget without a
    # restart (uniquely tracked: LATER pulses never decrement it).
    day_pulses: int | None = None


@dataclass
class ParsedCronFile:
    path: str
    jobs: list[CronJob]
    # QUIET-HOURS directive windows (LATER-pulse suppression).
    quiet_windows: list[QuietWindow] = field(default_factory=list)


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


def parse_cron_line(line: str) -> tuple[str, str, bool, str, str, bool] | None:
    """Parse a recurring-cron CRON.md line.

    Returns ``(cron_expr, prompt, required, agent, persona)`` or ``None`` if
    the line is blank, a comment, or malformed (fewer than 6
    whitespace-separated tokens after stripping the trailing tags).
    """
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None

    tokens = stripped.split(None, 5)
    if len(tokens) < 6:
        return None

    cron_expr = " ".join(tokens[:5])
    remainder = tokens[5]

    prompt, required, agent, persona, system = _parse_trailing_tags(remainder)

    return cron_expr, prompt, required, agent, persona, system


# Leading ``YYYY-MM-`` is impossible for a cron expression (the first field
# is a minute value 0-59 or ``*``), so 4 digits followed by a dash is the
# unambiguous signature of a one-shot timestamp entry.
_ONE_SHOT_PREFIX_RE = re.compile(r"^\d{4}-\d{2}-\d{2}\b")


def looks_like_one_shot(line: str) -> bool:
    """Return True if the line starts with a ``YYYY-MM-DD`` timestamp."""
    stripped = line.strip()
    return (
        bool(stripped)
        and not stripped.startswith("#")
        and bool(_ONE_SHOT_PREFIX_RE.match(stripped))
    )


# A literal ``LATER`` token (case-sensitive, matching the user's spec) can
# never be a cron expression field, so the prefix is unambiguous.
def looks_like_later(line: str) -> bool:
    """Return True if the line is a LATER entry (``LATER <prompt> [ONE] [REQ]``)."""
    stripped = line.strip()
    return (
        bool(stripped)
        and not stripped.startswith("#")
        and stripped.split(None, 1)[0] == LATER_CRON_EXPR
    )


def parse_later_line(line: str) -> tuple[str, bool, bool, str, str, bool] | None:
    """Parse a LATER CRON.md line.

    The format is ``LATER <prompt> [ONE] [REQ] [Agent:<path>] [Persona:<name>]``
    where:

    - ``ONE`` — run once; the entry comments itself out after execution.
    - no ``ONE`` — loops, runs on every later pulse after idle.
    - ``REQ`` — force delivery regardless of ``max_later_crons`` and
      ``skip_later_crons``.
    - ``Agent:<path>`` — dispatch to the sub-agent workspace at ``<path>``
      instead of joining this agent's later pulse.
    - ``Persona:<name>`` — dispatch to the named persona delegate instead.
    - ``SYS`` — a designated SYSTEM event: implies ``REQ`` delivery.

    The tags may appear in any order. Returns
    ``(prompt, one_shot, required, agent, persona, system)`` or ``None`` if
    the line is not a LATER entry or has no prompt after stripping the tags.
    """
    stripped = line.strip()
    if not looks_like_later(stripped):
        return None

    tokens = stripped.split(None, 1)
    if len(tokens) < 2:
        return None

    # Trailing ONE / REQ / Agent:<path> / Persona:<name> tokens are tags in
    # any order; a trailing bare tag with nothing before it means there is
    # no prompt.
    words = tokens[1].split()
    one_shot = False
    required = False
    system = False
    agent = ""
    persona = ""
    while words:
        last = words[-1]
        if _looks_like_agent_tag(last):
            agent = last[len(AGENT_TAG_PREFIX) :]
            words.pop()
            continue
        if _looks_like_persona_tag(last):
            persona = last[len(PERSONA_TAG_PREFIX) :]
            words.pop()
            continue
        if last == "ONE":
            one_shot = True
            words.pop()
            continue
        if last == "REQ":
            required = True
            words.pop()
            continue
        if last == "SYS":
            system = True
            required = True
            words.pop()
            continue
        break
    prompt = " ".join(words).strip()
    if not prompt:
        return None

    return prompt, one_shot, required, agent, persona, system


def parse_one_shot_timestamp(stamp: str) -> datetime | None:
    """Parse ``YYYY-MM-DD[-HH[-MM[-SS]]]`` into a datetime (midnight defaults).

    Returns ``None`` for malformed stamps or invalid calendar values
    (e.g. ``2026-02-30``, hour 25).
    """
    parts = stamp.split("-")
    if len(parts) not in (3, 4, 5, 6):
        return None
    try:
        values = [int(p) for p in parts]
    except ValueError:
        return None
    year, month, day = values[0], values[1], values[2]
    hour = values[3] if len(values) > 3 else 0
    minute = values[4] if len(values) > 4 else 0
    second = values[5] if len(values) > 5 else 0
    try:
        return datetime(year, month, day, hour, minute, second)
    except ValueError:
        return None


def parse_one_shot_line(line: str) -> tuple[str, datetime, str, bool, str, str, bool] | None:
    """Parse a one-shot CRON.md line.

    The format is ``YYYY-MM-DD[-HH[-MM[-SS]]] <prompt> [REQ] [SYS]
    [Agent:<path>] [Persona:<name>]``. Returns ``(stamp, run_at, prompt,
    required, agent, persona, system)`` or ``None`` if the line is not a
    timestamp entry, is blank or a comment, has an invalid timestamp, or has
    no prompt after stripping the tags.
    """
    stripped = line.strip()
    if not looks_like_one_shot(stripped):
        return None

    tokens = stripped.split(None, 1)
    if len(tokens) < 2:
        return None
    stamp, remainder = tokens

    run_at = parse_one_shot_timestamp(stamp)
    if run_at is None:
        return None

    prompt, required, agent, persona, system = _parse_trailing_tags(remainder)
    if not prompt:
        return None

    return stamp, run_at, prompt, required, agent, persona, system


# Archive notes written under a resolved one-shot entry (see
# ``archive_one_shot``).
def _outcome_note(outcome: str, executed_at: datetime) -> str:
    ts = executed_at.strftime("%Y-%m-%d %H:%M:%S")
    if outcome == "delivered":
        return f"executed {ts}, delivered"
    if outcome == "queued":
        return f"executed {ts}, queued"
    if outcome == "skipped-busy":
        return "skipped: agent busy"
    if outcome == "queue-full":
        return "skipped: queue full"
    return outcome


def archive_one_shot(source_path: str, raw_line: str, outcome: str, executed_at: datetime) -> bool:
    """Comment out a resolved one-shot entry in its CRON.md file.

    Replaces the entry's line with::

        # <original line>
        # (<outcome note>)

    e.g. ``# (executed 2026-08-25 18:00:03, delivered)`` or
    ``# (skipped: agent busy)``. The commented form is never re-parsed as a
    job, so the entry cannot re-execute; it stays visible as an audit
    trail. Returns True if the file was rewritten, False if the line could
    not be found or the file could not be read/written.
    """
    target = raw_line.strip()
    if not target:
        return False

    path = Path(source_path)
    try:
        content = path.read_text(encoding="utf-8")
    except OSError:
        return False

    lines = content.splitlines()
    replacement = [f"# {target}", f"# ({_outcome_note(outcome, executed_at)})"]
    for i, line in enumerate(lines):
        if line.strip() == target:
            lines[i : i + 1] = replacement
            break
    else:
        return False

    trailing = "\n" if content.endswith("\n") else ""
    try:
        path.write_text("\n".join(lines) + trailing, encoding="utf-8")
    except OSError:
        return False
    return True


def parse_cron_content(content: str, source_path: str) -> list[CronJob]:
    """Parse CRON.md file contents into CronJob records.

    Lines with invalid cron expressions (or invalid one-shot timestamps)
    are silently skipped: the file is meant to be human-edited and a single
    typo shouldn't take down the scheduler.
    """
    jobs: list[CronJob] = []
    for line_no, raw in enumerate(content.splitlines(), start=1):
        # QUIET-HOURS directive lines are collected by parse_quiet_windows
        # (find_cron); here they are simply not jobs.
        if raw.strip().startswith(QUIET_HOURS_PREFIX):
            continue
        later = parse_later_line(raw)
        if later is not None:
            prompt, one_shot, required, agent, persona, system = later
            flags = ""
            if one_shot:
                flags += " ONE"
            if required:
                flags += " REQ"
            if system:
                flags += " SYS"
            key = f"later{flags}\n{prompt}"
            if agent:
                key += f"\nagent {agent}"
            if persona:
                key += f"\npersona {persona}"
            jobs.append(
                CronJob(
                    cron_expr=LATER_CRON_EXPR,
                    prompt=prompt,
                    required=required,
                    line_no=line_no,
                    source_path=source_path,
                    key=key,
                    kind="later",
                    raw_line=raw.strip(),
                    one_shot=one_shot,
                    agent=agent,
                    persona=persona,
                    system=system,
                )
            )
            continue

        one_shot = parse_one_shot_line(raw)
        if one_shot is not None:
            stamp, run_at, prompt, required, agent, persona, system = one_shot
            key = f"oneshot {stamp}\n{prompt}"
            if agent:
                key += f"\nagent {agent}"
            if persona:
                key += f"\npersona {persona}"
            jobs.append(
                CronJob(
                    cron_expr=stamp,
                    prompt=prompt,
                    required=required,
                    line_no=line_no,
                    source_path=source_path,
                    key=key,
                    kind="oneshot",
                    run_at=run_at,
                    raw_line=raw.strip(),
                    agent=agent,
                    persona=persona,
                    system=system,
                )
            )
            continue

        parsed = parse_cron_line(raw)
        if parsed is None:
            continue
        cron_expr, prompt, required, agent, persona, system = parsed
        if not croniter.is_valid(cron_expr):
            continue
        if not prompt:
            continue
        # A super-object keyword is only a super-object when it stands alone:
        # with an Agent:/Persona: tag the line routes elsewhere and the word
        # stays a (weird) prompt. DAY additionally accepts a trailing integer
        # pulse budget (``DAY 4``).
        day_pulses: int | None = None
        super_object = ""
        if not agent and not persona:
            if prompt in SUPER_OBJECTS:
                super_object = prompt
            else:
                day = parse_day_prompt(prompt)
                if day is not None:
                    super_object, day_pulses = day
            # The DAY identity is the schedule alone (not the pulse budget):
            # a seat editing N mid-day must not reset the DAY fire clock.
            key_prompt = super_object if super_object else prompt
        else:
            key_prompt = prompt
        key = f"{cron_expr}\n{key_prompt}"
        if agent:
            key += f"\nagent {agent}"
        if persona:
            key += f"\npersona {persona}"
        jobs.append(
            CronJob(
                cron_expr=cron_expr,
                prompt=prompt,
                required=required,
                line_no=line_no,
                source_path=source_path,
                key=key,
                agent=agent,
                persona=persona,
                super_object=super_object,
                day_pulses=day_pulses,
                system=system,
            )
        )
    return jobs


def parse_quiet_windows(content: str) -> list[QuietWindow]:
    """Collect the QUIET-HOURS directive windows from CRON.md content.

    Invalid directive lines are silently ignored (human-edited file, parser
    tolerance everywhere). Job lines are never mistaken for directives: the
    prefix check runs on the raw line and ``QUIET-HOURS`` can never start a
    valid cron expression (first field is a minute value 0-59 or ``*``).
    """
    windows: list[QuietWindow] = []
    for raw in content.splitlines():
        stripped = raw.strip()
        if stripped.startswith(QUIET_HOURS_PREFIX):
            window = parse_quiet_hours_line(stripped)
            if window is not None:
                windows.append(window)
    return windows


def build_cron_prompt(job: CronJob) -> str:
    """Wrap a job's prompt in the ``<cron>`` block the agent receives.

    Shared by the TUI scheduler (CronMixin) and the headless tick
    (``kon.cron_tick``) so a dispatched job is byte-identical however it
    was fired. The ``agent=``/``persona=`` attributes and the intro line
    tell a sub-agent or persona that it was dispatched by another
    agent's scheduler, not addressed by its principal.
    """
    from ._xml import escape_xml

    required_attr = ' required="true"' if job.required else ""
    system_attr = ' sys="true"' if job.system else ""
    if job.kind == "oneshot":
        kind_attr = ' kind="oneshot"'
        intro = "This is a scheduled one-shot cron job."
    else:
        kind_attr = ""
        intro = "This is a scheduled cron job."
    agent_attr = f' agent="{escape_xml(job.agent)}"' if job.agent else ""
    persona_attr = f' persona="{escape_xml(job.persona)}"' if job.persona else ""
    if job.agent:
        intro = (
            "This is a scheduled cron job dispatched to you — a sub-agent "
            "workspace agent — by another agent's scheduler."
        )
    elif job.persona:
        intro = (
            "This is a scheduled cron job dispatched to you — a persona "
            "thread of this agent — by its scheduler. Your reply will be "
            "filed into your library."
        )
    template = (
        '<cron path="{path}" line="{line}" schedule="{schedule}"'
        "{required_attr}{system_attr}{kind_attr}{agent_attr}{persona_attr}>\n"
        "{prompt}\n"
        "</cron>\n"
        "\n"
        "{intro} Undertake the task above."
    )
    return template.format(
        path=job.source_path,
        line=job.line_no,
        schedule=job.cron_expr,
        required_attr=required_attr,
        system_attr=system_attr,
        kind_attr=kind_attr,
        agent_attr=agent_attr,
        persona_attr=persona_attr,
        prompt=job.prompt,
        intro=intro,
    )


def find_cron(cwd: str | None = None) -> ParsedCronFile | None:
    """Resolve the CRON.md file for ``cwd`` and return its parsed jobs.

    Returns ``None`` if no file is found. Returns an empty ``ParsedCronFile``
    if the file exists but contains no valid jobs.
    """
    cfg = get_config()
    filename = cfg.cron.filename or "CRON.md"

    resolved_cwd = (Path(cwd) if cwd else Path.cwd()).resolve()
    stop_dir = _get_stop_directory(resolved_cwd)

    current = resolved_cwd
    while True:
        candidate = current / filename
        if candidate.is_file():
            try:
                content = candidate.read_text(encoding="utf-8")
            except OSError:
                return None
            jobs = parse_cron_content(content, str(candidate))
            return ParsedCronFile(
                path=str(candidate), jobs=jobs, quiet_windows=parse_quiet_windows(content)
            )
        if current == stop_dir:
            break
        current = current.parent

    return None
