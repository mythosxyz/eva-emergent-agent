"""SYSTEM.md discovery and parsing — the system arm (the delegates' prose).

The workspace arms:

- **CRON.md** — the clock arm: schedules and tags, annotations in ``#``
  comments only.
- **DAY.md** — the day's working surface (rotated nightly by the DAY
  system).
- **SYSTEM.md** — the system arm: the STANDING PROSE the scheduler and its
  delegates fire with. The compaction briefing prose (warning / manual /
  auto / continue / recovery), the sleep-cycle stage prompts (the persona's
  night-watch brief, the main lane's wake-read), the DAY wake prose (start
  and pulse), the LATER pulse header, and every persona's standing prompt.

Machinery stays in config.toml (routes, thresholds, retries, timeouts);
prose lives here — in the workspace, beside CRON.md, where the agent can
edit it with its normal tools. The file is re-read fresh at every fire, so
an edit lands on the next COMPACTION / SLEEP / DAY / LATER fire without a
restart — the same live-read semantics CRON.md already has. This is the
answer to the config.toml friction: the agents never bothered editing their
prompt prose because config.toml needs a gateway restart; SYSTEM.md does
not.

Format: ``## <key>`` section headers — the rest of the header line is the
key (matched case-insensitively; it MUST be a dotted key like
``day.start`` or ``persona.reflection``). A section's content is
everything up to the next ``##`` header or EOF, stripped. Any other
``## Something`` heading (``## Goal``, ``## Notes`` — no dot, or spaces in
the key) is NOT a section header: it stays prose, because the prompts
this file carries routinely embed their own ``##`` summary-structure
headings. ``#`` and ``### `` lines inside a section are prose too. Only
``## `` opens a new section. Unknown (but dotted) keys are stored and
ignored (forward compatible).

Canonical keys::

    compaction.warning    pre-boundary flush prompt (auto path)
    compaction.manual     delegate prompt for /compact
    compaction.auto       delegate prompt for overflow compaction
    compaction.continue   synthetic message injected after auto compaction
    compaction.recovery   Continuation Recovery message ({recovery_file},
                          {prose} placeholders)
    sleep.persona         stage-1 night-watch brief for the sleep cycle
    sleep.main            stage-2 wake-read + MEMORY curate ({persona},
                          {library}, {stale_note} placeholders)
    day.start             the DAY fire prose ({pulses} placeholder)
    day.pulse             the day-pulse prose ({pulses}, {remaining})
    later.pulse           the LATER pulse header ({count}, {time})
    persona.<name>        standing prompt for [personas.<name>] delegates

Empty or missing section = fall through to the config.toml value (which
itself falls through to the built-in default), so SYSTEM.md only owns what
it declares.
"""

from __future__ import annotations

import re
from pathlib import Path

SYSTEM_FILENAME = "SYSTEM.md"

# Canonical section keys (lookup is case-insensitive; these are the
# lowercase canonical forms).
KEY_COMPACTION_WARNING = "compaction.warning"
KEY_COMPACTION_MANUAL = "compaction.manual"
KEY_COMPACTION_AUTO = "compaction.auto"
KEY_COMPACTION_CONTINUE = "compaction.continue"
KEY_COMPACTION_RECOVERY = "compaction.recovery"
KEY_SLEEP_PERSONA = "sleep.persona"
KEY_SLEEP_MAIN = "sleep.main"
KEY_DAY_START = "day.start"
KEY_DAY_PULSE = "day.pulse"
KEY_LATER_PULSE = "later.pulse"
PERSONA_KEY_PREFIX = "persona."

# ``## <key>`` — the rest of the header line is the section key. A real
# header is a DOTTED key token (``day.start``, ``persona.reflection``):
# anything else (``## Goal``, ``## Relevant files / directories``) is
# summary-structure prose that belongs to the section it sits in.
_HEADER_RE = re.compile(r"^##\s+(.+?)\s*$")
_KEY_RE = re.compile(r"^[a-z][a-z0-9_-]*(?:\.[a-z0-9_-]+)+$")


def _find_git_root(start: Path) -> Path | None:
    current = start
    while True:
        if (current / ".git").is_dir():
            return current
        parent = current.parent
        if parent == current:
            return None
        current = current.parent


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


def find_system(cwd: str | None = None) -> Path | None:
    """Resolve the SYSTEM.md file for ``cwd`` (cwd→ancestor walk, closest wins).

    Returns ``None`` when no file is found — SYSTEM.md is optional; every
    consumer falls back to config.toml / built-in defaults without it.
    """
    resolved = (Path(cwd) if cwd else Path.cwd()).resolve()
    stop_dir = _get_stop_directory(resolved)

    current = resolved
    while True:
        candidate = current / SYSTEM_FILENAME
        if candidate.is_file():
            return candidate
        if current == stop_dir:
            return None
        current = current.parent


def load_system_sections(path: Path) -> dict[str, str]:
    """Parse a SYSTEM.md file into ``{key: content}`` (keys lowercased).

    A malformed file (unreadable) yields ``{}`` — prose must never take the
    scheduler down. ``##`` headers open sections; everything up to the next
    ``##`` header (stripped) is the section's content.
    """
    try:
        content = path.read_text(encoding="utf-8")
    except OSError:
        return {}

    sections: dict[str, str] = {}
    key: str | None = None
    lines: list[str] = []
    for raw in content.splitlines():
        key_candidate: str | None = None
        match = _HEADER_RE.match(raw.strip())
        if match is not None:
            candidate = match.group(1).lower()
            if _KEY_RE.match(candidate):
                key_candidate = candidate
        if key_candidate is not None:
            if key is not None:
                sections[key] = "\n".join(lines).strip()
            key = key_candidate
            lines = []
            continue
        if key is not None:
            lines.append(raw)
    if key is not None:
        sections[key] = "\n".join(lines).strip()
    return sections


def find_system_sections(cwd: str | None = None) -> dict[str, str]:
    """Find + parse SYSTEM.md for ``cwd``; ``{}`` when absent or unreadable."""
    path = find_system(cwd)
    if path is None:
        return {}
    return load_system_sections(path)


def system_prose(key: str, fallback: str, cwd: str | None = None) -> str:
    """The prose for ``key``: SYSTEM.md section, else the config fallback.

    Read fresh on every call — the fire-time resolution contract. An empty
    section (or a missing file / key) returns ``fallback`` unchanged.
    """
    sections = find_system_sections(cwd)
    text = sections.get(key.lower(), "")
    return text if text.strip() else fallback


def persona_system_prompt(name: str, fallback: str, cwd: str | None = None) -> str:
    """The standing prompt for persona ``name``: SYSTEM.md ``persona.<name>``
    section, else the ``[personas.<name>].prompt`` config fallback."""
    return system_prose(f"{PERSONA_KEY_PREFIX}{name}", fallback, cwd)
