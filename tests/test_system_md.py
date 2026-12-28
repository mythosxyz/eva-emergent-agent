"""Tests for SYSTEM.md — the system arm (the delegates' prose).

: the prose the scheduler fires with (compaction briefings,
sleep stage prompts, DAY wake prose, LATER pulse header, persona standing
prompts) moves into a workspace file that is read fresh at every fire —
no gateway restart. Layers:

- the parser: ``## <dotted-key>`` sections; anything else (``## Goal``,
  ``## Notes``) is prose INSIDE the section it sits in, because the
  prompts this file carries routinely embed their own summary-structure
  headings;
- the resolver: ``system_prose`` — SYSTEM.md section wins, config fallback,
  fresh read per call (an edit lands on the next fire);
- the fire-time hooks: DAY wake prose, sleep stage prompts, persona
  standing prompts, and the ``<cron>`` dispatch block's ``sys`` attribute;
- the shipped repo-root template parses with every canonical key present.
"""

import textwrap

from kon.context.cron import parse_cron_content
from kon.context.system import (
    KEY_COMPACTION_MANUAL,
    KEY_DAY_START,
    KEY_SLEEP_PERSONA,
    PERSONA_KEY_PREFIX,
    find_system,
    load_system_sections,
    persona_system_prompt,
    system_prose,
)
from kon.persona import PersonaConfig, compose_system_prompt
from kon.ui.cron import CronMixin, _build_cron_prompt

# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def _write(tmp_path, text: str):
    path = tmp_path / "SYSTEM.md"
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


def test_sections_parse_basic(tmp_path):
    sections = load_system_sections(
        _write(tmp_path, "## day.start\n\nStart the day.\n\n## day.pulse\n\nContinue.\n")
    )
    assert sections == {"day.start": "Start the day.", "day.pulse": "Continue."}


def test_non_dotted_headings_are_prose_not_sections(tmp_path):
    # The compaction prompts embed their own summary structure as ## headings.
    sections = load_system_sections(
        _write(
            tmp_path,
            "## compaction.manual\n\nSummarise.\n\n## Goal\n## Instructions\n"
            "## Relevant files / directories\n",
        )
    )
    assert list(sections) == ["compaction.manual"]
    assert "## Goal" in sections["compaction.manual"]
    assert "## Relevant files / directories" in sections["compaction.manual"]


def test_dotted_keys_lowercase(tmp_path):
    sections = load_system_sections(_write(tmp_path, "## Day.Start\n\nA.\n"))
    assert sections == {"day.start": "A."}


def test_unknown_dotted_keys_stored_but_unused_by_resolver(tmp_path):
    sections = load_system_sections(_write(tmp_path, "## future.thing\n\nReserved.\n"))
    assert sections == {"future.thing": "Reserved."}
    # The resolver ignores it: no such canonical key, so fallback wins.
    assert system_prose("day.start", "fallback", str(tmp_path)) == "fallback"


def test_hash_and_h3_lines_are_prose(tmp_path):
    sections = load_system_sections(
        _write(tmp_path, "## sleep.persona\n\n# a comment\n### a sub-head\nBody.\n")
    )
    assert sections["sleep.persona"] == "# a comment\n### a sub-head\nBody."


def test_empty_section_falls_through(tmp_path):
    assert system_prose("day.start", "fallback", str(tmp_path)) == "fallback"


def test_missing_file_returns_fallback(tmp_path):
    empty = tmp_path / "nowhere"
    empty.mkdir()
    assert system_prose("day.start", "fallback", str(empty)) == "fallback"
    assert find_system(str(empty)) is None


def test_find_system_walks_to_git_root_closest_wins(tmp_path):
    root = tmp_path / "a"
    root.mkdir()
    (root / ".git").mkdir()
    sub = root / "b"
    sub.mkdir()
    (root / "SYSTEM.md").write_text("## day.start\n\nRoot.\n")
    assert find_system(str(sub)) == root / "SYSTEM.md"
    # Closest wins: a deeper file shadows the root one.
    (sub / "SYSTEM.md").write_text("## day.start\n\nClose.\n")
    assert find_system(str(sub)) == sub / "SYSTEM.md"


def test_persona_sections_resolve_by_name(tmp_path):
    _write(tmp_path, "## persona.reflection\n\nInner Self prose.\n")
    assert persona_system_prompt("reflection", "config", str(tmp_path)) == "Inner Self prose."
    assert persona_system_prompt("other", "config", str(tmp_path)) == "config"


# ---------------------------------------------------------------------------
# Resolver precedence + freshness
# ---------------------------------------------------------------------------


def test_resolver_reads_fresh_per_call(tmp_path):
    # The fire-time contract: an edit lands on the next resolution.
    path = _write(tmp_path, "## day.start\n\nOld prose.\n")
    cwd = str(tmp_path)
    assert system_prose(KEY_DAY_START, "fallback", cwd) == "Old prose."
    path.write_text("## day.start\n\nNew prose.\n", encoding="utf-8")
    assert system_prose(KEY_DAY_START, "fallback", cwd) == "New prose."


def test_shipped_template_parses_with_canonical_keys():
    # The shipped template lives in the shell's prose directory (beside
    # CRON.md/HEARTBEAT.md there since the docs moved to the manual) and
    # is parsed by tests like the other workspace templates.
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent
    sections = load_system_sections(repo_root / "eva_emergent_agent" / "prose" / "SYSTEM.md")
    for key in (
        "compaction.warning",
        "compaction.manual",
        "compaction.auto",
        "compaction.continue",
        "compaction.recovery",
        "sleep.persona",
        "sleep.main",
        "day.start",
        "day.pulse",
        "later.pulse",
        "persona.example",
    ):
        assert key in sections, f"template missing section {key}"
    # The summary-structure headings survive inside the delegate prompt.
    assert "## Goal" in sections[KEY_COMPACTION_MANUAL]


# ---------------------------------------------------------------------------
# Fire-time hooks
# ---------------------------------------------------------------------------


def test_day_prompt_uses_system_md_prose(tmp_path):
    (tmp_path / "SYSTEM.md").write_text(
        "## day.start\n\nMy own morning words. {pulses}\n", encoding="utf-8"
    )
    job = parse_cron_content("0 9 * * * DAY 3 SYS\n", str(tmp_path / "CRON.md"))[0]
    harness = _MinimalHarness(tmp_path)
    prompt = harness._build_day_prompt(job, "start", 3, 3)
    assert "My own morning words. 3" in prompt


def test_day_prompt_falls_back_to_config_without_system_md(tmp_path):
    from kon import get_config

    job = parse_cron_content("0 9 * * * DAY 2\n", str(tmp_path / "CRON.md"))[0]
    harness = _MinimalHarness(tmp_path)
    prompt = harness._build_day_prompt(job, "pulse", 2, 1)
    assert get_config().day.pulse_prompt.replace("{remaining}", "1") in prompt.replace(
        "{remaining}", "1"
    )


def test_sleep_main_prompt_uses_system_md_prose(tmp_path):
    (tmp_path / "SYSTEM.md").write_text(
        "## sleep.main\n\nWake and curate for {persona} at {library}.{stale_note}\n",
        encoding="utf-8",
    )
    harness = _MinimalHarness(tmp_path)
    harness._sleep_persona = "reflection"
    harness._sleep_persona_failed = False
    prompt = harness._sleep_main_prompt()
    assert "Wake and curate for reflection at" in prompt
    assert prompt.rstrip().endswith(".")


def test_sleep_persona_prompt_uses_system_md_prose(tmp_path):
    (tmp_path / "SYSTEM.md").write_text(
        "## sleep.persona\n\nNight-watch brief from the file.\n", encoding="utf-8"
    )
    prompt = system_prose(KEY_SLEEP_PERSONA, "config default", str(tmp_path))
    assert prompt == "Night-watch brief from the file."


def test_persona_compose_uses_system_md_section(tmp_path):
    (tmp_path / "SYSTEM.md").write_text(
        f"## {PERSONA_KEY_PREFIX}reflection\n\nInner Self standing prose.\n", encoding="utf-8"
    )
    spec = PersonaConfig(prompt="config prompt", soul="main")
    composed = compose_system_prompt(spec, str(tmp_path), "base", name="reflection")
    assert "Inner Self standing prose." in composed
    assert "config prompt" not in composed

    # Without the section, the config prompt wins.
    other = tmp_path / "elsewhere"
    other.mkdir()
    composed = compose_system_prompt(spec, str(other), "base", name="reflection")
    assert "config prompt" in composed


def test_cron_dispatch_block_carries_sys_attr():
    jobs = parse_cron_content("0 2 * * * SLEEP SYS\n", "/tmp/CRON.md")
    prompt = _build_cron_prompt(jobs[0])
    assert 'sys="true"' in prompt
    assert 'required="true"' in prompt

    plain = parse_cron_content("0 2 * * * plain job\n", "/tmp/CRON.md")
    assert "sys=" not in _build_cron_prompt(plain[0])


def test_sys_tag_reaches_cronjob(tmp_path):
    jobs = parse_cron_content("30 2 * * * Curate MEMORY.md SYS\n", "/tmp/CRON.md")
    assert jobs[0].system is True
    assert jobs[0].required is True
    # SYS is not part of the identity key: adding it to an existing line
    # must not reset that line's last-fired clock.
    plain = parse_cron_content("30 2 * * * Curate MEMORY.md\n", "/tmp/CRON.md")[0]
    assert plain.key == jobs[0].key


class _MinimalHarness(CronMixin):
    """Just enough CronMixin surface for the prompt builders."""

    def __init__(self, tmp_path):
        self._cwd = str(tmp_path)
        self._sleep_persona = ""
        self._sleep_persona_failed = False
