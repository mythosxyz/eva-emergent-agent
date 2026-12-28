"""The sleep-cycle curate-shape guard.

The stage-2 wake-read curates MEMORY.md; when the file outgrows one
write's worth of output tokens, a whole-file rewrite can never complete —
the response hits the cap mid-write and the curation is lost. The default
brief (and the shipped SYSTEM.md template) now carries the shape guard:
curate in place, split big rewrites across several smaller writes, verify
the file landed.
"""

from pathlib import Path

from kon.config import SLEEP_DEFAULT_MAIN_PROMPT
from kon.context.system import KEY_SLEEP_MAIN, load_system_sections


def _template_sections() -> dict[str, str]:
    repo_root = Path(__file__).resolve().parent.parent
    # The shipped template's home: the shell's prose directory (it moved
    # there from the repo root when the docs went to the manual).
    return load_system_sections(repo_root / "eva_emergent_agent" / "prose" / "SYSTEM.md")


def test_default_main_prompt_carries_the_chunking_guard():
    assert "smaller writes" in SLEEP_DEFAULT_MAIN_PROMPT
    assert "output-token cap" in SLEEP_DEFAULT_MAIN_PROMPT
    # The verify step: a curation that silently did not land must be
    # noticed the same night, not discovered tomorrow.
    assert "Verify the file landed" in SLEEP_DEFAULT_MAIN_PROMPT


def test_template_sleep_main_carries_the_chunking_guard():
    sections = _template_sections()
    assert KEY_SLEEP_MAIN in sections
    prose = sections[KEY_SLEEP_MAIN]
    assert "smaller writes" in prose
    assert "output-token cap" in prose
    assert "Verify the file landed" in prose


def test_template_and_default_tell_the_same_story():
    # The two homes of the stage-2 prose must not drift apart: the guard
    # lives in both or effectively in neither (seats override per-file).
    template = _template_sections()[KEY_SLEEP_MAIN]
    for phrase in ("targeted edits", "several smaller writes", "output-token cap"):
        assert phrase in SLEEP_DEFAULT_MAIN_PROMPT, phrase
        assert phrase in template, phrase
    # The LAM teach: the seat must know its closing prose is
    # banked verbatim into the boundary — the handoff is deliberate now.
    for phrase in ("handoff in your own voice", "Last Assistant Message", "EOD_SUM + LAM"):
        assert phrase in SLEEP_DEFAULT_MAIN_PROMPT, phrase
        assert phrase in template, phrase
