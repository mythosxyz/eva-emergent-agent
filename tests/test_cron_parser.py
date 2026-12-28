"""Tests for the CRON.md parser."""

from croniter import croniter  # noqa: F401  # ensure import path works

from kon.context.cron import (
    _find_git_root,  # noqa: F401  # private but tested
    find_cron,
    parse_cron_content,
    parse_cron_line,
)


def _write(path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------
# parse_cron_line
# ---------------------------------------------------------------------


def test_parse_basic_line():
    result = parse_cron_line("*/5 * * * * hello world")
    assert result == ("*/5 * * * *", "hello world", False, "", "", False)


def test_parse_required_tag():
    result = parse_cron_line("0 9 * * 1-5 daily summary REQ")
    assert result == ("0 9 * * 1-5", "daily summary", True, "", "", False)


def test_parse_sys_tag_implies_required():
    result = parse_cron_line("30 2 * * * Curate MEMORY.md SYS")
    assert result == ("30 2 * * *", "Curate MEMORY.md", True, "", "", True)


def test_parse_sys_and_req_tags_any_order():
    assert parse_cron_line("30 2 * * * Curate MEMORY.md SYS REQ") == (
        "30 2 * * *",
        "Curate MEMORY.md",
        True,
        "",
        "",
        True,
    )
    assert parse_cron_line("30 2 * * * Curate MEMORY.md REQ SYS") == (
        "30 2 * * *",
        "Curate MEMORY.md",
        True,
        "",
        "",
        True,
    )


def test_parse_sys_word_inside_prompt_is_not_a_tag():
    result = parse_cron_line("0 9 * * * explain the SYS tag format")
    assert result == ("0 9 * * *", "explain the SYS tag format", False, "", "", False)


def test_parse_required_tag_with_extra_spaces():
    result = parse_cron_line("0 9 * * 1-5 daily summary   REQ")
    assert result is not None
    _cron, prompt, req, _agent, _persona, _system = result
    assert req is True
    assert prompt == "daily summary"


def test_parse_blank_line_returns_none():
    assert parse_cron_line("") is None
    assert parse_cron_line("   \t  ") is None


def test_parse_comment_returns_none():
    assert parse_cron_line("# top comment") is None
    assert parse_cron_line("   # indented comment") is None


def test_parse_too_few_tokens_returns_none():
    assert parse_cron_line("a b c d e") is None  # 5 tokens, no prompt
    assert parse_cron_line("bad") is None


def test_parse_prompt_can_contain_req_word_inside():
    # REQ is only recognised as a trailing tag
    result = parse_cron_line("0 9 * * * tell me about REQ formats")
    assert result is not None
    _, prompt, req, _agent, _persona, _system = result
    assert req is False
    assert prompt == "tell me about REQ formats"


def test_parse_prompt_ending_in_req_word():
    # "REQ" at end of prompt should be treated as the tag
    result = parse_cron_line("0 9 * * * please respond REQ")
    assert result is not None
    _, prompt, req, _agent, _persona, _system = result
    assert req is True
    assert prompt == "please respond"


# ---------------------------------------------------------------------
# parse_cron_content
# ---------------------------------------------------------------------


def test_parse_content_skips_comments_and_blanks():
    content = """# top


*/5 * * * * hello

# mid
0 0 * * 0 weekly REQ
"""
    jobs = parse_cron_content(content, "/tmp/CRON.md")
    assert len(jobs) == 2
    assert jobs[0].cron_expr == "*/5 * * * *"
    assert jobs[0].prompt == "hello"
    assert jobs[0].required is False
    assert jobs[0].line_no == 4
    assert jobs[1].cron_expr == "0 0 * * 0"
    assert jobs[1].required is True
    assert jobs[1].line_no == 7


def test_parse_content_skips_invalid_cron_expr():
    content = """not a real cron expr hello
*/5 * * * * valid job here
xxx yyy zzz qqq www also not real
"""
    jobs = parse_cron_content(content, "/tmp/CRON.md")
    assert len(jobs) == 1
    assert jobs[0].prompt == "valid job here"


def test_parse_content_skips_empty_prompt():
    # A line that has exactly 5 cron tokens and nothing else isn't a job
    content = "*/5 * * * *\n*/5 * * * * actual job\n"
    jobs = parse_cron_content(content, "/tmp/CRON.md")
    assert len(jobs) == 1
    assert jobs[0].prompt == "actual job"


def test_parse_content_key_is_stable():
    content = "*/5 * * * * same prompt\n*/5 * * * * same prompt\n"
    jobs = parse_cron_content(content, "/tmp/CRON.md")
    assert len(jobs) == 2
    # Same cron + prompt = same key, even on different lines
    assert jobs[0].key == jobs[1].key


def test_parse_content_keys_differ_for_different_prompts():
    content = "*/5 * * * * alpha\n*/5 * * * * beta\n"
    jobs = parse_cron_content(content, "/tmp/CRON.md")
    assert jobs[0].key != jobs[1].key


# ---------------------------------------------------------------------
# find_cron
# ---------------------------------------------------------------------


def test_find_cron_walks_to_ancestor(tmp_path, monkeypatch):
    project = tmp_path / "project"
    nested = project / "src" / "module"
    nested.mkdir(parents=True)
    (project / ".git").mkdir()
    _write(project / "CRON.md", "*/5 * * * * tick\n0 0 * * 0 weekly REQ\n")
    monkeypatch.setenv("HOME", str(tmp_path))

    result = find_cron(str(nested))

    assert result is not None
    assert result.path == str(project / "CRON.md")
    assert len(result.jobs) == 2


def test_find_cron_prefers_cwd_over_ancestor(tmp_path, monkeypatch):
    project = tmp_path / "project"
    nested = project / "sub"
    nested.mkdir(parents=True)
    (project / ".git").mkdir()
    _write(project / "CRON.md", "0 * * * * ancestor\n")
    _write(nested / "CRON.md", "0 * * * * nearest\n")
    monkeypatch.setenv("HOME", str(tmp_path))

    result = find_cron(str(nested))

    assert result is not None
    assert len(result.jobs) == 1
    assert result.jobs[0].prompt == "nearest"


def test_find_cron_returns_none_when_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert find_cron(str(tmp_path)) is None


def test_find_cron_returns_empty_when_file_blank(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    _write(tmp_path / "CRON.md", "# only comments\n\n")
    result = find_cron(str(tmp_path))
    assert result is not None
    assert result.jobs == []
