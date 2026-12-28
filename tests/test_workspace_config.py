"""Workspace config.toml overrides — "a workspace is an agent".

A directory with its own config.toml is an agent workspace: the file's
values deep-merge over the user config (~/.config/eva/config.toml) whenever
eva runs with that directory in scope (interactive, --main, or headless).
These tests cover discovery, precedence, inheritance and failure fallback.
"""

from pathlib import Path

import pytest

from kon import config as kon_config
from kon import find_workspace_config, get_config, reset_config


@pytest.fixture
def user_home(tmp_path, monkeypatch):
    """An isolated home with a user config carrying marker values."""
    home = tmp_path / "home"
    config_dir = home / ".config" / "eva"
    config_dir.mkdir(parents=True)
    (config_dir / "config.toml").write_text(
        """
[meta]
config_version = 6

[llm]
default_provider = "openai-codex"
default_model = "user-default-model"
default_thinking_level = "low"

[llm.system_prompt]
content = "user system prompt"
git_context = false
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.delenv("EVA_NO_WORKSPACE_CONFIG", raising=False)
    reset_config()
    return home


def _workspace(tmp_path, name: str, body: str) -> Path:
    ws = tmp_path / name
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "config.toml").write_text(body, encoding="utf-8")
    return ws


# ---------------------------------------------------------------------
# find_workspace_config: discovery
# ---------------------------------------------------------------------


def test_find_workspace_config_in_cwd(tmp_path):
    ws = _workspace(tmp_path, "agent-a", "[agent]\nmax_turns = 7\n")
    assert find_workspace_config(ws) == ws / "config.toml"


def test_find_workspace_config_walks_to_ancestor(tmp_path):
    """Inside a git repo, a config.toml at the repo root covers subdirs."""
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "config.toml").write_text("[agent]\n", encoding="utf-8")
    nested = repo / "notes" / "deep"
    nested.mkdir(parents=True)
    assert find_workspace_config(nested) == repo / "config.toml"


def test_find_workspace_config_stops_at_cwd_outside_home_and_git(tmp_path):
    """Outside home/git there is no trustworthy ancestor: discovery stops at
    cwd (same stop logic as AGENTS.md discovery)."""
    ws = tmp_path / "tree"
    ws.mkdir()
    (ws / "config.toml").write_text("[agent]\n", encoding="utf-8")
    nested = ws / "inner"
    nested.mkdir()
    assert find_workspace_config(nested) is None


def test_find_workspace_config_prefers_closest(tmp_path):
    root = _workspace(tmp_path, "agent-c", "")
    nested = root / "inner"
    nested.mkdir()
    (nested / "config.toml").write_text("[agent]\n", encoding="utf-8")
    assert find_workspace_config(nested) == nested / "config.toml"


def test_find_workspace_config_stops_at_git_root(tmp_path):
    """A config.toml above the git root must not leak into the repo."""
    (tmp_path / "config.toml").write_text("[agent]\n", encoding="utf-8")
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    nested = repo / "src"
    nested.mkdir(parents=True)
    assert find_workspace_config(nested) is None


def test_find_workspace_config_env_kill_switch(tmp_path, monkeypatch):
    ws = _workspace(tmp_path, "agent-d", "")
    monkeypatch.setenv("EVA_NO_WORKSPACE_CONFIG", "1")
    assert find_workspace_config(ws) is None
    monkeypatch.setenv("EVA_NO_WORKSPACE_CONFIG", "false")
    assert find_workspace_config(ws) == ws / "config.toml"


def test_find_workspace_config_none_when_absent(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    assert find_workspace_config(plain) is None


# ---------------------------------------------------------------------
# Override semantics
# ---------------------------------------------------------------------


def test_workspace_config_overrides_user_config(user_home, tmp_path, monkeypatch):
    ws = _workspace(
        tmp_path,
        "agent-e",
        """
[llm]
default_model = "workspace-model"
""",
    )
    monkeypatch.chdir(ws)

    cfg = get_config()
    assert cfg.llm.default_model == "workspace-model"
    # everything the workspace didn't declare is inherited from the user config
    assert cfg.llm.default_provider == "openai-codex"
    assert cfg.llm.system_prompt.content == "user system prompt"


def test_workspace_config_deep_merges_nested_tables(user_home, tmp_path, monkeypatch):
    ws = _workspace(
        tmp_path,
        "agent-f",
        """
[llm.system_prompt]
git_context = true
""",
    )
    monkeypatch.chdir(ws)

    cfg = get_config()
    assert cfg.llm.system_prompt.git_context is True  # overridden
    assert cfg.llm.system_prompt.content == "user system prompt"  # inherited
    assert cfg.llm.default_model == "user-default-model"  # inherited


def test_workspace_config_scopes_compaction_policy(user_home, tmp_path, monkeypatch):
    ws = _workspace(
        tmp_path,
        "agent-g",
        """
[compaction]
on_overflow = "rotate"
warning_threshold_percent = 80

[tool_compaction]
max_chars = 150000
""",
    )
    monkeypatch.chdir(ws)

    cfg = get_config()
    assert cfg.compaction.on_overflow == "rotate"
    assert cfg.compaction.warning_threshold_percent == 80.0
    assert cfg.tool_compaction.max_chars == 150000
    assert cfg.compaction.buffer_tokens == 20000  # default inherited


def test_reload_config_reapplies_workspace_override(user_home, tmp_path, monkeypatch):
    """Boundary re-evaluation reloads config from disk — the workspace override
    must survive a reload (sub-agents change their own config.toml mid-life)."""
    ws = _workspace(tmp_path, "agent-h", "[llm]\ndefault_model = 'workspace-model'\n")
    monkeypatch.chdir(ws)
    assert get_config().llm.default_model == "workspace-model"

    (ws / "config.toml").write_text("[llm]\ndefault_model = 'workspace-model-2'\n")
    from kon import reload_config

    reload_config()
    assert get_config().llm.default_model == "workspace-model-2"


def test_user_config_applies_when_no_workspace_config(user_home, tmp_path, monkeypatch):
    plain = tmp_path / "plain"
    plain.mkdir()
    monkeypatch.chdir(plain)
    assert get_config().llm.default_model == "user-default-model"


# ---------------------------------------------------------------------
# Failure fallback
# ---------------------------------------------------------------------


def test_malformed_workspace_config_is_ignored(user_home, tmp_path, monkeypatch, capsys):
    ws = _workspace(tmp_path, "agent-i", "this is not [valid toml {{{")
    monkeypatch.chdir(ws)
    reset_config()

    cfg = get_config()
    assert cfg.llm.default_model == "user-default-model"
    assert "Invalid workspace config" in capsys.readouterr().err


def test_invalid_workspace_values_fall_back_to_user_config(
    user_home, tmp_path, monkeypatch, capsys
):
    ws = _workspace(tmp_path, "agent-j", '[ui]\ntheme = "no-such-theme"\n')
    monkeypatch.chdir(ws)
    reset_config()

    cfg = get_config()
    assert cfg.llm.default_model == "user-default-model"
    assert cfg.ui.theme == "gruvbox-dark"
    assert "Workspace overrides ignored" in capsys.readouterr().err


def test_workspace_config_warnings_surface_in_launch_warnings(user_home, tmp_path, monkeypatch):
    from kon import consume_config_warnings

    ws = _workspace(tmp_path, "agent-k", "not toml {{{")
    monkeypatch.chdir(ws)
    reset_config()
    get_config()

    warnings = consume_config_warnings()
    assert any("workspace config" in w.lower() for w in warnings)
    assert kon_config.llm.default_model == "user-default-model"
