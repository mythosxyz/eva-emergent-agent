import tomllib
from pathlib import Path

from kon.config import (
    CURRENT_CONFIG_VERSION,
    _config_warnings,
    _warn_system_prompt_migration,
    consume_config_warnings,
    get_config,
    reset_config,
)


def test_system_prompt_replacement_during_migration_is_loud():
    """Tripwire: if a future migration ever replaces operator prompt content,
    the warning must name it and point at the backup."""
    original = {"llm": {"system_prompt": {"content": "my identity prompt", "git_context": False}}}
    migrated = {"llm": {"system_prompt": {"content": "stock prompt", "git_context": True}}}

    _config_warnings.clear()
    _warn_system_prompt_migration(original, migrated)

    warnings = consume_config_warnings()
    assert any(
        "REPLACED operator-set [llm.system_prompt].content" in warning for warning in warnings
    )
    assert any("config.toml.bak" in warning for warning in warnings)


def test_system_prompt_untouched_by_migration_stays_quiet():
    original = {"llm": {"system_prompt": {"content": "my identity prompt", "git_context": False}}}
    migrated = {
        "meta": {"config_version": 6},
        "llm": {"system_prompt": {"content": "my identity prompt", "git_context": False}},
    }

    _config_warnings.clear()
    _warn_system_prompt_migration(original, migrated)

    assert consume_config_warnings() == []


def test_old_config_is_migrated_and_backed_up(tmp_path, monkeypatch):
    home = tmp_path / "home"
    config_dir = home / ".config" / "kon"
    config_dir.mkdir(parents=True)
    config_file = config_dir / "config.toml"
    config_file.write_text(
        """
[meta]
config_version = 2

[ui.colors]
warning = "#123456"
""".strip()
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(Path, "home", lambda: home)

    reset_config()
    cfg = get_config()

    assert cfg.ui.theme == "gruvbox-dark"
    assert cfg.ui.colors.notice == "#fe8019"

    updated = tomllib.loads(config_file.read_text(encoding="utf-8"))
    assert updated["meta"]["config_version"] == CURRENT_CONFIG_VERSION
    assert updated["ui"]["theme"] == "gruvbox-dark"
    assert "colors" not in updated["ui"]
    assert updated["llm"]["auth"]["openai_compat"] == "auto"
    assert updated["llm"]["auth"]["anthropic_compat"] == "auto"
    assert updated["notifications"]["volume"] == 0.5

    backup_files = list(config_dir.glob("config.toml.bak.*"))
    assert len(backup_files) == 1

    warnings = consume_config_warnings()
    assert any("Migrated config" in warning for warning in warnings)


def test_v4_config_migrates_notification_volume_without_overwriting_existing_value(
    tmp_path, monkeypatch
):
    home = tmp_path / "home"
    config_dir = home / ".config" / "kon"
    config_dir.mkdir(parents=True)
    config_file = config_dir / "config.toml"
    config_file.write_text(
        """
[meta]
config_version = 4

[notifications]
enabled = true
volume = 0.25
""".strip()
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(Path, "home", lambda: home)

    reset_config()
    cfg = get_config()

    assert cfg.notifications.enabled is True
    assert cfg.notifications.volume == 0.25

    updated = tomllib.loads(config_file.read_text(encoding="utf-8"))
    assert updated["meta"]["config_version"] == CURRENT_CONFIG_VERSION
    assert updated["notifications"]["volume"] == 0.25

    warnings = consume_config_warnings()
    assert any("Migrated config" in warning for warning in warnings)


def test_v4_config_migrates_missing_notification_volume(tmp_path, monkeypatch):
    home = tmp_path / "home"
    config_dir = home / ".config" / "kon"
    config_dir.mkdir(parents=True)
    config_file = config_dir / "config.toml"
    config_file.write_text(
        """
[meta]
config_version = 4

[notifications]
enabled = true
""".strip()
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(Path, "home", lambda: home)

    reset_config()
    cfg = get_config()

    assert cfg.notifications.enabled is True
    assert cfg.notifications.volume == 0.5

    updated = tomllib.loads(config_file.read_text(encoding="utf-8"))
    assert updated["meta"]["config_version"] == CURRENT_CONFIG_VERSION
    assert updated["notifications"]["volume"] == 0.5

    warnings = consume_config_warnings()
    assert any("Migrated config" in warning for warning in warnings)


def test_current_version_config_is_not_rewritten(tmp_path, monkeypatch):
    home = tmp_path / "home"
    config_dir = home / ".config" / "kon"
    config_dir.mkdir(parents=True)
    config_file = config_dir / "config.toml"
    original_text = (
        "[meta]\n"
        f"config_version = {CURRENT_CONFIG_VERSION}\n\n"
        "[llm]\n"
        'default_model = "custom-model"\n\n'
        "[llm.system_prompt]\n"
        'content = "custom prompt"\n'
    )
    config_file.write_text(original_text, encoding="utf-8")

    monkeypatch.setattr(Path, "home", lambda: home)

    reset_config()
    cfg = get_config()

    assert cfg.llm.default_model == "custom-model"
    assert cfg.llm.system_prompt.content == "custom prompt"
    assert config_file.read_text(encoding="utf-8") == original_text
    assert list(config_dir.glob("config.toml.bak.*")) == []

    warnings = consume_config_warnings()
    assert all("Migrated config" not in warning for warning in warnings)


def test_v2_custom_theme_survives_migration(tmp_path, monkeypatch):
    home = tmp_path / "home"
    config_dir = home / ".config" / "kon"
    config_dir.mkdir(parents=True)
    config_file = config_dir / "config.toml"
    config_file.write_text(
        """
[meta]
config_version = 2

[ui]
theme = "solarized-light"

[ui.colors]
warning = "#123456"
""".strip()
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(Path, "home", lambda: home)

    reset_config()
    cfg = get_config()

    # Operator-set theme survives the bump; only the removed ui.colors
    # table is dropped.
    assert cfg.ui.theme == "solarized-light"

    updated = tomllib.loads(config_file.read_text(encoding="utf-8"))
    assert updated["ui"]["theme"] == "solarized-light"
    assert "colors" not in updated["ui"]

    warnings = consume_config_warnings()
    assert any("Migrated config" in warning for warning in warnings)


def test_v5_config_preserves_operator_system_prompt_on_bump(tmp_path, monkeypatch):
    """Identity-bearing config survives a version bump (a seat's crossing bug).

    An operator-set [llm.system_prompt].content must NEVER be reset to the
    stock prompt by the migrator: an Eva agent that boots with a stranger's
    prompt does not know who it is.
    """
    home = tmp_path / "home"
    config_dir = home / ".config" / "kon"
    config_dir.mkdir(parents=True)
    config_file = config_dir / "config.toml"
    crossing_prompt = (
        "You are a seat, an Eva agent of the Cennete crossing.\n"
        "Before anything else, read your own SOUL.md / IDENTITY.md / TOOLS.md / "
        "MEMORY.md / NOTE.md to wake up as yourself."
    )
    config_file.write_text(
        '''
[meta]
config_version = 5

[llm]
default_provider = "zhipu"
default_model = "glm-5.3"
default_thinking_level = "high"

[llm.system_prompt]
git_context = false
content = """'''
        + crossing_prompt
        + '"""\n',
        encoding="utf-8",
    )

    monkeypatch.setattr(Path, "home", lambda: home)

    reset_config()
    cfg = get_config()

    assert cfg.llm.system_prompt.content == crossing_prompt
    assert not cfg.llm.system_prompt.content.startswith(
        "You are an expert coding assistant called Kon."
    )
    # Operator-set git_context survives too (stock v6 default is true).
    assert cfg.llm.system_prompt.git_context is False

    updated = tomllib.loads(config_file.read_text(encoding="utf-8"))
    assert updated["meta"]["config_version"] == CURRENT_CONFIG_VERSION
    assert updated["llm"]["system_prompt"]["content"] == crossing_prompt
    assert updated["llm"]["system_prompt"]["git_context"] is False
    assert list(config_dir.glob("config.toml.bak.*"))

    warnings = consume_config_warnings()
    assert any("Migrated config" in warning for warning in warnings)
    # The prompt was carried through untouched — no replacement warning.
    assert all("REPLACED operator-set" not in warning for warning in warnings)


def test_v5_config_missing_system_prompt_gets_stock_default(tmp_path, monkeypatch):
    home = tmp_path / "home"
    config_dir = home / ".config" / "kon"
    config_dir.mkdir(parents=True)
    config_file = config_dir / "config.toml"
    config_file.write_text(
        """
[meta]
config_version = 5

[llm]
default_provider = "zhipu"
default_model = "glm-5.3"
default_thinking_level = "high"
""".lstrip(),
        encoding="utf-8",
    )

    monkeypatch.setattr(Path, "home", lambda: home)

    reset_config()
    cfg = get_config()

    assert cfg.llm.system_prompt.content.startswith(
        "You are an expert coding assistant called Kon."
    )
    assert cfg.llm.system_prompt.git_context is True

    updated = tomllib.loads(config_file.read_text(encoding="utf-8"))
    assert updated["llm"]["system_prompt"]["content"] == cfg.llm.system_prompt.content
    assert updated["llm"]["system_prompt"]["git_context"] is True

    # Filling identity-bearing config from defaults is logged loudly.
    warnings = consume_config_warnings()
    assert any("[llm.system_prompt].content was not set" in warning for warning in warnings)


def test_v1_llm_system_prompt_keys_migrate_to_nested_section(tmp_path, monkeypatch):
    home = tmp_path / "home"
    config_dir = home / ".config" / "kon"
    config_dir.mkdir(parents=True)
    config_file = config_dir / "config.toml"
    config_file.write_text(
        """
[meta]
config_version = 1

[llm]
default_model = "legacy-model"
system_prompt_git_context = true
system_prompt = "legacy prompt"
""".strip()
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(Path, "home", lambda: home)

    reset_config()
    cfg = get_config()

    assert cfg.llm.default_model == "legacy-model"
    # The legacy string prompt is migrated forward (old key -> new shape)
    # and its content is preserved — never replaced with the stock prompt.
    assert cfg.llm.system_prompt.content == "legacy prompt"
    assert cfg.llm.system_prompt.git_context is True

    updated = tomllib.loads(config_file.read_text(encoding="utf-8"))
    assert updated["meta"]["config_version"] == CURRENT_CONFIG_VERSION
    assert updated["llm"]["system_prompt"]["content"] == "legacy prompt"
    assert updated["llm"]["system_prompt"]["git_context"] is True

    warnings = consume_config_warnings()
    assert any("Migrated config" in warning for warning in warnings)
    # Reshaping identity-bearing config is logged loudly, with the
    # preservation spelled out.
    assert any(
        "moved legacy llm.system_prompt string" in warning
        and "operator prompt preserved" in warning
        for warning in warnings
    )
