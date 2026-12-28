"""Surface-rename (kon→eva) compatibility tests.

These verify:
- ``CONFIG_DIR_NAME`` is now ``eva``
- ``get_config_dir()`` falls back to ``~/.config/kon`` when ``~/.config/eva``
  is absent (so existing user configs keep working)
- ``default_base_url_for_api`` honours ``EVA_BASE_URL`` and falls back to
  ``KON_BASE_URL`` for backwards compatibility
"""

from pathlib import Path

from kon.config import CONFIG_DIR_NAME, get_config_dir, reset_config
from kon.llm import ApiType
from kon.runtime import default_base_url_for_api


def test_config_dir_name_is_eva():
    assert CONFIG_DIR_NAME == "eva"


def test_get_config_dir_returns_primary_when_eva_exists(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".config" / "eva").mkdir(parents=True)
    (home / ".config" / "kon").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)

    assert get_config_dir() == home / ".config" / "eva"


def test_get_config_dir_falls_back_to_legacy_kon(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".config" / "kon").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)

    assert get_config_dir() == home / ".config" / "kon"


def test_get_config_dir_returns_eva_when_neither_exists(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)

    assert get_config_dir() == home / ".config" / "eva"


def test_get_config_dir_respects_xdg_config_home(tmp_path, monkeypatch):
    xdg = tmp_path / "xdg"
    (xdg / "eva").mkdir(parents=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")

    assert get_config_dir() == xdg / "eva"


def test_default_base_url_prefers_eva_env(tmp_path, monkeypatch):
    monkeypatch.setenv("EVA_BASE_URL", "http://eva.test/v1")
    monkeypatch.setenv("KON_BASE_URL", "http://kon.test/v1")
    reset_config()
    assert default_base_url_for_api(ApiType.OPENAI_COMPLETIONS) == "http://eva.test/v1"


def test_default_base_url_falls_back_to_kon_env(tmp_path, monkeypatch):
    monkeypatch.delenv("EVA_BASE_URL", raising=False)
    monkeypatch.setenv("KON_BASE_URL", "http://legacy.test/v1")
    reset_config()
    assert default_base_url_for_api(ApiType.OPENAI_COMPLETIONS) == "http://legacy.test/v1"


def test_default_base_url_uses_builtin_default_when_no_env(tmp_path, monkeypatch):
    monkeypatch.delenv("EVA_BASE_URL", raising=False)
    monkeypatch.delenv("KON_BASE_URL", raising=False)
    reset_config()
    assert default_base_url_for_api(ApiType.OPENAI_COMPLETIONS) == (
        "https://api.z.ai/api/coding/paas/v4"
    )
