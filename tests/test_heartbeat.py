import pytest

from kon import get_config, reset_config
from kon.context.heartbeat import find_heartbeat


def _write_heartbeat(path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_find_heartbeat_in_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_heartbeat(tmp_path / "HEARTBEAT.md", "# Tasks\n- do thing\n")
    monkeypatch.setenv("HOME", str(tmp_path))

    result = find_heartbeat(str(tmp_path))

    assert result is not None
    path, content = result
    assert path == str(tmp_path / "HEARTBEAT.md")
    assert "do thing" in content


def test_find_heartbeat_returns_none_when_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))

    assert find_heartbeat(str(tmp_path)) is None


def test_find_heartbeat_ignores_empty_or_whitespace_only(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    _write_heartbeat(tmp_path / "HEARTBEAT.md", "   \n\n\t\n")

    assert find_heartbeat(str(tmp_path)) is None


def test_find_heartbeat_walks_to_ancestor(tmp_path, monkeypatch):
    project_root = tmp_path / "project"
    nested = project_root / "src" / "module"
    nested.mkdir(parents=True)
    (project_root / ".git").mkdir()
    _write_heartbeat(project_root / "HEARTBEAT.md", "ancestor heartbeat\n")

    monkeypatch.setenv("HOME", str(tmp_path))

    result = find_heartbeat(str(nested))

    assert result is not None
    path, content = result
    assert path == str(project_root / "HEARTBEAT.md")
    assert content.strip() == "ancestor heartbeat"


def test_find_heartbeat_prefers_cwd_over_ancestor(tmp_path, monkeypatch):
    project_root = tmp_path / "project"
    nested = project_root / "sub"
    nested.mkdir(parents=True)
    (project_root / ".git").mkdir()
    _write_heartbeat(project_root / "HEARTBEAT.md", "ancestor\n")
    _write_heartbeat(nested / "HEARTBEAT.md", "nearest\n")

    monkeypatch.setenv("HOME", str(tmp_path))

    result = find_heartbeat(str(nested))

    assert result is not None
    _, content = result
    assert content.strip() == "nearest"


def test_find_heartbeat_respects_custom_filename(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    _write_heartbeat(tmp_path / "PULSE.md", "custom\n")

    cfg = get_config()
    cfg._parsed.heartbeat.filename = "PULSE.md"

    try:
        result = find_heartbeat(str(tmp_path))
    finally:
        reset_config()

    assert result is not None
    _, content = result
    assert content.strip() == "custom"


def test_heartbeat_config_defaults_match_toml():
    cfg = get_config()
    assert cfg.heartbeat.enabled is False
    assert cfg.heartbeat.interval_minutes == 30.0
    assert cfg.heartbeat.filename == "HEARTBEAT.md"


def test_heartbeat_config_rejects_zero_or_negative_interval():
    from pydantic import ValidationError

    from kon.config import HeartbeatConfig

    with pytest.raises(ValidationError):
        HeartbeatConfig(enabled=True, interval_minutes=0)
    with pytest.raises(ValidationError):
        HeartbeatConfig(enabled=True, interval_minutes=-5)
