"""Tests for CLI handling of --api-key and llm.default_api_key."""

from __future__ import annotations

import sys

from kon import get_config, reset_config


def test_cli_falls_back_to_default_api_key(monkeypatch):
    """When --api-key is not passed on CLI, the config-file value is used."""
    reset_config()
    get_config()._parsed.llm.default_api_key = "sk-from-config"

    captured: dict[str, str | None] = {}

    def fake_run_tui(args, *, extra_tools):
        captured["api_key"] = args.api_key
        raise SystemExit(0)

    monkeypatch.setattr("kon.ui.launch.run_tui", fake_run_tui)
    monkeypatch.setattr(sys, "argv", ["eva"])

    from kon.cli import main

    try:
        main()
    except SystemExit as e:
        assert e.code == 0

    assert captured["api_key"] == "sk-from-config"


def test_cli_flag_overrides_default_api_key(monkeypatch):
    """When --api-key IS passed on CLI, it wins over the config-file value."""
    reset_config()
    get_config()._parsed.llm.default_api_key = "sk-from-config"

    captured: dict[str, str | None] = {}

    def fake_run_tui(args, *, extra_tools):
        captured["api_key"] = args.api_key
        raise SystemExit(0)

    monkeypatch.setattr("kon.ui.launch.run_tui", fake_run_tui)
    monkeypatch.setattr(sys, "argv", ["eva", "--api-key", "sk-from-cli"])

    from kon.cli import main

    try:
        main()
    except SystemExit as e:
        assert e.code == 0

    assert captured["api_key"] == "sk-from-cli"


def test_cli_no_api_key_when_neither_set(monkeypatch):
    """When neither CLI nor config sets api_key, args.api_key stays None."""
    reset_config()
    get_config()._parsed.llm.default_api_key = ""

    captured: dict[str, str | None] = {}

    def fake_run_tui(args, *, extra_tools):
        captured["api_key"] = args.api_key
        raise SystemExit(0)

    monkeypatch.setattr("kon.ui.launch.run_tui", fake_run_tui)
    monkeypatch.setattr(sys, "argv", ["eva"])

    from kon.cli import main

    try:
        main()
    except SystemExit as e:
        assert e.code == 0

    assert captured["api_key"] is None
