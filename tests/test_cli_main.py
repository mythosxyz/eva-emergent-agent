"""Tests for the --main flag and related CLI argument handling."""

import sys

import pytest

from kon.cli import build_parser, main


def test_main_flag_parses_true():
    args = build_parser().parse_args(["--main"])
    assert args.main is True


def test_main_flag_default_false():
    args = build_parser().parse_args([])
    assert args.main is False


def test_main_conflicts_with_continue(monkeypatch):
    """--main and --continue are mutually exclusive."""
    monkeypatch.setattr(sys, "argv", ["eva", "--main", "--continue"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


def test_main_conflicts_with_resume(monkeypatch):
    """--main and --resume are mutually exclusive."""
    monkeypatch.setattr(sys, "argv", ["eva", "--main", "-r", "abc123"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


def test_main_conflicts_with_prompt(monkeypatch):
    """--main is not supported with -p/--prompt."""
    monkeypatch.setattr(sys, "argv", ["eva", "--main", "-p", "hello"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


def test_main_translates_to_continue_when_no_session_id(monkeypatch):
    """With [main] session_id empty, --main sets continue_recent=True."""
    from kon import config, get_config, reset_config

    reset_config()
    get_config()._parsed.main.workspace = ""
    get_config()._parsed.main.session_id = ""
    get_config()._parsed.ipc.enabled = False

    captured = {}

    def fake_run_tui(args, *, extra_tools):
        captured["continue_recent"] = args.continue_recent
        captured["resume_session"] = args.resume_session
        raise SystemExit(0)

    monkeypatch.setattr("kon.ui.launch.run_tui", fake_run_tui)
    monkeypatch.setattr(sys, "argv", ["eva", "--main"])

    try:
        main()
    except SystemExit as e:
        assert e.code == 0

    assert captured["continue_recent"] is True
    assert captured["resume_session"] is None
    assert config.ipc.enabled is True  # auto-enabled


def test_main_translates_to_resume_when_session_id_set(monkeypatch):
    """With [main] session_id set, --main sets resume_session=ID."""
    from kon import config, get_config, reset_config

    reset_config()
    get_config()._parsed.main.workspace = ""
    get_config()._parsed.main.session_id = "abc123"
    get_config()._parsed.ipc.enabled = False

    captured = {}

    def fake_run_tui(args, *, extra_tools):
        captured["continue_recent"] = args.continue_recent
        captured["resume_session"] = args.resume_session
        raise SystemExit(0)

    monkeypatch.setattr("kon.ui.launch.run_tui", fake_run_tui)
    monkeypatch.setattr(sys, "argv", ["eva", "--main"])

    try:
        main()
    except SystemExit as e:
        assert e.code == 0

    assert captured["continue_recent"] is False
    assert captured["resume_session"] == "abc123"
    assert config.ipc.enabled is True


def test_ipc_subcommand_parses():
    args = build_parser().parse_args(["ipc", "send", "hello"])
    assert args.subcommand == "ipc"
    assert args.ipc_action == "send"
    assert args.prompt == "hello"
    assert args.priority == "pending"


def test_ipc_send_priority_flag():
    args = build_parser().parse_args(["ipc", "send", "--priority", "steer", "interrupt please"])
    assert args.priority == "steer"
    assert args.prompt == "interrupt please"


def test_ipc_status_parses():
    args = build_parser().parse_args(["ipc", "status"])
    assert args.subcommand == "ipc"
    assert args.ipc_action == "status"


def test_ipc_sockets_parses():
    args = build_parser().parse_args(["ipc", "sockets"])
    assert args.subcommand == "ipc"
    assert args.ipc_action == "sockets"
