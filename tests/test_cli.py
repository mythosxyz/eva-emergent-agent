import sys

import pytest

from kon.cli import build_parser, main
from kon.core.types import UserMessage
from kon.llm.providers.mock import MockProvider
from kon.session import Session


def test_prompt_flag_takes_value():
    assert build_parser().parse_args(["-p", "hi"]).prompt == "hi"


def test_bare_prompt_flag_means_stdin():
    assert build_parser().parse_args(["-p"]).prompt == "-"


@pytest.mark.parametrize("provider", ["openai", "openrouter"])
def test_provider_uses_long_form(provider):
    assert build_parser().parse_args(["--provider", provider]).provider == provider


def test_prompt_no_longer_feeds_provider():
    assert build_parser().parse_args(["-p", "x"]).provider is None


def test_option_after_bare_prompt_falls_back_to_stdin():
    args = build_parser().parse_args(["-p", "-m", "x"])
    assert args.prompt == "-"
    assert args.model == "x"


def test_continue_and_resume_are_mutually_exclusive_without_prompt(monkeypatch):
    monkeypatch.setattr(
        "kon.ui.launch.run_tui", lambda args, *, extra_tools: (_ for _ in ()).throw(SystemExit(0))
    )
    monkeypatch.setattr(sys, "argv", ["kon", "-c", "-r", "abc123"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


@pytest.mark.parametrize("flags", [["-c"], ["-r", "abc123"]])
def test_prompt_combines_with_resume_flags(flags):
    args = build_parser().parse_args(["-p", "x", *flags])
    assert args.prompt == "x"
    assert args.continue_recent == ("-c" in flags)
    assert args.resume_session == ("abc123" if "-r" in flags else None)
    assert not args.main


def test_prompt_with_continue_and_resume_is_mutually_exclusive(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["kon", "-p", "x", "-c", "-r", "abc123"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


def test_main_rejected_with_prompt(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["kon", "-p", "x", "--main"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


def test_prompt_resume_end_to_end_through_main(monkeypatch, tmp_path, capsys):
    """Regression: `eva -p ... -r <id>` used to crash on a bad argparse dest
    (args.openai_compat) — exercise the full CLI wiring with a mock provider."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "kon.runtime.create_provider",
        lambda api_type, config: MockProvider(config, scenario="simple_text"),
    )

    monkeypatch.setattr(sys, "argv", ["kon", "-p", "night one"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 0
    stderr = capsys.readouterr().err
    session_id = next(
        line.split(" ", 1)[1].strip()
        for line in stderr.splitlines()
        if line.startswith("session: ")
    )

    monkeypatch.setattr(sys, "argv", ["kon", "-p", "night two", "-r", session_id])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 0

    info = next(s for s in Session.list(str(tmp_path)) if s.id == session_id)
    loaded = Session.load(info.path)
    prompts = [
        m.content
        for m in loaded.all_messages
        if isinstance(m, UserMessage) and isinstance(m.content, str)
    ]
    assert prompts == ["night one", "night two"]
