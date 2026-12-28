"""Tests for Continuation Recovery — compaction without compaction.

The compactionless scenario (``on_overflow = "rotate"`` plus the
``recovery_*`` knobs) replaces the LLM compaction summary with synthetic
messages around a pure shard rotation:

- pre-boundary: the % warning instructs the agent to write a recovery
  briefing to ``recovery_filename`` (the file-based replacement for the
  a chat scratchpad scratchpad flush),
- the boundary: the segment archives with a stub summary, zero LLM calls,
- post-boundary: a recovery message (recovery file read-back + identity
  file + identity trajectory — the last N prose messages, the built-in
  a transcript tap snapshot) is injected as a user message.
"""

from __future__ import annotations

import pytest

from kon import get_config, reset_config
from kon.core.recovery import (
    ROTATION_STUB_SUMMARY,
    build_recovery_message,
    default_warning_prompt,
    extract_prose_trajectory,
    format_prose_trajectory,
)
from kon.core.types import (
    AssistantMessage,
    StopReason,
    TextContent,
    ThinkingContent,
    ToolCall,
    Usage,
    UserMessage,
)
from kon.events import CompactionEndEvent, CompactionWarningEvent
from kon.llm.providers.mock import MockProvider
from kon.loop import Agent, AgentConfig
from kon.runtime import ConversationRuntime
from kon.session import CompactionEntry, MessageEntry, Session
from kon.sharding import CURRENT_FILENAME


@pytest.fixture(autouse=True)
def _no_system_md(monkeypatch):
    """Pin the config fallback chain (see test_compaction_prompts.py)."""
    import kon.context.system as system_mod

    monkeypatch.setattr(system_mod, "find_system_sections", lambda cwd=None: {})


# =================================================================================================
# Config
# =================================================================================================


def test_recovery_config_defaults():
    reset_config()
    cfg = get_config()
    assert cfg.compaction.on_overflow == "continue"
    assert cfg.compaction.recovery_filename == ""
    assert cfg.compaction.recovery_prose == 0
    assert cfg.compaction.recovery_prompt == ""
    # Default config is NOT armed: upstream /newshard behavior is unchanged.
    assert cfg.compaction.recovery_armed is False


def test_recovery_config_validation():
    from pydantic import ValidationError

    from kon.config import CompactionConfig

    with pytest.raises(ValidationError):
        CompactionConfig(recovery_prose=-1)
    with pytest.raises(ValidationError):
        CompactionConfig.model_validate({"on_overflow": "bogus"})
    assert CompactionConfig.model_validate({"on_overflow": "rotate"}).on_overflow == "rotate"


@pytest.mark.parametrize(
    ("fields", "armed"),
    [
        ({}, False),
        ({"on_overflow": "rotate"}, True),
        ({"recovery_filename": "RECOVERY.md"}, True),
        ({"recovery_prose": 1}, True),
        ({"recovery_prompt": "custom"}, True),
        ({"recovery_filename": "   "}, False),
    ],
)
def test_recovery_armed_matrix(fields, armed):
    from kon.config import CompactionConfig

    assert CompactionConfig(**fields).recovery_armed is armed


# =================================================================================================
# Pre-boundary warning defaults
# =================================================================================================


def test_default_warning_prompt_generic_unchanged():
    """Without recovery config the generic warning text is byte-identical to
    the previous built-in default (upstream behavior preserved)."""
    text = default_warning_prompt("", "continue")
    assert "compaction will run soon" in text
    assert "RECOVERY" not in text


def test_default_warning_prompt_names_recovery_file():
    text = default_warning_prompt("RECOVERY.md", "continue")
    assert "RECOVERY.md" in text
    assert "write tool" in text
    assert "5/17 items completed" in text  # batch progress must-preserve item
    assert "read this file back" in text


def test_default_warning_prompt_rotate_mode_without_file():
    text = default_warning_prompt("", "rotate")
    assert "compactionless rotation" in text
    assert "no summary will be" in text


@pytest.mark.asyncio
async def test_explicit_warning_prompt_wins_over_recovery_default(monkeypatch):
    """An operator-set warning_prompt is verbatim — recovery_filename does
    not hijack it."""
    reset_config()
    cfg = get_config()
    monkeypatch.setattr(cfg.compaction, "warning_threshold_percent", 80.0)
    monkeypatch.setattr(cfg.compaction, "recovery_filename", "RECOVERY.md")
    monkeypatch.setattr(
        cfg.compaction, "warning_prompt", "Flush to my own tool now. Compaction imminent."
    )

    session = Session.in_memory()
    session.append_message(UserMessage(content="hi"))
    session.append_message(
        AssistantMessage(
            content=[TextContent(text="hello")],
            stop_reason=StopReason.STOP,
            usage=Usage(input_tokens=160_000, output_tokens=100),
        )
    )
    agent = Agent(provider=MockProvider(), tools=[], session=session, config=AgentConfig())

    events = [e async for e in agent._check_compaction(StopReason.STOP, "sys", None)]
    assert any(isinstance(e, CompactionWarningEvent) for e in events)
    injected = [
        e.message.content
        for e in session.active_entries
        if isinstance(e, MessageEntry) and isinstance(e.message, UserMessage)
    ]
    assert any("my own tool" in str(c) for c in injected)


@pytest.mark.asyncio
async def test_warning_defaults_to_recovery_file_prompt(monkeypatch):
    """recovery_filename set (no explicit warning_prompt): the injected
    warning instructs the agent to write RECOVERY.md."""
    reset_config()
    cfg = get_config()
    monkeypatch.setattr(cfg.compaction, "warning_threshold_percent", 80.0)
    monkeypatch.setattr(cfg.compaction, "recovery_filename", "RECOVERY.md")

    session = Session.in_memory()
    session.append_message(UserMessage(content="hi"))
    session.append_message(
        AssistantMessage(
            content=[TextContent(text="hello")],
            stop_reason=StopReason.STOP,
            usage=Usage(input_tokens=160_000, output_tokens=100),
        )
    )
    agent = Agent(provider=MockProvider(), tools=[], session=session, config=AgentConfig())

    events = [e async for e in agent._check_compaction(StopReason.STOP, "sys", None)]
    assert any(isinstance(e, CompactionWarningEvent) for e in events)
    warnings = [
        e.message.content
        for e in session.active_entries
        if isinstance(e, MessageEntry) and isinstance(e.message, UserMessage)
    ]
    assert any("RECOVERY.md" in str(c) and "write tool" in str(c) for c in warnings)


# =================================================================================================
# Identity trajectory (the a transcript tap snapshot, built in)
# =================================================================================================


def _prose(text: str) -> AssistantMessage:
    return AssistantMessage(content=[TextContent(text=text)], stop_reason=StopReason.STOP)


def _tool_caller(text: str) -> AssistantMessage:
    return AssistantMessage(
        content=[TextContent(text=text), ToolCall(id="t1", name="bash", arguments={"c": "ls"})],
        stop_reason=StopReason.TOOL_USE,
    )


def test_extract_prose_trajectory_filters_and_orders():
    messages = [
        _prose("first words"),
        UserMessage(content="question"),
        _tool_caller("let me check"),
        _prose("middle words"),
        AssistantMessage(  # thinking is allowed, never quoted
            content=[ThinkingContent(thinking="hmm"), TextContent(text="final words")],
            stop_reason=StopReason.STOP,
        ),
        _tool_caller("another call"),
    ]
    assert extract_prose_trajectory(messages, 5) == ["first words", "middle words", "final words"]


def test_extract_prose_trajectory_count_limit():
    messages = [_prose("one"), _prose("two"), _prose("three")]
    assert extract_prose_trajectory(messages, 2) == ["two", "three"]


def test_extract_prose_trajectory_disabled():
    assert extract_prose_trajectory([_prose("x")], 0) == []


def test_extract_prose_trajectory_truncates_huge_messages():
    messages = [_prose("x" * 10_000)]
    lines = extract_prose_trajectory(messages, 1)
    assert len(lines) == 1
    assert len(lines[0]) <= 4200
    assert lines[0].endswith("[…truncated]")


def test_format_prose_trajectory_quotes_lines():
    formatted = format_prose_trajectory(["line one\nline two", "second msg"])
    assert formatted == "> line one\n> line two\n\n> second msg"


def test_format_prose_trajectory_empty():
    assert "no agent prose" in format_prose_trajectory([])


# =================================================================================================
# Recovery message construction
# =================================================================================================


def test_build_recovery_message_default_with_file_and_prose():
    text = build_recovery_message(
        recovery_filename="RECOVERY.md",
        recovery_prose=1,
        messages=[UserMessage(content="q"), _prose("I am mid-refactor")],
    )
    assert "Read RECOVERY.md" in text
    assert "SOUL.md or AGENTS.md" in text
    assert "identity trajectory" in text
    assert "> I am mid-refactor" in text
    assert "ROTATION_OK" in text


def test_build_recovery_message_without_file_omits_readback():
    text = build_recovery_message(
        recovery_prose=0, messages=[UserMessage(content="q"), _prose("words")]
    )
    assert "Read RECOVERY.md" not in text
    assert "{recovery_file}" not in text
    assert "SOUL.md or AGENTS.md" in text


def test_build_recovery_message_custom_prompt_placeholders():
    custom = "Read {recovery_file} and your notes.\nTrajectory: {prose}\nBraces {ok} stay literal."
    text = build_recovery_message(
        recovery_filename="RECOVERY.md",
        recovery_prose=1,
        recovery_prompt=custom,
        messages=[_prose("snapshot text")],
    )
    assert "Read RECOVERY.md and your notes." in text
    assert "> snapshot text" in text
    assert "{ok} stay literal." in text


def test_build_recovery_message_custom_prompt_prose_appended_without_placeholder():
    text = build_recovery_message(
        recovery_prose=1, recovery_prompt="Custom checklist.", messages=[_prose("snapshot text")]
    )
    assert text.startswith("Custom checklist.")
    assert "> snapshot text" in text


# =================================================================================================
# Auto-rotate on overflow: the compactionless boundary in the agent loop
# =================================================================================================


def _overflow_session_with_prose() -> Session:
    session = Session.in_memory()
    session.append_message(UserMessage(content="q1"))
    session.append_message(_prose("working on the launcher refactor"))
    session.append_message(
        AssistantMessage(
            content=[TextContent(text="done with step 2")],
            stop_reason=StopReason.STOP,
            usage=Usage(input_tokens=200_000, output_tokens=100),  # > usable window
        )
    )
    return session


@pytest.mark.asyncio
async def test_rotate_on_overflow_makes_no_llm_call(monkeypatch):
    """on_overflow = "rotate": overflow archives the segment with the stub
    summary and the recovery message — the summarisation LLM is never
    invoked (build_summary patched to explode proves it)."""
    reset_config()
    cfg = get_config()
    monkeypatch.setattr(cfg.compaction, "on_overflow", "rotate")
    monkeypatch.setattr(cfg.compaction, "recovery_filename", "RECOVERY.md")
    monkeypatch.setattr(cfg.compaction, "recovery_prose", 2)

    def _boom(*args, **kwargs):
        raise AssertionError("compactionless rotation must not call build_summary")

    monkeypatch.setattr("kon.loop.build_summary", _boom)

    session = _overflow_session_with_prose()
    agent = Agent(provider=MockProvider(), tools=[], session=session, config=AgentConfig())

    events = [e async for e in agent._check_compaction(StopReason.STOP, "sys", None)]

    assert [type(e) for e in events][:2] == [type(events[0]), CompactionEndEvent]
    end = next(e for e in events if isinstance(e, CompactionEndEvent))
    assert not end.aborted

    boundary = next(e for e in reversed(session.all_entries) if isinstance(e, CompactionEntry))
    assert boundary.summary == ROTATION_STUB_SUMMARY
    assert boundary.details is not None
    assert boundary.details["reason"] == "rotate"
    assert boundary.details["manual"] is False


@pytest.mark.asyncio
async def test_rotate_on_overflow_injects_recovery_message(monkeypatch):
    reset_config()
    cfg = get_config()
    monkeypatch.setattr(cfg.compaction, "on_overflow", "rotate")
    monkeypatch.setattr(cfg.compaction, "recovery_filename", "RECOVERY.md")
    monkeypatch.setattr(cfg.compaction, "recovery_prose", 2)

    session = _overflow_session_with_prose()
    agent = Agent(provider=MockProvider(), tools=[], session=session, config=AgentConfig())

    events = [e async for e in agent._check_compaction(StopReason.STOP, "sys", None)]
    assert any(isinstance(e, CompactionEndEvent) and not e.aborted for e in events)

    # The recovery message is the last entry: read-back + identity file +
    # trajectory quoting the agent's own last words before the boundary.
    recovery = session.active_entries[-1]
    assert isinstance(recovery, MessageEntry) and isinstance(recovery.message, UserMessage)
    content = str(recovery.message.content)
    assert "Read RECOVERY.md" in content
    assert "SOUL.md or AGENTS.md" in content
    assert "> working on the launcher refactor" in content
    assert "> done with step 2" in content
    # The warning cycle resets so the next window can warn again.
    assert agent.compaction_warning_fired is False


@pytest.mark.asyncio
async def test_rotate_on_overflow_respects_custom_recovery_prompt(monkeypatch):
    reset_config()
    cfg = get_config()
    monkeypatch.setattr(cfg.compaction, "on_overflow", "rotate")
    monkeypatch.setattr(cfg.compaction, "recovery_prompt", "Custom recovery prose {prose}")
    monkeypatch.setattr(cfg.compaction, "recovery_prose", 1)

    session = _overflow_session_with_prose()
    agent = Agent(provider=MockProvider(), tools=[], session=session, config=AgentConfig())

    events = [e async for e in agent._check_compaction(StopReason.STOP, "sys", None)]
    assert any(isinstance(e, CompactionEndEvent) and not e.aborted for e in events)

    recovery = session.active_entries[-1]
    assert isinstance(recovery, MessageEntry) and isinstance(recovery.message, UserMessage)
    content = str(recovery.message.content)
    assert content.startswith("Custom recovery prose")
    assert "> done with step 2" in content


# =================================================================================================
# Manual /newshard with recovery armed
# =================================================================================================


@pytest.fixture
def sessions_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(Session, "get_sessions_dir", staticmethod(lambda cwd: tmp_path))
    return tmp_path


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    """Isolated config dir with a real config.toml; the boundary reloads
    config from disk (Layer B), so these tests exercise the actual
    reload-then-recover path rather than in-memory monkeypatching."""
    home = tmp_path / "xdg"
    (home / "eva").mkdir(parents=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home))
    reset_config()
    return home / "eva"


def _write_recovery_config(config_dir, **compaction):
    """Write a minimal config.toml with [compaction] recovery knobs."""
    from kon.config import CURRENT_CONFIG_VERSION

    lines = ["[meta]", f"config_version = {CURRENT_CONFIG_VERSION}", "", "[compaction]"]
    for key, value in compaction.items():
        lines.append(f"{key} = {value}")
    config_dir.joinpath("config.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    reset_config()


def _runtime_with_session(cwd: str, session: Session) -> ConversationRuntime:
    runtime = ConversationRuntime(
        cwd=cwd,
        model="some-dead-model",
        model_provider=None,
        api_key=None,
        base_url=None,
        thinking_level="high",
        tools=[],
    )
    # provider deliberately left as None: rotation must not need one
    runtime.session = session
    return runtime


def test_newshard_injects_recovery_when_armed(sessions_dir, config_dir):
    _write_recovery_config(config_dir, recovery_filename='"RECOVERY.md"', recovery_prose=1)

    session = Session.create(cwd="/w", provider="p", model_id="m")
    session.append_message(UserMessage(content="q1"))
    session.append_message(
        AssistantMessage(
            content=[TextContent(text="my identity trajectory line")],
            stop_reason=StopReason.STOP,
            usage=Usage(input_tokens=1200, output_tokens=300),
        )
    )
    runtime = _runtime_with_session("/w", session)

    runtime.rotate_now("operator summary")

    messages = session.messages
    # compacted pair + injected recovery message
    assert len(messages) == 3
    recovery = messages[-1]
    assert isinstance(recovery, UserMessage)
    content = str(recovery.content)
    assert "Read RECOVERY.md" in content
    assert "> my identity trajectory line" in content
    # The shard archived the segment; current.jsonl rotated as usual.
    assert (sessions_dir / CURRENT_FILENAME).exists()


def test_newshard_armed_by_rotate_mode_alone(sessions_dir, config_dir):
    """on_overflow = "rotate" arms the manual path too — no other knobs needed."""
    _write_recovery_config(config_dir, on_overflow='"rotate"')
    session = Session.create(cwd="/w", provider="p", model_id="m")
    session.append_message(UserMessage(content="q1"))
    session.append_message(_prose("words before the boundary"))
    runtime = _runtime_with_session("/w", session)

    runtime.rotate_now()

    messages = session.messages
    assert len(messages) == 3
    content = str(messages[-1].content)
    assert "compactionless rotation" in content
    # No recovery file configured → no read-back checklist line, but the
    # identity file line is always present.
    assert "SOUL.md or AGENTS.md" in content


def test_newshard_default_config_injects_nothing(sessions_dir):
    """Upstream behavior: default config, /newshard injects no synthetic
    message (the boundary summary alone carries the context)."""
    reset_config()

    session = Session.create(cwd="/w", provider="p", model_id="m")
    session.append_message(UserMessage(content="q1"))
    session.append_message(_prose("a1"))
    runtime = _runtime_with_session("/w", session)

    runtime.rotate_now("summary")

    assert len(session.messages) == 2
