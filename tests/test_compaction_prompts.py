"""Tests for configurable compaction prompt prose ([compaction] overrides).

Incident background: with a small compaction delegate model, the built-in
summarisation prompt produced a summary whose wording — combined with the
default post-compaction "continue" message — led an Eva agent to badly
misread its instructions right after auto-compaction. These tests pin the
three prose overrides that let operators keep the wording explicit:

- ``manual_summary_prompt`` — sent to the delegate on /compact
- ``auto_summary_prompt``   — sent to the delegate on overflow compaction
- ``continue_prompt``       — injected into the agent's context after an
  auto-compaction when on_overflow = "continue"
"""

from __future__ import annotations

import pytest

from kon import get_config, reset_config
from kon.core.compaction import (
    SUMMARIZATION_PROMPT,
    build_summary,
    generate_summary,
    resolve_summary_prompt,
)
from kon.core.types import AssistantMessage, StopReason, TextContent, Usage, UserMessage
from kon.events import CompactionEndEvent
from kon.llm.providers.mock import MockProvider
from kon.loop import _DEFAULT_CONTINUE_PROMPT, Agent, AgentConfig
from kon.session import CompactionEntry, MessageEntry, Session


@pytest.fixture(autouse=True)
def _no_system_md(monkeypatch):
    """These tests pin the CONFIG fallback chain for the compaction prose.

    SYSTEM.md (the repo root's own template included) shadows config prose
    at fire time by design — hidden here so the fallback behavior under
    test stays isolated. SYSTEM.md resolution itself is tested in
    test_system_md.py with explicit cwds.
    """
    import kon.context.system as system_mod

    monkeypatch.setattr(system_mod, "find_system_sections", lambda cwd=None: {})


CUSTOM_PROMPT = "CUSTOM DELEGATE PROMPT: summarise in bullet points only."
CUSTOM_CONTINUE = "CUSTOM CONTINUE: verify your task list, then wait for the user."


class _RecordingProvider(MockProvider):
    """MockProvider that records every message list passed to stream()."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls: list[list] = []

    async def stream(self, messages, **kw):
        self.calls.append(list(messages))
        return await super().stream(messages, **kw)


def _last_user_text(messages) -> str:
    last_user = [m for m in messages if isinstance(m, UserMessage)][-1]
    content = last_user.content
    assert isinstance(content, str)
    return content


def _make_session_with_usage(input_tokens: int) -> Session:
    session = Session.in_memory()
    session.append_message(UserMessage(content="hi"))
    session.append_message(
        AssistantMessage(
            content=[TextContent(text="hello")],
            stop_reason=StopReason.STOP,
            usage=Usage(input_tokens=input_tokens, output_tokens=100),
        )
    )
    return session


def _set_compaction_prompts(monkeypatch, *, manual="", auto_prompt="", continue_prompt="") -> None:
    cfg = get_config()
    monkeypatch.setattr(cfg.compaction, "manual_summary_prompt", manual)
    monkeypatch.setattr(cfg.compaction, "auto_summary_prompt", auto_prompt)
    monkeypatch.setattr(cfg.compaction, "continue_prompt", continue_prompt)


# ---------------------------------------------------------------------------
# resolve_summary_prompt
# ---------------------------------------------------------------------------


def test_resolve_summary_prompt_none_uses_default():
    assert resolve_summary_prompt(None) == SUMMARIZATION_PROMPT


def test_resolve_summary_prompt_empty_uses_default():
    assert resolve_summary_prompt("") == SUMMARIZATION_PROMPT


def test_resolve_summary_prompt_whitespace_uses_default():
    assert resolve_summary_prompt("   \n\t ") == SUMMARIZATION_PROMPT


def test_resolve_summary_prompt_custom_wins():
    assert resolve_summary_prompt(CUSTOM_PROMPT) == CUSTOM_PROMPT


# ---------------------------------------------------------------------------
# generate_summary / build_summary prompt plumbing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_generate_summary_sends_custom_prompt():
    reset_config()
    provider = _RecordingProvider(scenario="simple_text")

    await generate_summary([UserMessage(content="hello")], provider, prompt=CUSTOM_PROMPT)

    assert len(provider.calls) == 1
    assert _last_user_text(provider.calls[0]) == CUSTOM_PROMPT


@pytest.mark.asyncio
async def test_generate_summary_sends_builtin_default_when_unset():
    reset_config()
    provider = _RecordingProvider(scenario="simple_text")

    await generate_summary([UserMessage(content="hello")], provider, prompt=None)
    await generate_summary([UserMessage(content="hello")], provider, prompt="")

    assert len(provider.calls) == 2
    assert _last_user_text(provider.calls[0]) == SUMMARIZATION_PROMPT
    assert _last_user_text(provider.calls[1]) == SUMMARIZATION_PROMPT


@pytest.mark.asyncio
async def test_build_summary_passes_prompt_through_chunked_path():
    """The chunked reduction must use the same configured prompt on every call."""
    reset_config()
    provider = _RecordingProvider(scenario="simple_text")

    # Three large messages with a tiny cap → multiple chunks + a final reduce.
    big = "x" * 400_000  # ~100K tokens each
    messages = [UserMessage(content=big), UserMessage(content=big), UserMessage(content=big)]

    await build_summary(messages, provider, token_cap=60_000, prompt=CUSTOM_PROMPT)

    assert len(provider.calls) >= 4  # chunk + chunk + chunk + final reduce
    for call in provider.calls:
        assert _last_user_text(call) == CUSTOM_PROMPT


# ---------------------------------------------------------------------------
# Auto compaction: delegate prompt + continue prompt
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_auto_compaction_sends_configured_prompts(monkeypatch):
    reset_config()
    _set_compaction_prompts(
        monkeypatch, auto_prompt=CUSTOM_PROMPT, continue_prompt=CUSTOM_CONTINUE
    )

    # input_tokens=250_000 > usable (200000 - min(20000, 8192) = 191808)
    session = _make_session_with_usage(input_tokens=250_000)
    provider = _RecordingProvider(scenario="simple_text")
    agent = Agent(provider=provider, tools=[], session=session, config=AgentConfig())

    events = []
    async for ev in agent._check_compaction(StopReason.STOP, "sys", None):
        events.append(ev)

    assert any(isinstance(ev, CompactionEndEvent) and not ev.aborted for ev in events)

    # Delegate received the configured auto prompt, not the built-in one.
    assert len(provider.calls) >= 1
    assert _last_user_text(provider.calls[0]) == CUSTOM_PROMPT

    # Agent received the configured continue message after the compaction entry.
    compaction_idx = next(
        i for i, e in enumerate(session.active_entries) if isinstance(e, CompactionEntry)
    )
    after = session.active_entries[compaction_idx + 1 :]
    continue_msgs = [
        e.message
        for e in after
        if isinstance(e, MessageEntry) and isinstance(e.message, UserMessage)
    ]
    assert any(str(m.content) == CUSTOM_CONTINUE for m in continue_msgs)


@pytest.mark.asyncio
async def test_auto_compaction_defaults_when_prompts_unset(monkeypatch):
    reset_config()
    _set_compaction_prompts(monkeypatch)  # all empty

    session = _make_session_with_usage(input_tokens=250_000)
    provider = _RecordingProvider(scenario="simple_text")
    agent = Agent(provider=provider, tools=[], session=session, config=AgentConfig())

    async for _ in agent._check_compaction(StopReason.STOP, "sys", None):
        pass

    assert _last_user_text(provider.calls[0]) == SUMMARIZATION_PROMPT

    last_msg = [e for e in session.active_entries if isinstance(e, MessageEntry)][-1].message
    assert isinstance(last_msg, UserMessage)
    assert str(last_msg.content) == _DEFAULT_CONTINUE_PROMPT


@pytest.mark.asyncio
async def test_auto_compaction_whitespace_continue_prompt_falls_back(monkeypatch):
    reset_config()
    _set_compaction_prompts(monkeypatch, continue_prompt="   \n")

    session = _make_session_with_usage(input_tokens=250_000)
    provider = MockProvider(scenario="simple_text")
    agent = Agent(provider=provider, tools=[], session=session, config=AgentConfig())

    async for _ in agent._check_compaction(StopReason.STOP, "sys", None):
        pass

    last_msg = [e for e in session.active_entries if isinstance(e, MessageEntry)][-1].message
    assert isinstance(last_msg, UserMessage)
    assert str(last_msg.content) == _DEFAULT_CONTINUE_PROMPT


@pytest.mark.asyncio
async def test_pause_mode_does_not_inject_continue_prompt(monkeypatch):
    reset_config()
    cfg = get_config()
    monkeypatch.setattr(cfg.compaction, "on_overflow", "pause")
    _set_compaction_prompts(monkeypatch, continue_prompt=CUSTOM_CONTINUE)

    session = _make_session_with_usage(input_tokens=250_000)
    provider = MockProvider(scenario="simple_text")
    agent = Agent(provider=provider, tools=[], session=session, config=AgentConfig())

    async for _ in agent._check_compaction(StopReason.STOP, "sys", None):
        pass

    user_msgs = [
        e.message
        for e in session.active_entries
        if isinstance(e, MessageEntry) and isinstance(e.message, UserMessage)
    ]
    # Only the original "hi" message; no continue injection in pause mode.
    assert not any(CUSTOM_CONTINUE in str(m.content) for m in user_msgs)


# ---------------------------------------------------------------------------
# Manual compaction (/compact → ConversationRuntime.compact_now)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_compact_now_sends_manual_prompt(monkeypatch, tmp_path):
    reset_config()
    _set_compaction_prompts(monkeypatch, manual=CUSTOM_PROMPT)

    from kon.runtime import ConversationRuntime

    runtime = ConversationRuntime(
        cwd=str(tmp_path),
        model="gpt-5.5",
        model_provider="openai-codex",
        api_key="test-key",
        base_url=None,
        thinking_level="high",
        tools=[],
    )
    provider = _RecordingProvider(scenario="simple_text")
    runtime.provider = provider
    runtime.session = Session.in_memory()
    runtime.agent = Agent(
        provider=provider, tools=[], session=runtime.session, config=AgentConfig()
    )

    await runtime.compact_now()

    assert len(provider.calls) == 1
    assert _last_user_text(provider.calls[0]) == CUSTOM_PROMPT


@pytest.mark.asyncio
async def test_compact_now_uses_auto_prompt_only_for_overflow(monkeypatch, tmp_path):
    """manual and auto prompts are independent: /compact ignores auto_prompt."""
    reset_config()
    _set_compaction_prompts(monkeypatch, auto_prompt=CUSTOM_PROMPT)

    from kon.runtime import ConversationRuntime

    runtime = ConversationRuntime(
        cwd=str(tmp_path),
        model="gpt-5.5",
        model_provider="openai-codex",
        api_key="test-key",
        base_url=None,
        thinking_level="high",
        tools=[],
    )
    provider = _RecordingProvider(scenario="simple_text")
    runtime.provider = provider
    runtime.session = Session.in_memory()
    runtime.agent = Agent(
        provider=provider, tools=[], session=runtime.session, config=AgentConfig()
    )

    await runtime.compact_now()

    assert _last_user_text(provider.calls[0]) == SUMMARIZATION_PROMPT


# ---------------------------------------------------------------------------
# Config schema
# ---------------------------------------------------------------------------


def test_compaction_prompt_fields_default_empty():
    reset_config()
    cfg = get_config()
    assert cfg.compaction.manual_summary_prompt == ""
    assert cfg.compaction.auto_summary_prompt == ""
    assert cfg.compaction.continue_prompt == ""


def test_config_schema_parses_prompt_overrides():
    from kon import Config

    config = Config(
        {
            "llm": {
                "default_provider": "openai",
                "default_model": "gpt-5.5",
                "default_thinking_level": "low",
                "system_prompt": {"content": "x"},
            },
            "compaction": {
                "manual_summary_prompt": "manual prose",
                "auto_summary_prompt": "auto prose",
                "continue_prompt": "continue prose",
            },
        }
    )
    assert config.compaction.manual_summary_prompt == "manual prose"
    assert config.compaction.auto_summary_prompt == "auto prose"
    assert config.compaction.continue_prompt == "continue prose"
