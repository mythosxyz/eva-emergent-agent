"""Tests for compaction delegate routing and chunked-summary fallback."""

from __future__ import annotations

import pytest

from kon import get_config, reset_config
from kon.core.compaction import build_summary, estimate_tokens
from kon.core.types import TextContent, UserMessage
from kon.llm.providers.mock import MockProvider


def _set_delegate_config(
    monkeypatch, *, model="deepseek-flash", provider="deepseek", base_url="", api_key=""
):
    cfg = get_config()
    monkeypatch.setattr(cfg.compaction, "model", model)
    monkeypatch.setattr(cfg.compaction, "provider", provider)
    monkeypatch.setattr(cfg.compaction, "base_url", base_url)
    monkeypatch.setattr(cfg.compaction, "api_key", api_key)


def _set_token_cap(monkeypatch, cap: int) -> None:
    cfg = get_config()
    monkeypatch.setattr(cfg.compaction, "summary_input_token_cap", cap)


def test_estimate_tokens_basic():
    msgs = [UserMessage(content="hello world")]  # 11 chars / 4 = ~2 tokens
    assert estimate_tokens(msgs) == 2


def test_estimate_tokens_handles_textcontent_list():
    msgs = [
        UserMessage(content=[TextContent(text="aaaaaaaa"), TextContent(text="bbbbbbbb")])
    ]  # 16 chars / 4 = 4 tokens
    assert estimate_tokens(msgs) == 4


@pytest.mark.asyncio
async def test_build_summary_single_call_when_under_cap(monkeypatch):
    """When input fits under cap, build_summary does one generate_summary call."""
    reset_config()
    _set_token_cap(monkeypatch, 100_000)  # generous

    provider = MockProvider()
    messages = [UserMessage(content="short convo")]

    call_count = 0
    original_stream = provider.stream

    async def _counting_stream(*a, **kw):
        nonlocal call_count
        call_count += 1
        return await original_stream(*a, **kw)

    provider.stream = _counting_stream  # type: ignore[assignment]

    outcome = await build_summary(messages, provider, token_cap=100_000)
    assert isinstance(outcome.text, str) and outcome.text
    assert outcome.approach == "single"
    assert call_count == 1


@pytest.mark.asyncio
async def test_build_summary_chunked_when_over_cap(monkeypatch):
    """When input exceeds cap, build_summary does multiple generate_summary calls."""
    reset_config()
    _set_token_cap(monkeypatch, 5)  # tiny — forces chunking for any real input

    provider = MockProvider()
    # Build a big input: 200 messages of ~40 chars each = 8000 chars / 4 = 2000 tokens
    messages = [UserMessage(content="x" * 40) for _ in range(200)]

    call_count = 0
    original_stream = provider.stream

    async def _counting_stream(*a, **kw):
        nonlocal call_count
        call_count += 1
        return await original_stream(*a, **kw)

    provider.stream = _counting_stream  # type: ignore[assignment]

    outcome = await build_summary(messages, provider, token_cap=5)
    assert isinstance(outcome.text, str) and outcome.text
    assert outcome.approach == "chunked"
    # Must have done multiple calls: chunk summaries + final reduction
    assert call_count >= 2


@pytest.mark.asyncio
async def test_build_summary_zero_cap_skips_chunking(monkeypatch):
    """token_cap=0 means single-call always, even for large inputs."""
    reset_config()
    _set_token_cap(monkeypatch, 0)

    provider = MockProvider()
    messages = [UserMessage(content="x" * 10000) for _ in range(20)]

    call_count = 0
    original_stream = provider.stream

    async def _counting_stream(*a, **kw):
        nonlocal call_count
        call_count += 1
        return await original_stream(*a, **kw)

    provider.stream = _counting_stream  # type: ignore[assignment]

    outcome = await build_summary(messages, provider, token_cap=0)
    assert isinstance(outcome.text, str) and outcome.text
    assert call_count == 1  # single call despite large input


# -----------------------------------------------------------------------
# Delegate provider build on ConversationRuntime
# -----------------------------------------------------------------------


def test_get_compaction_provider_returns_none_when_model_empty(monkeypatch):
    """No delegate configured → None (callers fall back to main provider)."""
    reset_config()
    cfg = get_config()
    monkeypatch.setattr(cfg.compaction, "model", "")

    from kon.runtime import ConversationRuntime

    runtime = ConversationRuntime(
        cwd="/tmp",
        model="gpt-5.5",
        model_provider="openai-codex",
        api_key="sk-test",
        base_url=None,
        thinking_level="low",
        tools=[],
    )

    assert runtime.get_compaction_provider() is None
    # Subsequent calls are cached
    assert runtime._compaction_provider_built is True
    assert runtime.get_compaction_provider() is None


def test_get_compaction_provider_builds_for_known_model(monkeypatch):
    """Configure a known delegate model → provider is built and cached."""
    reset_config()
    _set_delegate_config(monkeypatch, model="deepseek-flash", provider="deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")

    from kon.runtime import ConversationRuntime

    runtime = ConversationRuntime(
        cwd="/tmp",
        model="gpt-5.5",
        model_provider="openai-codex",
        api_key="sk-main",
        base_url=None,
        thinking_level="low",
        tools=[],
    )

    delegate = runtime.get_compaction_provider()
    assert delegate is not None
    assert delegate.config.model == "deepseek-flash"
    # Cached: second call doesn't rebuild
    runtime._compaction_provider_built = True
    again = runtime.get_compaction_provider()
    assert again is delegate


def test_get_compaction_provider_falls_back_on_build_error(monkeypatch):
    """If the delegate build fails, return None so main provider is used."""
    reset_config()
    _set_delegate_config(monkeypatch, model="totally-fake-model", provider="unknown-provider")

    from kon.runtime import ConversationRuntime

    runtime = ConversationRuntime(
        cwd="/tmp",
        model="gpt-5.5",
        model_provider="openai-codex",
        api_key="sk-test",
        base_url=None,
        thinking_level="low",
        tools=[],
    )

    # Build fails silently; main provider is the fallback
    assert runtime.get_compaction_provider() is None


# -----------------------------------------------------------------------
# Agent.compaction_provider plumbing
# -----------------------------------------------------------------------


def test_agent_carries_compaction_provider():
    """Agent constructed with a compaction_provider exposes it for later use."""
    from kon.loop import Agent, AgentConfig
    from kon.session import Session

    main = MockProvider()
    delegate = MockProvider()
    session = Session.in_memory()

    agent = Agent(
        provider=main,
        tools=[],
        session=session,
        config=AgentConfig(),
        compaction_provider=delegate,
    )
    assert agent._compaction_provider is delegate


def test_agent_without_compaction_provider_defaults_none():
    from kon.loop import Agent, AgentConfig
    from kon.session import Session

    main = MockProvider()
    session = Session.in_memory()

    agent = Agent(provider=main, tools=[], session=session, config=AgentConfig())
    assert agent._compaction_provider is None


# -----------------------------------------------------------------------
# Config validation
# -----------------------------------------------------------------------


def test_compaction_config_summary_input_token_cap_validation():
    from pydantic import ValidationError

    from kon.config import CompactionConfig

    with pytest.raises(ValidationError):
        CompactionConfig(summary_input_token_cap=-1)


def test_compaction_config_delegate_fields_default_empty():
    cfg = get_config()
    assert cfg.compaction.model == ""
    assert cfg.compaction.provider == ""
    assert cfg.compaction.base_url == ""
    assert cfg.compaction.api_key == ""
    assert cfg.compaction.summary_input_token_cap == 200_000
