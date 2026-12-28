"""Tests for the pre-compaction warning feature.

When usage crosses ``compaction.warning_threshold_percent`` (but is not yet
over the overflow threshold), the loop emits a ``CompactionWarningEvent`` and
injects a configurable prompt as a user message — giving the agent one full
turn to flush state to an external memory system before raw turns are
summarised away.
"""

from __future__ import annotations

import pytest

from kon import get_config, reset_config
from kon.core.compaction import is_overflow
from kon.core.types import AssistantMessage, StopReason, TextContent, Usage, UserMessage
from kon.events import CompactionEndEvent, CompactionWarningEvent
from kon.llm.providers.mock import MockProvider
from kon.loop import Agent, AgentConfig
from kon.session import Session


@pytest.fixture(autouse=True)
def _no_system_md(monkeypatch):
    """Pin the config fallback chain (see test_compaction_prompts.py)."""
    import kon.context.system as system_mod

    monkeypatch.setattr(system_mod, "find_system_sections", lambda cwd=None: {})


def _make_session_with_usage(input_tokens: int) -> Session:
    """Build an in-memory session whose latest assistant entry has the given usage."""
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


def _set_warning_config(monkeypatch, threshold: float, prompt: str = "") -> None:
    cfg = get_config()
    monkeypatch.setattr(cfg.compaction, "warning_threshold_percent", threshold)
    monkeypatch.setattr(cfg.compaction, "warning_prompt", prompt)


@pytest.mark.asyncio
async def test_warning_fires_below_overflow_threshold(monkeypatch):
    """At 80%+ usage with threshold=80 and overflow not yet hit, warning fires."""
    reset_config()
    _set_warning_config(monkeypatch, threshold=80.0)

    # context_window=200000, buffer=20000, max_output=8192
    # usable = 200000 - min(20000, 8192) = 191808
    # 80% of usable ≈ 153446
    # overflow threshold = 191808
    session = _make_session_with_usage(input_tokens=160_000)  # ~83% — over warn, under overflow
    assert not is_overflow(
        session.active_entries[-1].message.usage,  # type: ignore[attr-defined]
        200000,
        8192,
        20000,
    )

    provider = MockProvider()
    agent = Agent(provider=provider, tools=[], session=session, config=AgentConfig())

    events = []
    async for ev in agent._check_compaction(StopReason.STOP, "sys", None):
        events.append(ev)

    assert len(events) == 1
    assert isinstance(events[0], CompactionWarningEvent)
    assert events[0].usage_percent >= 80.0
    # The warning prompt was appended as a user message
    from kon.session import MessageEntry

    assert any(
        isinstance(e, MessageEntry)
        and isinstance(e.message, UserMessage)
        and "compaction will run soon" in str(e.message.content)
        for e in session.active_entries
    )


@pytest.mark.asyncio
async def test_warning_does_not_fire_when_threshold_zero(monkeypatch):
    """threshold=0 (default) means warnings are disabled."""
    reset_config()
    _set_warning_config(monkeypatch, threshold=0.0)

    session = _make_session_with_usage(input_tokens=190_000)  # near overflow
    provider = MockProvider()
    agent = Agent(provider=provider, tools=[], session=session, config=AgentConfig())

    events = []
    async for ev in agent._check_compaction(StopReason.STOP, "sys", None):
        events.append(ev)

    # Either no events, or only compaction events — never a warning
    assert not any(isinstance(e, CompactionWarningEvent) for e in events)


@pytest.mark.asyncio
async def test_warning_fires_only_once_per_cycle(monkeypatch):
    """Once the warning has fired, subsequent checks don't re-fire it."""
    reset_config()
    _set_warning_config(monkeypatch, threshold=80.0)

    session = _make_session_with_usage(input_tokens=160_000)
    provider = MockProvider()
    agent = Agent(provider=provider, tools=[], session=session, config=AgentConfig())

    # First check: warning fires
    events1 = []
    async for ev in agent._check_compaction(StopReason.STOP, "sys", None):
        events1.append(ev)
    assert any(isinstance(e, CompactionWarningEvent) for e in events1)

    # Second check (same conditions): warning does NOT fire again
    events2 = []
    async for ev in agent._check_compaction(StopReason.STOP, "sys", None):
        events2.append(ev)
    assert not any(isinstance(e, CompactionWarningEvent) for e in events2)


@pytest.mark.asyncio
async def test_warning_resets_after_compaction(monkeypatch):
    """After a real compaction, the warning cycle resets."""
    reset_config()
    _set_warning_config(monkeypatch, threshold=80.0)

    session = _make_session_with_usage(input_tokens=160_000)
    provider = MockProvider()
    agent = Agent(provider=provider, tools=[], session=session, config=AgentConfig())

    # First call: warning fires
    events1 = [e async for e in agent._check_compaction(StopReason.STOP, "sys", None)]
    assert any(isinstance(e, CompactionWarningEvent) for e in events1)

    # Manually trigger compaction by simulating usage above overflow
    session.append_message(
        AssistantMessage(
            content=[TextContent(text="more")],
            stop_reason=StopReason.STOP,
            usage=Usage(input_tokens=200_000, output_tokens=100),  # > 191808 overflow
        )
    )

    # Need to make the mock provider return a summary. MockProvider already
    # produces a response; rely on its default behaviour.
    events2 = [e async for e in agent._check_compaction(StopReason.STOP, "sys", None)]
    # Should be a CompactionStart + CompactionEnd, no warning
    assert any(isinstance(e, CompactionEndEvent) and not e.aborted for e in events2)
    assert not any(isinstance(e, CompactionWarningEvent) for e in events2)

    # Flag should now be reset; next call at warning-level usage would warn again.
    # Drop usage back below overflow by appending a smaller assistant message.
    session.append_message(
        AssistantMessage(
            content=[TextContent(text="post-compact")],
            stop_reason=StopReason.STOP,
            usage=Usage(input_tokens=160_000, output_tokens=100),
        )
    )
    events3 = [e async for e in agent._check_compaction(StopReason.STOP, "sys", None)]
    assert any(isinstance(e, CompactionWarningEvent) for e in events3)


@pytest.mark.asyncio
async def test_custom_warning_prompt_used(monkeypatch):
    """When warning_prompt is set in config, that text is injected verbatim."""
    reset_config()
    _set_warning_config(
        monkeypatch,
        threshold=80.0,
        prompt="Flush your TODOs to my-mem-cli now. Compaction imminent.",
    )

    session = _make_session_with_usage(input_tokens=160_000)
    provider = MockProvider()
    agent = Agent(provider=provider, tools=[], session=session, config=AgentConfig())

    events = [e async for e in agent._check_compaction(StopReason.STOP, "sys", None)]
    assert any(isinstance(e, CompactionWarningEvent) for e in events)

    injected = [
        e
        for e in session.active_entries
        if isinstance(getattr(e, "message", None), UserMessage)
        and "my-mem-cli" in str(e.message.content)  # type: ignore[attr-defined]
    ]
    assert len(injected) >= 1


@pytest.mark.asyncio
async def test_warning_skipped_on_error_stop_reason(monkeypatch):
    """No warning when the previous turn errored."""
    reset_config()
    _set_warning_config(monkeypatch, threshold=80.0)

    session = _make_session_with_usage(input_tokens=160_000)
    provider = MockProvider()
    agent = Agent(provider=provider, tools=[], session=session, config=AgentConfig())

    events = [e async for e in agent._check_compaction(StopReason.ERROR, "sys", None)]
    assert events == []


def test_compaction_config_warning_threshold_validation():
    """Pydantic rejects out-of-range thresholds."""
    from pydantic import ValidationError

    from kon.config import CompactionConfig

    with pytest.raises(ValidationError):
        CompactionConfig(warning_threshold_percent=-1)
    with pytest.raises(ValidationError):
        CompactionConfig(warning_threshold_percent=101)


def test_compaction_config_defaults():
    cfg = get_config()
    assert cfg.compaction.warning_threshold_percent == 0.0
    assert cfg.compaction.warning_prompt == ""
