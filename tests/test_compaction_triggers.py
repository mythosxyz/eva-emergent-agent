"""Compaction trigger scheduling — the cache-aware moments for in-window
tool/vision compaction.

Every redaction invalidates the provider's server-side prompt cache from
the first redacted entry on, so applying ``keep n`` on every tool call
re-pays the full input cost on every request. The ``[tool_compaction]`` /
``[vision]`` ``trigger`` setting reschedules the automatic compaction onto
cache-aware moments:

- ``trigger = "later"`` — redact during LATER pulses (agent and user idle,
  the cache already cold); nothing is rewritten during operation.
- ``trigger = "warning"`` — redact at the context warning threshold.

Independently of the scheduling, the warning threshold fires tool/vision
compaction automatically — and when that drops the fill back below the
threshold, the synthetic warning message is not sent at all.
"""

from __future__ import annotations

import time

import pytest

from kon import get_config, reset_config
from kon.core.tool_compaction import IMAGE_TOKEN_ESTIMATE, estimate_redaction_tokens
from kon.core.types import (
    AssistantMessage,
    ImageContent,
    StopReason,
    TextContent,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from kon.events import CompactionWarningEvent, ToolCompactedEvent, VisionCompactedEvent
from kon.llm.providers.mock import MockProvider
from kon.loop import Agent, AgentConfig
from kon.runtime import ConversationRuntime
from kon.session import Session
from kon.ui.later import LaterMixin


def _configure(
    monkeypatch: pytest.MonkeyPatch,
    *,
    tool_trigger: str = "request",
    vision_trigger: str = "request",
    max_chars: int = 10_000,
    max_images: int = 5,
    warning_threshold: float = 80.0,
) -> None:
    cfg = get_config()
    monkeypatch.setattr(cfg.tool_compaction, "trigger", tool_trigger)
    monkeypatch.setattr(cfg.tool_compaction, "max_chars", max_chars)
    monkeypatch.setattr(cfg.tool_compaction, "keep_last", 1)
    monkeypatch.setattr(cfg.tool_compaction, "min_chars", 500)
    monkeypatch.setattr(cfg.vision, "trigger", vision_trigger)
    monkeypatch.setattr(cfg.vision, "max_images", max_images)
    monkeypatch.setattr(cfg.vision, "keep_last", 1)
    monkeypatch.setattr(cfg.compaction, "warning_threshold_percent", warning_threshold)
    monkeypatch.setattr(cfg.compaction, "warning_prompt", "")


def _heavy_session(*, turns: int = 4, size: int = 5000, images: int = 0) -> Session:
    """A session with `turns` heavy tool results (plus optional images)."""
    session = Session.in_memory()
    session.append_message(UserMessage(content="go"))
    for i in range(turns):
        content: list[TextContent | ImageContent] = [TextContent(text="x" * size)]
        for j in range(images):
            content.append(
                ImageContent(data="aGVsbG8=", mime_type="image/png", display_name=f"im{i}-{j}")
            )
        session.append_message(
            ToolResultMessage(
                tool_call_id=f"tc-{i}", tool_name="bash", content=content, ui_summary="ran"
            )
        )
        session.append_message(
            AssistantMessage(
                content=[TextContent(text=f"done {i}")],
                stop_reason=StopReason.STOP,
                usage=Usage(input_tokens=100, output_tokens=20),
            )
        )
    return session


def _agent(session: Session) -> Agent:
    return Agent(
        provider=MockProvider(),
        tools=[],
        session=session,
        config=AgentConfig(context_window=200_000, max_output_tokens=8192),
    )


# =====================================================================
# Pre-request trigger gating
# =====================================================================


def test_request_trigger_fires_pre_request(monkeypatch):
    reset_config()
    _configure(monkeypatch, tool_trigger="request", max_chars=10_000)
    session = _heavy_session(turns=4, size=5000)  # 20K live chars > limit
    agent = _agent(session)

    event = agent._check_tool_compaction()
    assert event is not None and event.reason == "auto"
    assert event.redacted == 3  # keep_last=1


def test_later_trigger_skips_pre_request(monkeypatch):
    reset_config()
    _configure(monkeypatch, tool_trigger="later", max_chars=10_000)
    session = _heavy_session(turns=4, size=5000)
    agent = _agent(session)

    assert agent._check_tool_compaction() is None


def test_warning_trigger_skips_pre_request(monkeypatch):
    reset_config()
    _configure(monkeypatch, tool_trigger="warning", max_chars=10_000)
    session = _heavy_session(turns=4, size=5000)
    agent = _agent(session)

    assert agent._check_tool_compaction() is None


def test_vision_trigger_gates_pre_request_check(monkeypatch):
    reset_config()
    _configure(monkeypatch, vision_trigger="later", max_images=2)
    session = _heavy_session(turns=4, size=100, images=2)  # 8 images > 2
    agent = _agent(session)

    assert agent._check_vision_compaction() is None

    # Same session, request mode: fires.
    _configure(monkeypatch, vision_trigger="request", max_images=2)
    event = agent._check_vision_compaction()
    assert event is not None and event.reason == "auto"


def test_disabled_compaction_never_fires_regardless_of_trigger(monkeypatch):
    reset_config()
    _configure(monkeypatch, tool_trigger="later", max_chars=0)
    session = _heavy_session(turns=4, size=5000)
    agent = _agent(session)

    assert agent._check_tool_compaction() is None


# =====================================================================
# Automatic trigger at the warning + suppression
# =====================================================================


def _near_warning_session(fat_chars: int) -> Session:
    """Session whose latest usage sits just over the 80% warning line.

    The fat tool result is the *second-to-last* tool turn so a
    ``keep_last = 1`` compaction actually has something to redact.
    """
    session = Session.in_memory()
    session.append_message(UserMessage(content="hi"))
    if fat_chars:
        session.append_message(
            ToolResultMessage(
                tool_call_id="tc-fat",
                tool_name="bash",
                content=[TextContent(text="z" * fat_chars)],
            )
        )
        session.append_message(
            AssistantMessage(
                content=[TextContent(text="ok")],
                stop_reason=StopReason.STOP,
                usage=Usage(input_tokens=100, output_tokens=20),
            )
        )
    session.append_message(
        ToolResultMessage(
            tool_call_id="tc-tail",
            tool_name="read",
            content=[TextContent(text="t" * 1000)],  # ≥ min_chars: occupies keep_last
        )
    )
    session.append_message(
        AssistantMessage(
            content=[TextContent(text="hello")],
            stop_reason=StopReason.STOP,
            # usable = 200000 - min(20000, 8192) = 191808; 80% ≈ 153446
            usage=Usage(input_tokens=160_000, output_tokens=100),
        )
    )
    return session


@pytest.mark.asyncio
async def test_warning_trigger_compacts_and_suppresses_warning(monkeypatch):
    """Compaction at the 80% warning frees enough → no synthetic warning."""
    reset_config()
    _configure(monkeypatch, tool_trigger="later", max_chars=10_000)
    # The fat tool result (~400K chars ≈ 100K tokens) covers the gap easily.
    session = _near_warning_session(fat_chars=400_000)
    agent = _agent(session)

    events = [e async for e in agent._check_compaction(StopReason.STOP, "sys", None)]

    tool_events = [e for e in events if isinstance(e, ToolCompactedEvent)]
    assert len(tool_events) == 1
    assert tool_events[0].reason == "warning"
    assert tool_events[0].redacted == 1
    assert not any(isinstance(e, CompactionWarningEvent) for e in events)
    # The synthetic warning user message was NOT injected.
    from kon.session import MessageEntry

    assert not any(
        isinstance(e, MessageEntry)
        and isinstance(e.message, UserMessage)
        and "compaction" in str(e.message.content).lower()
        and "soon" in str(e.message.content).lower()
        for e in session.active_entries
    )
    # And the LLM view actually shrank.
    view_text = "".join(
        p.text
        for m in session.messages
        if isinstance(m, ToolResultMessage)
        for p in m.content
        if isinstance(p, TextContent)
    )
    assert "REDACTED" in view_text
    assert "z" * 1000 not in view_text


@pytest.mark.asyncio
async def test_warning_still_sent_when_fill_does_not_drop_enough(monkeypatch):
    reset_config()
    _configure(monkeypatch, tool_trigger="later", max_chars=10_000)
    # ~2.5K tokens of redactable text — nowhere near the 80%→gap.
    session = _near_warning_session(fat_chars=10_000)
    agent = _agent(session)

    events = [e async for e in agent._check_compaction(StopReason.STOP, "sys", None)]

    assert any(isinstance(e, ToolCompactedEvent) and e.reason == "warning" for e in events)
    warnings = [e for e in events if isinstance(e, CompactionWarningEvent)]
    assert len(warnings) == 1
    assert warnings[0].usage_percent >= 80.0


@pytest.mark.asyncio
async def test_warning_untouched_when_compactions_disabled(monkeypatch):
    reset_config()
    _configure(monkeypatch, tool_trigger="later", max_chars=0, max_images=0)
    session = _near_warning_session(fat_chars=400_000)
    agent = _agent(session)

    events = [e async for e in agent._check_compaction(StopReason.STOP, "sys", None)]

    assert not any(isinstance(e, (ToolCompactedEvent, VisionCompactedEvent)) for e in events)
    assert any(isinstance(e, CompactionWarningEvent) for e in events)


@pytest.mark.asyncio
async def test_warning_trigger_fires_for_vision_too(monkeypatch):
    reset_config()
    _configure(monkeypatch, tool_trigger="later", max_chars=0, vision_trigger="later")
    session = _near_warning_session(fat_chars=0)
    for i in range(6):
        session.append_message(
            ToolResultMessage(
                tool_call_id=f"tc-img-{i}",
                tool_name="read",
                content=[
                    TextContent(text="desc"),
                    ImageContent(data="aGVsbG8=", mime_type="image/png", display_name=f"i{i}"),
                ],
            )
        )

    agent = _agent(session)
    events = [e async for e in agent._check_compaction(StopReason.STOP, "sys", None)]

    vision_events = [e for e in events if isinstance(e, VisionCompactedEvent)]
    assert len(vision_events) == 1
    assert vision_events[0].reason == "warning"
    assert vision_events[0].redacted == 5  # keep_last=1
    # 5 images ≈ 8,000 estimated tokens — just over the ~6,650-token gap
    # between the 83% fill and the 80% line, so the warning is suppressed.
    assert not any(isinstance(e, CompactionWarningEvent) for e in events)


@pytest.mark.asyncio
async def test_suppressed_warning_can_refire_after_growth(monkeypatch):
    """After suppression the cycle flag stays clear: later warnings may fire."""
    reset_config()
    _configure(monkeypatch, tool_trigger="later", max_chars=10_000)
    session = _near_warning_session(fat_chars=400_000)
    agent = _agent(session)

    first = [e async for e in agent._check_compaction(StopReason.STOP, "sys", None)]
    assert any(isinstance(e, ToolCompactedEvent) for e in first)

    # Context grew past the threshold again; nothing is left to redact
    # (min_chars results already redacted, keep_last protected): the
    # synthetic warning must now be delivered.
    session.append_message(
        AssistantMessage(
            content=[TextContent(text="grew")],
            stop_reason=StopReason.STOP,
            usage=Usage(input_tokens=170_000, output_tokens=100),
        )
    )
    second = [e async for e in agent._check_compaction(StopReason.STOP, "sys", None)]
    assert not any(isinstance(e, ToolCompactedEvent) for e in second)
    assert any(isinstance(e, CompactionWarningEvent) for e in second)


@pytest.mark.asyncio
async def test_warning_trigger_reports_savings_to_callback(monkeypatch):
    reset_config()
    _configure(monkeypatch, tool_trigger="later", max_chars=10_000)
    session = _near_warning_session(fat_chars=400_000)
    savings: list[int] = []
    agent = Agent(
        provider=MockProvider(),
        tools=[],
        session=session,
        config=AgentConfig(context_window=200_000, max_output_tokens=8192),
        on_redaction_savings=savings.append,
    )

    [e async for e in agent._check_compaction(StopReason.STOP, "sys", None)]

    assert savings and savings[0] >= 400_000 // 4


# =====================================================================
# Token estimates
# =====================================================================


def test_estimate_redaction_tokens():
    assert estimate_redaction_tokens(400_000, 0) == 100_000
    assert estimate_redaction_tokens(0, 5) == 5 * IMAGE_TOKEN_ESTIMATE
    assert estimate_redaction_tokens(8, 0) == 2


# =====================================================================
# Runtime: idle-time (LATER) compaction + fill estimate adjustment
# =====================================================================


def _runtime() -> ConversationRuntime:
    return ConversationRuntime(
        cwd=".",
        model="some-model",
        model_provider=None,
        api_key=None,
        base_url=None,
        thinking_level="low",
        tools=[],
    )


def test_run_later_compactions_respects_trigger(monkeypatch):
    reset_config()
    _configure(monkeypatch, tool_trigger="later", vision_trigger="request", max_chars=10_000)
    runtime = _runtime()
    session = _heavy_session(turns=4, size=5000, images=2)
    runtime.session = session

    tool_result, vision_result = runtime.run_later_compactions()

    assert tool_result is not None and tool_result.fired
    assert tool_result.redacted == 3
    # vision trigger is "request": not the pulse's business
    assert vision_result is None


def test_run_later_compactions_noop_when_scheduled_elsewhere(monkeypatch):
    reset_config()
    _configure(monkeypatch, tool_trigger="warning", vision_trigger="later", max_images=0)
    runtime = _runtime()
    runtime.session = _heavy_session(turns=4, size=5000)

    tool_result, vision_result = runtime.run_later_compactions()

    assert tool_result is None
    assert vision_result is None


def test_runtime_subtracts_saved_tokens_until_next_measurement(monkeypatch):
    reset_config()
    runtime = _runtime()
    session = Session.in_memory()
    session.append_message(UserMessage(content="hi"))
    session.append_message(
        AssistantMessage(
            content=[TextContent(text="a")],
            stop_reason=StopReason.STOP,
            usage=Usage(input_tokens=160_000, output_tokens=100),
        )
    )
    runtime.session = session

    assert runtime.latest_assistant_usage_tokens() == 160_100

    runtime._note_redaction_savings(50_000)
    assert runtime.latest_assistant_usage_tokens() == 110_100

    # A newer measurement already reflects the smaller window — the stale
    # savings must not be subtracted again.
    session.append_message(
        AssistantMessage(
            content=[TextContent(text="b")],
            stop_reason=StopReason.STOP,
            usage=Usage(input_tokens=110_000, output_tokens=100),
        )
    )
    assert runtime.latest_assistant_usage_tokens() == 110_100


def test_runtime_savings_accumulate_per_usage_entry():
    reset_config()
    runtime = _runtime()
    session = Session.in_memory()
    session.append_message(UserMessage(content="hi"))
    session.append_message(
        AssistantMessage(
            content=[TextContent(text="a")],
            stop_reason=StopReason.STOP,
            usage=Usage(input_tokens=10_000),
        )
    )
    runtime.session = session

    runtime._note_redaction_savings(1_000)
    runtime._note_redaction_savings(2_000)
    assert runtime.latest_assistant_usage_tokens() == 7_000


# =====================================================================
# LATER pulse integration
# =====================================================================


class _FakeChat:
    def __init__(self) -> None:
        self.user_messages: list[str] = []
        self.info_messages: list[str] = []

    def add_user_message(self, content, **kw):
        self.user_messages.append(content)

    def add_info_message(self, message, error=False, warning=False):
        self.info_messages.append(message)


class _Awaitable:
    def __init__(self, value) -> None:
        self.value = value

    def __await__(self):
        if False:
            yield  # pragma: no cover
        return self.value


class _LaterHarness(LaterMixin):
    def __init__(self, cwd: str, runtime) -> None:
        self._is_running = False
        self._compacting = False
        self._cwd = cwd
        self._later_timer = None
        self._later_last_activity = time.monotonic() - 10_000.0
        self._later_resolved: set[str] = set()
        self._later_pulses_fired = 0
        self._runtime = runtime
        self.chat = _FakeChat()
        self.injected_prompts: list[str] = []
        self.workers: list = []

    def query_one(self, selector, widget_type=None):
        return self.chat

    def run_worker(self, coro, exclusive=False):
        self.workers.append(coro)

    def _run_agent(self, prompt):
        self.injected_prompts.append(prompt)
        return _Awaitable(prompt)

    def _select_later_jobs(self, jobs):
        return [], False

    def _build_later_prompt(self, count, selected, skipped_for_fill, elapsed_seconds):
        return f"{count} new messages\n"

    def _announce_later_budget_spent(self, max_laters):
        pass

    def _dispatch_agent_job(self, job):
        pass


def _later_config(monkeypatch, **later_overrides) -> None:
    cfg = get_config()
    defaults = {
        "enabled": True,
        "idle_timeout_minutes": 30.0,
        "max_later_crons": 10,
        "skip_later_crons": 70.0,
        "max_laters": 0,
    }
    defaults.update(later_overrides)
    for key, value in defaults.items():
        monkeypatch.setattr(cfg.later, key, value)


@pytest.mark.asyncio
async def test_later_pulse_compacts_before_pulse(monkeypatch, tmp_path):
    reset_config()
    _configure(monkeypatch, tool_trigger="later", max_chars=10_000)
    _later_config(monkeypatch)
    from kon.context import store_message

    store_message(str(tmp_path), "msg one")

    runtime = _runtime()
    runtime.session = _heavy_session(turns=4, size=5000)
    h = _LaterHarness(str(tmp_path), runtime)

    h._poll_later()
    assert len(h.workers) == 1  # one worker: compaction + pulse serialized
    await h.workers[0]

    # Compaction ran (view shrank) and the pulse delivered afterwards.
    view_chars = sum(
        len(p.text)
        for m in runtime.session.messages
        if isinstance(m, ToolResultMessage)
        for p in m.content
        if isinstance(p, TextContent)
    )
    assert view_chars < 4 * 5000
    assert len(h.injected_prompts) == 1
    assert any("tool compaction" in m for m in h.chat.info_messages)


@pytest.mark.asyncio
async def test_later_compaction_runs_even_when_pulse_gated_off(monkeypatch, tmp_path):
    reset_config()
    _configure(monkeypatch, tool_trigger="later", max_chars=10_000)
    _later_config(monkeypatch)
    # Empty inbox, no LATER crons → the pulse is content-gated off, but the
    # idle compaction still runs.
    runtime = _runtime()
    runtime.session = _heavy_session(turns=4, size=5000)
    h = _LaterHarness(str(tmp_path), runtime)

    h._poll_later()
    assert len(h.workers) == 1
    await h.workers[0]

    assert any("tool compaction" in m for m in h.chat.info_messages)
    assert h.injected_prompts == []
    assert h._later_pulses_fired == 0  # gated pulse spends no budget


@pytest.mark.asyncio
async def test_later_pulse_direct_delivery_when_no_later_trigger(monkeypatch, tmp_path):
    reset_config()
    _configure(monkeypatch, tool_trigger="request", max_chars=10_000)
    _later_config(monkeypatch)
    from kon.context import store_message

    store_message(str(tmp_path), "msg one")
    runtime = _runtime()
    runtime.session = _heavy_session(turns=4, size=5000)
    h = _LaterHarness(str(tmp_path), runtime)

    h._poll_later()

    # Classic synchronous path: _run_agent is invoked synchronously (the
    # prompt is queued before any worker runs) and no compaction step ran.
    assert len(h.workers) == 1
    assert len(h.injected_prompts) == 1
    assert h.chat.info_messages == []


@pytest.mark.asyncio
async def test_later_compaction_noop_reports_nothing(monkeypatch, tmp_path):
    reset_config()
    _configure(monkeypatch, tool_trigger="later", max_chars=10_000)
    _later_config(monkeypatch)
    from kon.context import store_message

    store_message(str(tmp_path), "msg one")
    runtime = _runtime()
    runtime.session = _heavy_session(turns=1, size=1000)  # nothing to redact
    h = _LaterHarness(str(tmp_path), runtime)

    h._poll_later()
    await h.workers[0]

    assert h.chat.info_messages == []
    assert len(h.injected_prompts) == 1


# =====================================================================
# Config parsing
# =====================================================================


def test_trigger_config_defaults():
    reset_config()
    cfg = get_config()
    assert cfg.tool_compaction.trigger == "request"
    assert cfg.vision.trigger == "request"


def test_trigger_config_parses_from_toml():
    from kon import Config

    data = {
        "meta": {"config_version": 6},
        "llm": {
            "default_provider": "openai-codex",
            "default_model": "gpt-5.6-sol",
            "default_thinking_level": "low",
            "system_prompt": {"content": "x"},
        },
        "tool_compaction": {"trigger": "later"},
        "vision": {"trigger": "warning"},
    }
    cfg = Config(data)
    assert cfg.tool_compaction.trigger == "later"
    assert cfg.vision.trigger == "warning"


def test_trigger_config_rejects_unknown_value():
    from pydantic import ValidationError

    from kon import Config

    data = {
        "meta": {"config_version": 6},
        "llm": {
            "default_provider": "openai-codex",
            "default_model": "gpt-5.6-sol",
            "default_thinking_level": "low",
            "system_prompt": {"content": "x"},
        },
        "tool_compaction": {"trigger": "sometimes"},
    }
    with pytest.raises(ValidationError):
        Config(data)
