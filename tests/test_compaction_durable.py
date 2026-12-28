"""Durable compaction — the retry ladder, segment-bounded source, calibrated
sizing, stub fallback, and the emergency over-length recovery.

The deployed-agent failure mode this suite pins (a second machine audit
2026-11-26): the nightly compaction summarised the whole stitched shard
history (``all_messages``, crossing compaction boundaries), sized it with an
uncalibrated chars/4 estimate, clamped the output budget against the live
window's usage instead of the request itself, and — on the guaranteed
eventual 400 — aborted without retrying. Once the stitched history crossed
1M tokens, every compaction 400'd forever and the agent wedged above its
window. Durable semantics under test here:

- failure of one approach falls through to the next (single → chunked →
  fine chunked → deterministic stub); only user cancellation interrupts;
- the summarisation source is the post-boundary segment, with the previous
  briefing threaded through as text — request size bounded by one segment;
- estimates are calibrated against the provider's own usage report;
- the output budget is clamped against the estimated request size;
- a boundary ALWAYS lands (stub_fallback), so the window always shrinks;
- an over-length 400 on the main request compacts and retries the turn.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest

from kon import get_config, reset_config
from kon.core.compaction import (
    build_stub_summary,
    build_summary,
    calibration_ratio,
    summarise_request_estimate,
    summary_max_tokens,
)
from kon.core.types import (
    AssistantMessage,
    ImageContent,
    Message,
    StopReason,
    StreamError,
    StreamPart,
    TextContent,
    TextPart,
    ToolCall,
    ToolDefinition,
    ToolResultMessage,
    UserMessage,
)
from kon.events import CompactionEndEvent, CompactionStartEvent
from kon.llm.base import BaseProvider, LLMStream, ProviderConfig
from kon.loop import Agent, AgentConfig, is_overlength_error
from kon.session import CompactionEntry, Session

# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------


class ScriptedProvider(BaseProvider):
    """Streams canned text; records every request for assertions.

    ``fail_pred`` receives the request's total char count; when it returns
    True the stream emits a StreamError carrying ``fail_message`` (the
    over-length 400 shape) instead of text.
    """

    name = "scripted"

    def __init__(
        self,
        *,
        text: str = "SUMMARY",
        fail_pred: Any = None,
        fail_message: str = 'Error code: 400 - {"error": {"message": '
        '"This model configuration accepts at most 1048576 combined input and '
        "output tokens. However, your request has 1043871 input tokens and asks "
        'for 16384 output tokens (1060255 tokens total)."}}',
    ):
        super().__init__(ProviderConfig(model="scripted", max_tokens=16384))
        self.text = text
        self.fail_pred = fail_pred
        self.fail_message = fail_message
        self.requests: list[list[Message]] = []
        self.max_tokens_seen: list[int | None] = []

    async def _stream_impl(
        self,
        messages: list[Message],
        *,
        system_prompt: str | None = None,
        tools: list[ToolDefinition] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMStream:
        self.requests.append(list(messages))
        self.max_tokens_seen.append(max_tokens)

        async def iterator() -> AsyncIterator[StreamPart]:
            total_chars = 0
            for m in messages:
                content = getattr(m, "content", None)
                if isinstance(content, str):
                    total_chars += len(content)
                elif isinstance(content, list):
                    for item in content:
                        text = getattr(item, "text", None)
                        if isinstance(text, str):
                            total_chars += len(text)
            if self.fail_pred is not None and self.fail_pred(total_chars):
                yield StreamError(error=self.fail_message)
                return
            yield TextPart(text=self.text)

        stream = LLMStream()
        stream.set_iterator(iterator())
        return stream

    def should_retry_for_error(self, error: Exception) -> bool:
        return False


class AlwaysFailingProvider(ScriptedProvider):
    """Every request fails with the over-length 400 (dead delegate/main)."""

    def __init__(self, **kw: Any):
        super().__init__(fail_pred=lambda chars: True, **kw)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_config():
    reset_config()
    yield
    reset_config()


def _segment(*, big_messages: int = 3, size: int = 400) -> list[Message]:
    return [UserMessage(content=f"turn {i}: " + "x" * size) for i in range(big_messages)]


def _last_boundary(session: Session) -> CompactionEntry:
    """The newest compaction entry in the session (typed for pyright)."""
    boundaries = [e for e in session.active_entries if isinstance(e, CompactionEntry)]
    assert boundaries, "expected a compaction boundary"
    return boundaries[-1]


# ---------------------------------------------------------------------------
# summary_max_tokens — clamped against the REQUEST, not the window usage
# ---------------------------------------------------------------------------


def test_summary_max_tokens_clamps_against_request_size():
    # the deployment's exact arithmetic: 1,048,576 window - 1,043,871 input - 256
    # margin = 4,449 — the clamp against the REQUEST would have asked for
    # 4,449, not 16,384 (which is what produced the 400).
    assert summary_max_tokens(1_048_576, 1_043_871, 16384) == 4449
    # Request at/over the window: nothing may be asked for at all.
    assert summary_max_tokens(1_048_576, 1_048_576, 16384) == 0
    assert summary_max_tokens(1_048_576, 1_100_000, 16384) == 0
    # Room for output: the budget shrinks to the window remainder.
    assert summary_max_tokens(1_048_576, 500_000, 16384) == 16384
    assert summary_max_tokens(100_000, 90_000, 16384) == 100_000 - 90_000 - 256


def test_summary_max_tokens_unknown_window_uses_provider_default():
    assert summary_max_tokens(None, 500_000, 16384) is None


def test_overlength_error_matches_the_fleet_400_shapes():
    assert is_overlength_error(
        "Error code: 400 - This model configuration accepts at most 1048576 "
        "combined input and output tokens."
    )
    assert is_overlength_error("Request too large: input too long")
    assert is_overlength_error("maximum context length is 200000 tokens")
    assert is_overlength_error("prompt is too long: 250000 tokens > 200000")
    assert not is_overlength_error("Connection refused")
    assert not is_overlength_error("model returned 500")
    assert not is_overlength_error("")


# ---------------------------------------------------------------------------
# calibration — measure, don't guess
# ---------------------------------------------------------------------------


def test_calibration_ratio_bounds():
    # GLM-hot tokenizer: usage says 3x the chars/4 estimate.
    assert calibration_ratio(300_000, 100_000) == 3.0
    # Never below 1.0 (estimates stay conservative) ...
    assert calibration_ratio(50_000, 100_000) == 1.0
    # ... never above 4.0 (one weird report can't force chunking forever).
    assert calibration_ratio(1_000_000, 100_000) == 4.0
    assert calibration_ratio(0, 100_000) == 1.0
    assert calibration_ratio(100_000, 0) == 1.0


def test_summarise_request_estimate_applies_calibration():
    msgs = [UserMessage(content="a" * 4000)]  # 4000 chars -> 1000 tokens
    base = summarise_request_estimate(msgs, calibration=1.0)
    hot = summarise_request_estimate(msgs, calibration=3.0)
    assert (
        base
        == 1000
        + len(
            __import__(
                "kon.core.compaction", fromlist=["SUMMARIZATION_PROMPT"]
            ).SUMMARIZATION_PROMPT
        )
        // 4
    )
    assert hot >= base * 3 - 1


def test_summarise_request_estimate_counts_previous_summary():
    msgs = [UserMessage(content="a" * 400)]
    without = summarise_request_estimate(msgs, previous_summary=None)
    with_prev = summarise_request_estimate(msgs, previous_summary="b" * 4000)
    assert with_prev > without


# ---------------------------------------------------------------------------
# The retry ladder
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ladder_single_call_succeeds():
    provider = ScriptedProvider(text="clean summary")
    outcome = await build_summary(_segment(), provider, token_cap=100_000)
    assert outcome.ok
    assert outcome.text == "clean summary"
    assert outcome.approach == "single"
    assert [a.approach for a in outcome.attempts] == ["single"]
    assert len(provider.requests) == 1


@pytest.mark.asyncio
async def test_ladder_overlength_400_falls_through_to_chunked():
    """The compaction wedge, pinned: a 400 on the single call must CHUNK, not abort.

    A 240K-char segment (~60K estimated tokens): the single call carries all
    of it; a 30K-token chunk carries ~120K chars. Fail requests over 150K
    chars — exactly the "fits no window but fits chunks" shape.
    """
    provider = ScriptedProvider(fail_pred=lambda chars: chars > 150_000)
    outcome = await build_summary(
        _segment(big_messages=60, size=4000), provider, token_cap=10_000_000
    )
    assert outcome.ok
    assert outcome.approach == "chunked"
    # First attempt failed with the 400, then the chunked rung landed.
    assert outcome.attempts[0].approach == "single"
    assert "400" in outcome.attempts[0].error
    assert outcome.attempts[-1].error == ""


@pytest.mark.asyncio
async def test_ladder_chunked_failure_falls_to_fine_chunks():
    """Fail requests over 50K chars: 30K-token chunks (120K chars) fail,
    8K-token fine chunks (32K chars) land — the "real window ≪ advertised"
    provider shape (DeepInfra silent-empty)."""
    provider = ScriptedProvider(fail_pred=lambda chars: chars > 50_000)
    outcome = await build_summary(
        _segment(big_messages=60, size=4000), provider, token_cap=10_000_000
    )
    assert outcome.ok
    assert outcome.approach == "chunked-fine"
    approaches = [a.approach for a in outcome.attempts]
    assert "chunked" in approaches and "chunked-fine" in approaches


@pytest.mark.asyncio
async def test_ladder_total_failure_lands_stub_boundary():
    """Every LLM approach fails: the stub boundary still lands (degraded)."""
    provider = AlwaysFailingProvider()
    outcome = await build_summary(
        _segment(big_messages=60, size=4000), provider, token_cap=10_000_000
    )
    assert not outcome.ok
    assert outcome.degraded
    assert outcome.approach == "stub"
    assert "## Degraded compaction boundary" in outcome.text
    assert outcome.text.strip() != ""
    approaches = [a.approach for a in outcome.attempts]
    assert approaches == ["single", "chunked", "chunked-fine", "stub"]


@pytest.mark.asyncio
async def test_ladder_small_input_skips_pointless_chunk_rungs():
    """A small segment fits in every chunk size — the chunked rungs would
    re-send an identical request, so the ladder goes straight to the stub
    instead of burning identical retries."""
    provider = AlwaysFailingProvider()
    outcome = await build_summary(_segment(big_messages=2, size=100), provider)
    assert outcome.degraded
    assert [a.approach for a in outcome.attempts] == ["single", "stub"]


@pytest.mark.asyncio
async def test_ladder_stub_fallback_disabled_restores_abort_semantics():
    provider = AlwaysFailingProvider()
    with pytest.raises(RuntimeError):
        await build_summary(_segment(), provider, stub_fallback=False)


@pytest.mark.asyncio
async def test_ladder_respects_configured_stub_fallback(monkeypatch):
    """[compaction].stub_fallback = false restores abort semantics via _do_compaction."""
    cfg = get_config()
    monkeypatch.setattr(cfg.compaction, "stub_fallback", False)
    provider = AlwaysFailingProvider()
    session = Session.in_memory()
    session.append_message(UserMessage(content="anything"))
    agent = Agent(
        provider,
        tools=[],
        session=session,
        config=AgentConfig(context_window=1_048_576, max_output_tokens=16384),
    )
    events = [
        e
        async for e in agent._do_compaction(
            tokens_before=999_000, system_prompt="sys", cancel_event=None, reason="overflow"
        )
    ]
    end = events[-1]
    assert isinstance(end, CompactionEndEvent)
    assert end.aborted  # historic semantics: compaction gave up, nothing landed
    assert not [e for e in session.active_entries if getattr(e, "type", "") == "compaction"]


@pytest.mark.asyncio
async def test_ladder_previous_summary_threads_into_request():
    """The previous briefing rides along in the summarisation request."""
    provider = ScriptedProvider()
    await build_summary(
        _segment(big_messages=1, size=50),
        provider,
        previous_summary="## Previous\nThe vault key is under the mat.",
    )
    request_text = ""
    for m in provider.requests[0]:
        if isinstance(m.content, str):
            request_text += m.content
        elif isinstance(m.content, list):
            request_text += "".join(
                getattr(item, "text", "") for item in m.content if isinstance(item, TextContent)
            )
    assert "vault key is under the mat" in request_text


@pytest.mark.asyncio
async def test_ladder_tool_results_truncated_in_request():
    """A 100K-char tool result enters the request truncated to the cap."""
    provider = ScriptedProvider()
    huge = ToolResultMessage(
        content=[TextContent(text="y" * 100_000)], tool_call_id="t1", tool_name="bash"
    )
    await build_summary([UserMessage(content="go"), huge], provider, tool_result_char_cap=2000)
    sent = provider.requests[0]
    total = sum(
        len(item.text)
        for m in sent
        if isinstance(m.content, list)
        for item in m.content
        if isinstance(item, TextContent)
    )
    assert total < 10_000  # 100K chars did NOT ride along


@pytest.mark.asyncio
async def test_ladder_images_replaced_by_placeholders():
    provider = ScriptedProvider()
    img = ImageContent(data="A" * 50_000, mime_type="image/png", display_name="board.png")
    await build_summary([UserMessage(content=[TextContent(text="look"), img])], provider)
    flat = "".join(
        item.text
        for m in provider.requests[0]
        if isinstance(m.content, list)
        for item in m.content
        if isinstance(item, TextContent)
    )
    assert "board.png" in flat
    assert "A" * 1000 not in flat  # no base64 rode along


@pytest.mark.asyncio
async def test_ladder_records_request_estimate_and_calibration():
    provider = ScriptedProvider()
    outcome = await build_summary(_segment(big_messages=2, size=100), provider, calibration=2.0)
    assert outcome.calibration == 2.0
    assert outcome.request_token_estimate > 0
    meta = outcome.to_meta()
    assert meta["approach"] == "single"
    assert meta["degraded"] is False
    assert meta["attempts"] == [{"approach": "single", "error": ""}]


@pytest.mark.asyncio
async def test_ladder_stamps_summariser_provenance():
    """The outcome records WHICH model served the summary (issue: compaction
    boundaries didn't record the summariser — 'did DeepSeek do it?' cost a
    full audit). details.settings stays the main-model stamp;
    THIS is the summariser provenance."""
    provider = ScriptedProvider()
    outcome = await build_summary(
        _segment(big_messages=2, size=100),
        provider,
        summariser_model="deepinfra-deepseek-ai-deepseek-v4-flash-0731",
        summariser_base_url="http://localhost:8080/v1/g/delegate",
    )
    assert outcome.model == "deepinfra-deepseek-ai-deepseek-v4-flash-0731"
    assert outcome.base_url == "http://localhost:8080/v1/g/delegate"
    meta = outcome.to_meta()
    assert meta["model"] == "deepinfra-deepseek-ai-deepseek-v4-flash-0731"
    assert meta["base_url"] == "http://localhost:8080/v1/g/delegate"


@pytest.mark.asyncio
async def test_ladder_provenance_present_even_on_stub_boundary():
    provider = AlwaysFailingProvider()
    outcome = await build_summary(
        _segment(big_messages=2, size=100),
        provider,
        summariser_model="deepinfra-deepseek-ai-deepseek-v4-flash-0731",
        summariser_base_url="http://localhost:8080/v1/g/delegate",
    )
    assert outcome.degraded is True
    assert outcome.approach == "stub"
    assert outcome.model == "deepinfra-deepseek-ai-deepseek-v4-flash-0731"


@pytest.mark.asyncio
async def test_ladder_cancellation_still_interrupts():
    provider = ScriptedProvider()

    async def fail_forever(*a: Any, **kw: Any) -> str:
        await asyncio.sleep(3600)
        return ""

    import kon.core.compaction as compaction_module

    original = compaction_module.generate_summary
    monkey_cancel = asyncio.Event()

    async def cancelled(*a: Any, **kw: Any) -> str:
        raise compaction_module.OperationCancelledError()

    compaction_module.generate_summary = cancelled  # type: ignore[assignment]
    try:
        with pytest.raises(compaction_module.OperationCancelledError):
            await build_summary(_segment(), provider, cancel_event=monkey_cancel)
    finally:
        compaction_module.generate_summary = original  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Stub summary — the final rung is deterministic and bounded
# ---------------------------------------------------------------------------


def test_stub_summary_carries_previous_briefing_and_tail():
    prev = "## Goal\nFinish the vault repair."
    msgs: list[Message] = [
        UserMessage(content="fix the vault"),
        AssistantMessage(
            content=[
                ToolCall(id="1", name="read", arguments={"path": "/vault/door.md"}),
                TextContent(text="opening it"),
            ]
        ),
        ToolResultMessage(
            content=[TextContent(text="door contents" + "z" * 2000)],
            tool_call_id="1",
            tool_name="read",
        ),
        AssistantMessage(content=[TextContent(text="done for now")]),
    ]
    stub = build_stub_summary(msgs, previous_summary=prev)
    assert "Finish the vault repair." in stub
    assert "fix the vault" in stub
    assert "/vault/door.md" in stub
    assert "done for now" in stub
    assert len(stub) < 40_000  # bounded


def test_stub_summary_alone_is_still_useful():
    stub = build_stub_summary([UserMessage(content="hello")])
    assert "Degraded compaction boundary" in stub
    assert "hello" in stub


# ---------------------------------------------------------------------------
# Segment-bounded source (the structural fix)
# ---------------------------------------------------------------------------


def test_segment_messages_stops_at_boundary():
    session = Session.in_memory()
    session.append_message(UserMessage(content="old 1"))
    session.append_message(AssistantMessage(content=[TextContent(text="old reply")]))
    session.append_compaction(
        summary="old briefing", first_kept_entry_id=session.leaf_id or "", tokens_before=1000
    )
    session.append_message(UserMessage(content="new 1"))
    session.append_message(AssistantMessage(content=[TextContent(text="new reply")]))

    segment = session.segment_messages
    assert [m.content for m in segment if isinstance(m, UserMessage)] == ["new 1"]
    assert session.last_summary == "old briefing"


def test_segment_messages_without_boundary_is_everything():
    session = Session.in_memory()
    session.append_message(UserMessage(content="only"))
    assert [m.content for m in session.segment_messages if isinstance(m, UserMessage)] == ["only"]
    assert session.last_summary is None


def test_segment_source_keeps_request_bounded_despite_stitched_history():
    """The all_messages view crosses boundaries; the segment view must not.

    With keep_shards stitching, all_messages grows with every archived day —
    the compaction source must be the segment, so the request grows with ONE
    segment's activity, not the whole stitched chain.
    """
    session = Session.in_memory()
    for i in range(5):
        session.append_message(UserMessage(content=f"day {i} " + "x" * 500))
        session.append_compaction(
            summary=f"briefing {i}",
            first_kept_entry_id=session.leaf_id or "",
            tokens_before=1000 * i,
        )
    assert len(session.all_messages) == 5  # stitched monolith: everything
    assert len(session.segment_messages) == 0  # post-boundary: nothing yet
    assert session.last_summary == "briefing 4"


# ---------------------------------------------------------------------------
# _do_compaction — the boundary records the ladder's audit trail
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_do_compaction_lands_boundary_with_meta_and_summary_threading():
    provider = ScriptedProvider(text="briefing text")
    session = Session.in_memory()
    session.append_message(UserMessage(content="work item"))
    session.append_message(AssistantMessage(content=[TextContent(text="did it")]))

    agent = Agent(
        provider,
        tools=[],
        session=session,
        config=AgentConfig(context_window=1_048_576, max_output_tokens=16384),
    )
    events = []
    async for event in agent._do_compaction(
        tokens_before=347_023, system_prompt="sys", cancel_event=None, reason="overflow"
    ):
        events.append(event)

    assert isinstance(events[0], CompactionStartEvent)
    end = events[-1]
    assert isinstance(end, CompactionEndEvent)
    assert not end.aborted

    boundary = _last_boundary(session)
    assert boundary.summary == "briefing text"
    details = boundary.details or {}
    meta = details.get("summary", {})
    assert meta.get("approach") == "single"
    assert details.get("reason") == "overflow"
    # The request held ONLY the segment (2 messages + prompt), not nothing.
    assert len(provider.requests) == 1


@pytest.mark.asyncio
async def test_do_compaction_never_aborts_on_total_provider_failure():
    """Dead delegate + dead main: stub boundary lands, CompactionEnd not aborted."""
    provider = AlwaysFailingProvider()
    session = Session.in_memory()
    session.append_message(UserMessage(content="anything"))

    agent = Agent(
        provider,
        tools=[],
        session=session,
        config=AgentConfig(context_window=1_048_576, max_output_tokens=16384),
    )
    events = []
    async for event in agent._do_compaction(
        tokens_before=999_000, system_prompt="sys", cancel_event=None, reason="overflow"
    ):
        events.append(event)

    end = events[-1]
    assert isinstance(end, CompactionEndEvent)
    assert not end.aborted  # THE durable guarantee: failure is not a mutation
    boundary = _last_boundary(session)
    assert boundary.details is not None
    assert boundary.details["summary"]["degraded"] is True


@pytest.mark.asyncio
async def test_do_compaction_sizes_by_the_delegate_manifest_not_the_main_model():
    """The smoking gun: the summarisation request runs on
    the DELEGATE, so its host dialect's arithmetic must size the request —
    DeepInfra DeepSeek's combined 1,048,576 budget and 384,000 output cap,
    not the main model's window (the deployment 400'd on exactly that mismatch)."""
    delegate = ScriptedProvider(text="briefing")
    delegate.config = ProviderConfig(
        model="deepinfra-deepseek-ai-deepseek-v4-flash-0731", max_tokens=384_000
    )
    session = Session.in_memory()
    session.append_message(UserMessage(content="work item"))
    session.append_message(AssistantMessage(content=[TextContent(text="did it")]))

    agent = Agent(
        ScriptedProvider(),  # main
        tools=[],
        session=session,
        config=AgentConfig(context_window=1_000_000, max_output_tokens=131_072),
        compaction_provider=delegate,
    )
    events = []
    async for event in agent._do_compaction(
        tokens_before=500_000, system_prompt="sys", cancel_event=None, reason="overflow"
    ):
        events.append(event)

    end = events[-1]
    assert isinstance(end, CompactionEndEvent)
    assert not end.aborted
    # The single call's output budget: min(384,000 delegate cap, combined
    # 1,048,576 - small request - margin) — 384,000, NOT the main model's
    # 131,072 and not the pre-manifest provider default 16,384.
    assert delegate.max_tokens_seen == [384_000]
    boundary = _last_boundary(session)
    assert boundary.details is not None
    meta = boundary.details["summary"]
    assert meta["model"] == "deepinfra-deepseek-ai-deepseek-v4-flash-0731"
    assert meta["approach"] == "single"


# ---------------------------------------------------------------------------
# Emergency over-length recovery — the turn retries on a shrunk context
# ---------------------------------------------------------------------------


class _OverlengthThenOkProvider(BaseProvider):
    """First request 400s over-length; after compaction, requests succeed."""

    name = "overlength-then-ok"

    def __init__(self):
        super().__init__(ProviderConfig(model="x", max_tokens=16384))
        self.calls = 0

    async def _stream_impl(
        self,
        messages: list[Message],
        *,
        system_prompt: str | None = None,
        tools: list[ToolDefinition] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMStream:
        self.calls += 1
        stream = LLMStream()

        async def failed() -> AsyncIterator[StreamPart]:
            yield StreamError(
                error="Error code: 400 - This model configuration accepts at most "
                "1048576 combined input and output tokens. However, your request "
                "has 1043871 input tokens and asks for 16384 output tokens."
            )

        async def ok() -> AsyncIterator[StreamPart]:
            yield TextPart(text="recovered after compaction")

        if self.calls == 1:
            stream.set_iterator(failed())
        else:
            stream.set_iterator(ok())
        return stream

    def should_retry_for_error(self, error: Exception) -> bool:
        return False


@pytest.mark.asyncio
async def test_run_retries_turn_after_emergency_compaction():
    """Over-length 400 -> emergency boundary -> the SAME run retries and completes."""
    from kon.events import AgentEndEvent, ErrorEvent

    cfg = get_config()
    cfg.agent.max_turns = 5
    provider = _OverlengthThenOkProvider()
    session = Session.in_memory()
    session.append_message(UserMessage(content="big task " + "x" * 500))

    agent = Agent(
        provider,
        tools=[],
        session=session,
        config=AgentConfig(context_window=1_048_576, max_output_tokens=16384),
    )
    events = [e async for e in agent.run("continue")]

    errors = [e for e in events if isinstance(e, ErrorEvent)]
    assert errors, "the over-length failure must surface as an ErrorEvent"
    ends = [e for e in events if isinstance(e, AgentEndEvent)]
    assert ends and ends[-1].stop_reason == StopReason.STOP
    # The recovery: a compaction boundary landed mid-run.
    _last_boundary(session)
    # And the retry produced a real assistant turn.
    assistant_texts = [
        "".join(p.text for p in m.content if isinstance(p, TextContent))
        for m in session.messages
        if isinstance(m, AssistantMessage)
    ]
    assert any("recovered" in t for t in assistant_texts)


@pytest.mark.asyncio
async def test_run_emergency_retry_disabled_ends_run_without_boundary(monkeypatch):
    from kon.events import AgentEndEvent

    cfg = get_config()
    cfg.agent.max_turns = 5
    monkeypatch.setattr(cfg.compaction, "emergency_overflow_retry", False)
    provider = _OverlengthThenOkProvider()
    session = Session.in_memory()
    session.append_message(UserMessage(content="big task"))

    agent = Agent(
        provider,
        tools=[],
        session=session,
        config=AgentConfig(context_window=1_048_576, max_output_tokens=16384),
    )
    events = [e async for e in agent.run("continue")]
    ends = [e for e in events if isinstance(e, AgentEndEvent)]
    assert ends and ends[-1].stop_reason == StopReason.ERROR
    boundaries = [e for e in session.active_entries if getattr(e, "type", "") == "compaction"]
    assert not boundaries


# ---------------------------------------------------------------------------
# Vision ban ([vision] enabled = false)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_vision_ban_redacts_every_image_regardless_of_trigger(monkeypatch):
    cfg = get_config()
    monkeypatch.setattr(cfg.vision, "images", False)
    monkeypatch.setattr(cfg.vision, "trigger", "later")  # ban overrides trigger
    monkeypatch.setattr(cfg.vision, "max_images", 5)

    session = Session.in_memory()
    img = ImageContent(data="A" * 100, mime_type="image/png", display_name="x.png")
    session.append_message(UserMessage(content=[TextContent(text="look"), img]))

    agent = Agent(
        ScriptedProvider(),
        tools=[],
        session=session,
        config=AgentConfig(context_window=1_048_576, max_output_tokens=16384),
    )
    event = agent._check_vision_compaction()
    assert event is not None, "the ban must redact even with trigger=later"
    assert event.redacted == 1
    assert event.kept == 0
    # The LLM view carries the placeholder, the session keeps the payload.
    view_text = "".join(
        item.text
        for m in session.messages
        if isinstance(m, UserMessage) and isinstance(m.content, list)
        for item in m.content
        if isinstance(item, TextContent)
    )
    assert "x.png" in view_text
    assert not any(
        isinstance(item, ImageContent)
        for m in session.messages
        if isinstance(m, UserMessage) and isinstance(m.content, list)
        for item in m.content
    )


@pytest.mark.asyncio
async def test_vision_ban_off_leaves_trigger_semantics_alone(monkeypatch):
    cfg = get_config()
    monkeypatch.setattr(cfg.vision, "images", True)
    monkeypatch.setattr(cfg.vision, "trigger", "later")
    monkeypatch.setattr(cfg.vision, "max_images", 5)

    session = Session.in_memory()
    img = ImageContent(data="A" * 100, mime_type="image/png", display_name="x.png")
    session.append_message(UserMessage(content=[TextContent(text="look"), img]))

    agent = Agent(
        ScriptedProvider(),
        tools=[],
        session=session,
        config=AgentConfig(context_window=1_048_576, max_output_tokens=16384),
    )
    assert agent._check_vision_compaction() is None  # trigger=later defers
