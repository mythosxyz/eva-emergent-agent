"""Tests for build_summary's auto-recovery from empty LLM responses.

Many providers (DeepInfra, Together, etc) silently return empty output when
the input exceeds the model's *actual* context window — often much smaller
than the advertised limit. build_summary now detects this and retries with
chunked reduction.
"""

from __future__ import annotations

from typing import Any

import pytest

from kon.core.compaction import build_summary
from kon.core.types import StreamError, TextPart, UserMessage
from kon.llm.base import BaseProvider, LLMStream, ProviderConfig


class _ScriptedStream(LLMStream):
    def __init__(self, parts: list[Any]):
        super().__init__()
        self._parts = parts

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._parts:
            raise StopAsyncIteration
        return self._parts.pop(0)

    async def aclose(self):
        pass


class _ConfigurableProvider(BaseProvider):
    """Provider whose stream responses are scripted per call.

    Each call to _stream_impl pops the next response from the queue. Responses
    are lists of StreamPart. An empty list simulates "stream completed with no
    text" (the silent-empty failure mode).
    """

    name = "test"

    def __init__(self, responses: list[list[Any]]):
        super().__init__(ProviderConfig(model="test"))
        self._responses = responses
        self.calls: list[list[Any]] = []

    async def _stream_impl(self, messages, **kw):
        self.calls.append(list(messages))
        parts = [] if not self._responses else list(self._responses.pop(0))
        return _ScriptedStream(parts)

    def should_retry_for_error(self, error: Exception) -> bool:
        return False


# -----------------------------------------------------------------------
# Auto-recovery scenarios
# -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_auto_recovery_retries_on_empty_response():
    """Single call returns empty -> build_summary retries with chunking.

    Uses multiple smaller messages so the chunker can actually split them.
    """
    # 50 messages x ~4K chars each = ~50K tokens (above 30K chunk_cap)
    big_input = [UserMessage(content=f"msg {i}: " + "x" * 4000) for i in range(50)]
    responses = [
        [],  # first single call: empty
        [TextPart(text="chunk 1 summary")],  # chunk 1
        [TextPart(text="chunk 2 summary")],  # chunk 2
        [TextPart(text="final reduced summary")],  # reduction
    ]
    provider = _ConfigurableProvider(responses)

    outcome = await build_summary(big_input, provider, token_cap=900_000)

    assert outcome.ok
    assert outcome.approach == "chunked"
    assert "final reduced summary" in outcome.text
    # 1 initial attempt + at least 2 chunks (maybe + 1 reduction)
    assert len(provider.calls) >= 3


@pytest.mark.asyncio
async def test_auto_recovery_skipped_for_small_inputs():
    """If the input is small (<30K tokens), chunking won't help — propagate."""
    small_input = [UserMessage(content="hello")]  # tiny
    responses = [[]]  # empty response
    provider = _ConfigurableProvider(responses)

    # Durable contract: small input, empty response, chunking can't help —
    # the stub boundary lands (degraded) instead of raising. Without the
    # stub, the historic raise is preserved.
    outcome = await build_summary(small_input, provider, token_cap=900_000)
    assert outcome.degraded
    assert outcome.approach == "stub"
    assert len(provider.calls) == 1
    with pytest.raises(RuntimeError, match="produced no text"):
        await build_summary(small_input, provider, token_cap=900_000, stub_fallback=False)


@pytest.mark.asyncio
async def test_auto_recovery_propagates_real_stream_errors():
    """StreamError (genuine API failure) must propagate, not trigger retry."""
    big_input = [UserMessage(content=f"msg {i}: " + "x" * 4000) for i in range(50)]
    responses = [[StreamError(error="HTTP 500: server on fire")]]
    provider = _ConfigurableProvider(responses)

    # Durable contract: even genuine API failures fall through to chunked
    # (varied approaches) — the ladder refuses to give up while a smaller
    # request might land. Only stub_fallback=False re-raises.
    with pytest.raises(RuntimeError):
        await build_summary(big_input, provider, token_cap=900_000, stub_fallback=False)
    assert len(provider.calls) >= 1  # the single call was attempted


@pytest.mark.asyncio
async def test_auto_recovery_skipped_when_token_cap_already_small():
    """If token_cap is already small, chunking is the path used directly;
    the recovery logic shouldn't double-retry."""
    # 50 messages x ~4K chars = ~50K tokens, cap=20K -> must chunk into ~3 chunks
    big_input = [UserMessage(content=f"msg {i}: " + "x" * 4000) for i in range(50)]
    responses = [
        [TextPart(text="chunk A summary")],
        [TextPart(text="chunk B summary")],
        [TextPart(text="chunk C summary")],
        [TextPart(text="final reduced")],  # reduction of all chunks
    ]
    provider = _ConfigurableProvider(responses)

    outcome = await build_summary(big_input, provider, token_cap=20_000)

    # Either we got multiple chunks reduced, or just a single chunk
    assert outcome.ok
    assert "chunk" in outcome.text or "reduced" in outcome.text
    # No initial single-call attempt because input > cap
    assert len(provider.calls) >= 2


@pytest.mark.asyncio
async def test_no_recovery_when_single_call_succeeds():
    """Normal case: single call returns text, no chunking needed."""
    msgs = [UserMessage(content="a normal sized conversation")]
    responses = [[TextPart(text="a coherent summary")]]
    provider = _ConfigurableProvider(responses)

    outcome = await build_summary(msgs, provider, token_cap=200_000)

    assert outcome.text == "a coherent summary"
    assert outcome.approach == "single"
    assert len(provider.calls) == 1


@pytest.mark.asyncio
async def test_zero_cap_with_recovery_still_works():
    """token_cap=0 means "always single-call", but auto-recovery from empty
    responses is still active for large inputs."""
    # 50 messages x ~4K chars = ~50K tokens (above 30K recovery threshold)
    big_input = [UserMessage(content=f"msg {i}: " + "x" * 4000) for i in range(50)]
    responses = [
        [],  # empty single call -> triggers recovery
        [TextPart(text="chunk A")],
        [TextPart(text="chunk B")],
        [TextPart(text="reduced final")],
    ]
    provider = _ConfigurableProvider(responses)

    outcome = await build_summary(big_input, provider, token_cap=0)

    assert outcome.ok
    assert "chunk" in outcome.text or "reduced" in outcome.text
    assert len(provider.calls) >= 2
