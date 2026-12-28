"""Tests for the LLMStream stall watchdog (llm.stream_stall_timeout_seconds)."""

import asyncio

import pytest

from kon import Config, reset_config, set_config
from kon.core.types import StreamStallError, TextPart, UserMessage
from kon.llm.providers.mock import MockProvider


@pytest.fixture
def fast_stall_watchdog():
    set_config(Config({"llm": {"stream_stall_timeout_seconds": 0.05}}))
    try:
        yield
    finally:
        reset_config()


@pytest.mark.asyncio
async def test_watchdog_aborts_stream_that_goes_silent_mid_response(fast_stall_watchdog):
    """Two tokens arrive, then the stream goes silent: the watchdog aborts it
    with a StreamStallError instead of blocking the read forever."""
    provider = MockProvider(scenario="text_stall")

    stream = await provider.stream([UserMessage(content="hi")])
    parts = []
    async for part in stream:
        parts.append(part)

    assert [p.text for p in parts[:2] if isinstance(p, TextPart)] == ["To", "ken"]
    stall = parts[2]
    assert isinstance(stall, StreamStallError)
    assert stall.timeout_seconds == pytest.approx(0.05)
    assert "stalled" in stall.error.lower()

    # The aborted stream terminates cleanly on the next read.
    with pytest.raises(StopAsyncIteration):
        await stream.__anext__()


@pytest.mark.asyncio
async def test_watchdog_allows_normal_streams(fast_stall_watchdog):
    provider = MockProvider(scenario="simple_text")

    stream = await provider.stream([UserMessage(content="hi")])
    parts = [part async for part in stream]

    assert not any(isinstance(part, StreamStallError) for part in parts)
    assert any(isinstance(part, TextPart) for part in parts)


@pytest.mark.asyncio
async def test_watchdog_timer_resets_on_each_part(fast_stall_watchdog):
    """The timeout bounds the gap between parts, not the total stream time:
    a slow-but-active stream survives as long as every part arrives within
    the timeout."""
    from kon.core.types import StopReason, StreamDone
    from kon.llm.base import LLMStream

    async def slow_but_active():
        for _ in range(4):
            yield TextPart(text="x")
            await asyncio.sleep(0.02)  # below the 0.05s watchdog
        yield StreamDone(stop_reason=StopReason.STOP)

    stream = LLMStream()
    stream.set_iterator(slow_but_active())
    parts = [part async for part in stream]

    assert not any(isinstance(part, StreamStallError) for part in parts)
    assert len(parts) == 5


@pytest.mark.asyncio
async def test_watchdog_timeout_surfaces_to_delegate_consumers(fast_stall_watchdog):
    """Compaction/vision style consumers only check isinstance(part, StreamError):
    a stall must surface as an error there, not as a silent hang."""
    from kon.core.types import StreamError

    provider = MockProvider(scenario="text_stall")
    stream = await provider.stream([UserMessage(content="hi")])

    stream_errors = [part async for part in stream if isinstance(part, StreamError)]

    assert len(stream_errors) == 1
    assert isinstance(stream_errors[0], StreamStallError)
