"""Regression tests: image base64 must never reach the summarisation delegate.

the deployment's eva 400ed with "Input too long 1072467 input tokens" on /compact: two
sidecar screenshots (~2.4MB base64 combined) live in ``all_messages`` and were
re-inlined into the compaction request, while ``estimate_tokens`` counted them
as zero — so the ``summary_input_token_cap`` gate never tripped and the
single-call path shipped a request the delegate (DeepSeek-V4-Flash) counted at
~2.2 chars per base64 char. These tests pin the fix: images are replaced with
text placeholders in the summarisation request, and estimation sees images and
tool-call arguments at their real order of magnitude.
"""

from __future__ import annotations

import json

import pytest

from kon.core.compaction import _strip_tool_machinery, build_summary, estimate_tokens
from kon.core.types import (
    AssistantMessage,
    ImageContent,
    StopReason,
    TextContent,
    ToolCall,
    ToolResultMessage,
    UserMessage,
)
from kon.llm.providers.mock import MockProvider

_B64_A = "QUJD" * 250_000  # 1MB of base64-looking payload
_B64_B = "WFla" * 375_000  # 1.5MB


def _image(name: str, data: str) -> ImageContent:
    return ImageContent(data=data, mime_type="image/png", display_name=name)


class _RecordingProvider(MockProvider):
    """Captures the messages each stream() call received."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[list] = []

    async def _stream_impl(self, messages, **kwargs):  # type: ignore[override]
        self.calls.append(messages)
        return await super()._stream_impl(messages, **kwargs)


# ---------------------------------------------------------------------------
# estimate_tokens: images and tool-call arguments must count
# ---------------------------------------------------------------------------


class TestEstimateTokensWeights:
    def test_text_only_unchanged(self):
        msgs = [UserMessage(content="a" * 40)]
        assert estimate_tokens(msgs) == 10

    def test_image_data_counts_at_double_weight(self):
        # 40 base64 chars -> 80 weighted chars -> 20 "tokens" (vs 0 before).
        msgs = [UserMessage(content=[_image("x", "A" * 40)])]
        assert estimate_tokens(msgs) == 20

    def test_tool_call_arguments_count(self):
        msgs = [
            AssistantMessage(
                content=[ToolCall(id="t1", name="bash", arguments={"command": "a" * 200})],
                stop_reason=StopReason.TOOL_USE,
            )
        ]
        expected = len(json.dumps({"command": "a" * 200})) // 4
        assert estimate_tokens(msgs) == expected


# ---------------------------------------------------------------------------
# Sanitisation: image payloads leave the summarisation request
# ---------------------------------------------------------------------------


class TestStripImages:
    def test_user_message_image_becomes_placeholder(self):
        msgs = [UserMessage(content=[TextContent(text="look"), _image("shot.png", _B64_A)])]
        clean = _strip_tool_machinery(msgs)
        assert len(clean) == 1
        content = clean[0].content
        assert all(not isinstance(item, ImageContent) for item in content)
        texts = [item.text for item in content if isinstance(item, TextContent)]
        assert "[image omitted: shot.png]" in texts
        assert _B64_A not in str(texts)

    def test_image_only_tool_result_survives_as_text(self):
        msgs = [
            ToolResultMessage(
                tool_call_id="t1", tool_name="read", content=[_image("grab.png", _B64_B)]
            )
        ]
        clean = _strip_tool_machinery(msgs)
        assert len(clean) == 1
        assert isinstance(clean[0], UserMessage)
        assert "[image omitted: grab.png]" in clean[0].content
        assert _B64_B not in clean[0].content

    def test_image_free_content_untouched(self):
        msgs = [UserMessage(content="plain string")]
        clean = _strip_tool_machinery(msgs)
        assert clean[0].content == "plain string"


# ---------------------------------------------------------------------------
# End to end: the deployment shape — megabytes of images, text under the cap
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_build_summary_sends_no_base64_to_delegate():
    """The delegate request carries placeholders, not pixel bytes."""
    provider = _RecordingProvider()
    messages = [
        UserMessage(content="analyze this screenshot"),
        ToolResultMessage(
            tool_call_id="t1",
            tool_name="read",
            content=[_image("screenshot-1.png", _B64_A), _image("screenshot-2.png", _B64_B)],
        ),
        AssistantMessage(
            content=[TextContent(text="It shows a terminal.")], stop_reason=StopReason.STOP
        ),
    ]

    summary = await build_summary(messages, provider, token_cap=900_000)

    assert summary  # MockProvider echoes input; a summary came back
    assert len(provider.calls) == 1  # single-call path, no chunking
    sent = json.dumps(
        [
            item if isinstance(item, str) else item.model_dump()
            for msg in provider.calls[0]
            for item in (msg.content if isinstance(msg.content, list) else [msg.content])
        ]
    )
    assert _B64_A not in sent
    assert _B64_B not in sent
    assert "image omitted" in sent


@pytest.mark.asyncio
async def test_build_summary_single_call_survives_megabyte_images():
    """The deployment shape: huge images, small text — one call, no 400 bait.

    The sanitised request is what the delegate actually sees, so the cap gate
    sizes it: ~0.3K est tokens of text plus tiny placeholders — far under the
    cap even though the raw session carries megabytes of base64. Before the
    fix this scenario shipped ~1M tokens of base64 in a single request.
    """
    provider = _RecordingProvider()
    messages = [
        UserMessage(content="x" * 1000),
        UserMessage(content=[_image("big.png", _B64_A), _image("bigger.png", _B64_B)]),
    ]

    summary = await build_summary(messages, provider, token_cap=500_000)

    assert summary
    assert len(provider.calls) == 1
    for msg in provider.calls[0]:
        if isinstance(msg.content, list):
            assert not any(isinstance(item, ImageContent) for item in msg.content)
