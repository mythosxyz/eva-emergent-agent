"""Tests for the vision delegate ([vision] config section).

Incident background: a seat (a GLM-5 Eva agent — GLM-5 has no vision support)
used the read tool on a PNG file. The tool returned base64 image data, the
API rejected the whole request, and the session broke until the offending
turns were removed from current.jsonl by hand. The vision delegate is the
2nd delegate (after the compaction delegate): when configured, the read tool
diverts images to a vision-capable model and returns its text description —
raw base64 never reaches the main model.
"""

from __future__ import annotations

import asyncio

import pytest

from kon import Config, get_config, reset_config
from kon.core.types import ImageContent, TextContent, UserMessage
from kon.core.vision import (
    DEFAULT_DESCRIPTION_PROMPT,
    build_description_messages,
    describe_image,
    resolve_description_prompt,
)
from kon.llm.providers.mock import MockProvider
from kon.tools.read import ReadParams, ReadTool

CUSTOM_PROMPT = "CUSTOM VISION PROMPT: transcribe every character you see."


class _RecordingProvider(MockProvider):
    """MockProvider that records every message list passed to stream()."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls: list[list] = []

    async def stream(self, messages, **kw):
        self.calls.append(list(messages))
        return await super().stream(messages, **kw)


@pytest.fixture
def image_file(tmp_path):
    from PIL import Image

    img = Image.new("RGB", (100, 100), color="red")
    f = tmp_path / "test.png"
    img.save(f)
    return f


def _set_vision_config(
    monkeypatch,
    *,
    model="grok-4.5",
    provider="xai",
    base_url="",
    api_key="",
    description_prompt="",
) -> None:
    cfg = get_config()
    monkeypatch.setattr(cfg.vision, "model", model)
    monkeypatch.setattr(cfg.vision, "provider", provider)
    monkeypatch.setattr(cfg.vision, "base_url", base_url)
    monkeypatch.setattr(cfg.vision, "api_key", api_key)
    monkeypatch.setattr(cfg.vision, "description_prompt", description_prompt)


# ---------------------------------------------------------------------------
# resolve_description_prompt
# ---------------------------------------------------------------------------


def test_resolve_description_prompt_none_uses_default():
    assert resolve_description_prompt(None) == DEFAULT_DESCRIPTION_PROMPT


def test_resolve_description_prompt_empty_uses_default():
    assert resolve_description_prompt("") == DEFAULT_DESCRIPTION_PROMPT


def test_resolve_description_prompt_whitespace_uses_default():
    assert resolve_description_prompt("  \n\t ") == DEFAULT_DESCRIPTION_PROMPT


def test_resolve_description_prompt_custom_wins():
    assert resolve_description_prompt(CUSTOM_PROMPT) == CUSTOM_PROMPT


# ---------------------------------------------------------------------------
# describe_image
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_describe_image_sends_image_and_default_prompt():
    reset_config()
    provider = _RecordingProvider(scenario="simple_text")
    image = ImageContent(data="aGVsbG8=", mime_type="image/png")

    description = await describe_image(provider, image)

    assert description == "Hello, world!"
    assert len(provider.calls) == 1
    (message,) = provider.calls[0]
    assert isinstance(message, UserMessage)
    assert isinstance(message.content, list)
    assert message.content[0] == image
    assert message.content[1].text == DEFAULT_DESCRIPTION_PROMPT  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_describe_image_sends_custom_prompt():
    reset_config()
    provider = _RecordingProvider(scenario="simple_text")

    await describe_image(
        provider, ImageContent(data="aGVsbG8=", mime_type="image/png"), prompt=CUSTOM_PROMPT
    )

    assert len(provider.calls) == 1
    (message,) = provider.calls[0]
    assert message.content[1].text == CUSTOM_PROMPT  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_describe_image_stream_error_raises():
    reset_config()
    provider = MockProvider(scenario="stream_error")

    with pytest.raises(RuntimeError, match="Vision delegate stream failed"):
        await describe_image(provider, ImageContent(data="aGVsbG8=", mime_type="image/png"))


@pytest.mark.asyncio
async def test_describe_image_empty_text_raises():
    reset_config()

    class _EmptyProvider(MockProvider):
        def _get_iterator(self):
            async def iter_():
                from kon.core.types import StopReason, StreamDone

                yield StreamDone(stop_reason=StopReason.STOP)

            return iter_()

    with pytest.raises(RuntimeError, match="produced no text"):
        await describe_image(
            _EmptyProvider(), ImageContent(data="aGVsbG8=", mime_type="image/png")
        )


@pytest.mark.asyncio
async def test_describe_image_cancellation_propagates():
    reset_config()
    provider = MockProvider(scenario="simple_text")
    cancel_event = asyncio.Event()
    cancel_event.set()

    from kon.async_utils import OperationCancelledError

    with pytest.raises(OperationCancelledError):
        await describe_image(
            provider,
            ImageContent(data="aGVsbG8=", mime_type="image/png"),
            cancel_event=cancel_event,
        )


def test_build_description_messages_shape():
    messages = build_description_messages(
        ImageContent(data="aGVsbG8=", mime_type="image/jpeg"), prompt="describe it"
    )
    (message,) = messages
    assert isinstance(message, UserMessage)
    assert isinstance(message.content, list)
    assert isinstance(message.content[0], ImageContent)
    assert isinstance(message.content[1], TextContent)
    assert message.content[1].text == "describe it"


# ---------------------------------------------------------------------------
# ReadTool routing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_read_image_passthrough_when_no_delegate_and_vision_model(image_file):
    """Default routing: vision-capable (or unknown) main model gets base64."""
    tool = ReadTool()
    tool.set_image_routing(vision_delegate=None, main_model_supports_images=True)

    result = await tool.execute(ReadParams(path=str(image_file)))

    assert result.success
    assert result.result is not None and result.result.startswith("Read image file [image/png]")
    assert result.images is not None
    assert isinstance(result.images[0], ImageContent)


@pytest.mark.asyncio
async def test_read_image_refused_for_visionless_model_without_delegate(image_file):
    """The incident trap: vision-less main model + no delegate → refuse with
    an explanatory message instead of base64 that breaks the API request."""
    tool = ReadTool()
    tool.set_image_routing(vision_delegate=None, main_model_supports_images=False)

    result = await tool.execute(ReadParams(path=str(image_file)))

    assert not result.success
    assert result.images is None
    assert result.result is not None
    assert "cannot process images" in result.result
    assert "vision delegate" in result.result
    assert "[vision]" in result.result


@pytest.mark.asyncio
async def test_read_image_diverted_to_vision_delegate(image_file):
    """Delegate configured: description returned as text, never base64."""
    reset_config()
    tool = ReadTool()
    delegate = _RecordingProvider(scenario="simple_text")
    tool.set_image_routing(vision_delegate=delegate, main_model_supports_images=False)

    result = await tool.execute(ReadParams(path=str(image_file)))

    assert result.success
    assert result.images is None  # THE point: no base64 reaches the main model
    assert result.result is not None
    assert "Image described by vision delegate" in result.result
    assert "Hello, world!" in result.result
    # The delegate received the actual image content
    (message,) = delegate.calls[0]
    assert isinstance(message.content[0], ImageContent)
    assert message.content[0].mime_type == "image/png"


@pytest.mark.asyncio
async def test_read_image_delegate_uses_configured_prompt(monkeypatch, image_file):
    reset_config()
    _set_vision_config(monkeypatch, description_prompt=CUSTOM_PROMPT)
    tool = ReadTool()
    delegate = _RecordingProvider(scenario="simple_text")
    tool.set_image_routing(vision_delegate=delegate, main_model_supports_images=False)

    await tool.execute(ReadParams(path=str(image_file)))

    (message,) = delegate.calls[0]
    assert message.content[1].text == CUSTOM_PROMPT  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_read_image_delegate_failure_never_falls_back_to_base64(image_file):
    """A failing delegate must not recreate the incident by returning base64."""
    reset_config()
    tool = ReadTool()
    tool.set_image_routing(
        vision_delegate=MockProvider(scenario="stream_error"), main_model_supports_images=False
    )

    result = await tool.execute(ReadParams(path=str(image_file)))

    assert not result.success
    assert result.images is None
    assert result.result is not None
    assert "Vision delegate failed" in result.result
    assert "NOT returned" in result.result


@pytest.mark.asyncio
async def test_read_image_delegate_aborted_by_cancel(image_file):
    reset_config()
    tool = ReadTool()
    tool.set_image_routing(
        vision_delegate=MockProvider(scenario="simple_text"), main_model_supports_images=False
    )
    cancel_event = asyncio.Event()
    cancel_event.set()

    result = await tool.execute(ReadParams(path=str(image_file)), cancel_event=cancel_event)

    assert not result.success
    assert result.result == "Read aborted"
    assert result.images is None


@pytest.mark.asyncio
async def test_read_image_invalid_file_still_errors_before_routing(tmp_path):
    invalid = tmp_path / "broken.png"
    invalid.write_text("not an image")

    tool = ReadTool()
    tool.set_image_routing(
        vision_delegate=MockProvider(scenario="simple_text"), main_model_supports_images=False
    )
    result = await tool.execute(ReadParams(path=str(invalid)))

    assert not result.success
    assert result.result is not None
    assert "Failed to read image" in result.result


# ---------------------------------------------------------------------------
# Config schema
# ---------------------------------------------------------------------------


def test_vision_config_defaults():
    reset_config()
    vision = get_config().vision
    assert vision.model == ""
    assert vision.provider == ""
    assert vision.base_url == ""
    assert vision.api_key == ""
    assert vision.thinking_level == ""
    assert vision.description_prompt == ""
    assert vision.max_dimension == 2000
    assert vision.max_bytes == 4 * 1024 * 1024
    assert vision.enabled is False


def test_config_schema_parses_vision_delegate():
    config = Config(
        {
            "llm": {
                "default_provider": "openai",
                "default_model": "gpt-5.5",
                "default_thinking_level": "low",
                "system_prompt": {"content": "x"},
            },
            "vision": {
                "model": "grok-4.5",
                "provider": "xai",
                "base_url": "https://api.x.ai/v1",
                "api_key": "sk-vision",
                "thinking_level": "none",
                "description_prompt": "describe everything",
                "max_dimension": 1024,
                "max_bytes": 1048576,
            },
        }
    )
    assert config.vision.model == "grok-4.5"
    assert config.vision.provider == "xai"
    assert config.vision.base_url == "https://api.x.ai/v1"
    assert config.vision.api_key == "sk-vision"
    assert config.vision.thinking_level == "none"
    assert config.vision.description_prompt == "describe everything"
    assert config.vision.max_dimension == 1024
    assert config.vision.max_bytes == 1048576
    assert config.vision.enabled is True


def test_vision_enabled_ignores_whitespace_model():
    config = Config(
        {
            "llm": {
                "default_provider": "openai",
                "default_model": "gpt-5.5",
                "default_thinking_level": "low",
                "system_prompt": {"content": "x"},
            },
            "vision": {"model": "   "},
        }
    )
    assert config.vision.enabled is False


# ---------------------------------------------------------------------------
# Delegate provider build on ConversationRuntime
# ---------------------------------------------------------------------------


def test_get_vision_provider_returns_none_when_model_empty(monkeypatch):
    reset_config()
    _set_vision_config(monkeypatch, model="")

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

    assert runtime.get_vision_provider() is None
    assert runtime._vision_provider_built is True


def test_get_vision_provider_builds_for_known_model(monkeypatch):
    reset_config()
    _set_vision_config(monkeypatch, model="grok-4.5", provider="xai")
    monkeypatch.setattr(
        "kon.runtime.create_provider",
        lambda api_type, config: MockProvider(config, scenario="simple_text"),
    )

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

    delegate = runtime.get_vision_provider()
    assert delegate is not None
    assert delegate.config.model == "grok-4.5"
    # Cached: the same instance comes back on later calls
    assert runtime.get_vision_provider() is delegate


def test_get_vision_provider_falls_back_on_build_error(monkeypatch):
    reset_config()
    _set_vision_config(monkeypatch, model="totally-fake-model", provider="unknown-provider")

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

    assert runtime.get_vision_provider() is None


# ---------------------------------------------------------------------------
# Runtime wiring into the read tool
# ---------------------------------------------------------------------------


def test_initialize_wires_read_tool_image_routing(monkeypatch, tmp_path):
    """initialize() wires the read tool: vision-less main model + configured
    delegate → delegate set; main model catalog vision flag respected."""
    reset_config()
    _set_vision_config(monkeypatch, model="grok-4.5", provider="xai")
    monkeypatch.setattr(
        "kon.runtime.create_provider",
        lambda api_type, config: MockProvider(config, scenario="simple_text"),
    )

    from kon.runtime import ConversationRuntime
    from kon.tools import get_tools, reset_tool_overrides
    from kon.tools.read import ReadTool

    reset_tool_overrides()
    tools = get_tools(["read"])
    read_tool = tools[0]
    assert isinstance(read_tool, ReadTool)
    try:
        runtime = ConversationRuntime(
            cwd=str(tmp_path),
            model="deepseek-v4-pro",  # catalog model with supports_images=False
            model_provider="deepseek",
            api_key="sk-test",
            base_url=None,
            thinking_level="low",
            tools=tools,
        )
        runtime.initialize()

        assert read_tool.vision_delegate is not None
        assert read_tool.main_model_supports_images is False
    finally:
        read_tool.set_image_routing(vision_delegate=None, main_model_supports_images=None)


def test_initialize_wires_visionless_refusal_without_delegate(monkeypatch, tmp_path):
    reset_config()
    _set_vision_config(monkeypatch, model="")

    from kon.runtime import ConversationRuntime
    from kon.tools import get_tools
    from kon.tools.read import ReadTool

    tools = get_tools(["read"])
    read_tool = tools[0]
    assert isinstance(read_tool, ReadTool)
    try:
        runtime = ConversationRuntime(
            cwd=str(tmp_path),
            model="deepseek-v4-pro",
            model_provider="deepseek",
            api_key="sk-test",
            base_url=None,
            thinking_level="low",
            tools=tools,
        )
        runtime.initialize()

        assert read_tool.vision_delegate is None
        assert read_tool.main_model_supports_images is False
    finally:
        read_tool.set_image_routing(vision_delegate=None, main_model_supports_images=None)


def test_switch_model_rewires_image_routing(monkeypatch, tmp_path):
    reset_config()
    _set_vision_config(monkeypatch, model="")

    from kon.llm.models import get_model
    from kon.runtime import ConversationRuntime
    from kon.tools import get_tools
    from kon.tools.read import ReadTool

    tools = get_tools(["read"])
    read_tool = tools[0]
    assert isinstance(read_tool, ReadTool)
    try:
        runtime = ConversationRuntime(
            cwd=str(tmp_path),
            model="gpt-5.6-sol",
            model_provider="openai-codex",
            api_key="sk-test",
            base_url=None,
            thinking_level="low",
            tools=tools,
        )
        runtime.initialize()
        assert read_tool.main_model_supports_images is True

        deepseek = get_model("deepseek-v4-pro", "deepseek")
        assert deepseek is not None
        runtime.switch_model(deepseek)
        assert read_tool.main_model_supports_images is False
    finally:
        read_tool.set_image_routing(vision_delegate=None, main_model_supports_images=None)
