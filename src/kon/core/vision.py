"""
Vision delegate: describe images through a vision-capable model.

Incident background: when the main model has no vision support (e.g. GLM-5 on
the Eva agent), a read tool result containing base64 image data is rejected
at the API level — the whole request 400s, the session breaks, and the
offending turns have to be surgically removed from current.jsonl.

When a vision delegate is configured (``[vision].model`` in config.toml), the
read tool diverts images here instead: the image plus a description prompt is
sent to the delegate, and only the returned text description reaches the main
model. The main model never sees raw image bytes, so vision-less models can
still work with images via the delegate's eyes.
"""

import asyncio
from collections.abc import Sequence

from ..async_utils import OperationCancelledError, await_or_cancel
from ..core.types import ImageContent, Message, StreamError, TextContent, TextPart, UserMessage
from ..llm.base import BaseProvider

DESCRIPTION_PROMPT = """You are describing an image for a coding agent that \
cannot see it. Describe what the image shows, factually and concisely:

- What kind of image it is (screenshot, diagram, photo, chart, error dialog, \
terminal output, etc.)
- Transcribe any visible text exactly, including error messages, file names, \
and code
- For screenshots: the application, window layout, and notable UI elements
- Visual details (colours, shapes, positions) only when they matter

Do not speculate beyond what is visible. Do not add commentary about this
instructions message."""

# Alias documenting intent: the built-in prompt used when no override is
# configured via [vision].description_prompt.
DEFAULT_DESCRIPTION_PROMPT = DESCRIPTION_PROMPT


def resolve_description_prompt(prompt: str | None) -> str:
    """Return the description prompt to send to the vision delegate.

    ``prompt`` carries the ``[vision].description_prompt`` override.
    Empty/None means "use the built-in default". Whitespace-only values are
    treated as empty so a stray blank line in config.toml never produces a
    useless prompt.
    """
    if prompt is not None and prompt.strip():
        return prompt
    return DESCRIPTION_PROMPT


# =================================================================================================
# Vision compaction — in-window base64 redaction
# =================================================================================================
#
# Providers cap how many images a single request may carry (GLM-5.3-Flash on
# the 1M endpoint: ~25). Between text-compaction boundaries every image in
# the window replays in every request, so an agent that runs for days (the
# Eva model) eventually crosses the cap and *every* turn 400s. Text
# compaction won't fire — 25 images are token-cheap — so the session dies
# with most of the context window unused. Vision compaction is the escape:
# once the active window holds more images than ``[vision].max_images``, the
# oldest images are replaced in the LLM context view by the loud placeholder
# below until only ``[vision].keep_last`` remain. The session file keeps the
# base64 (sidecars/shards are untouched) — only what the model sees shrinks.

DEFAULT_REDACTION_NOTICE = """\
[IMAGE REDACTED: {label}]
This image was removed from the conversation context by vision compaction \
to stay under the model's per-request image limit. You can no longer see \
it — do NOT guess at what it showed. If it is needed again, {source} or ask \
the user to re-attach it."""


class _PlaceholderFields(dict[str, str]):
    """Format map that leaves unknown ``{placeholders}`` intact."""

    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def _image_label(image: ImageContent) -> str:
    return image.display_name or image.mime_type or "image"


def _image_source_hint(image: ImageContent) -> str:
    if image.display_name:
        return f"re-read '{image.display_name}' with the read tool"
    return "re-read the image file with the read tool"


def build_redaction_notice(image: ImageContent, notice_override: str | None = None) -> str:
    """The placeholder text substituted for a redacted image.

    ``notice_override`` carries the ``[vision].redaction_notice`` override;
    empty/None means the built-in default. Both support the ``{label}``
    (display name or mime type) and ``{source}`` (how to get it back)
    placeholders — unknown placeholders in an override are left verbatim so
    prose is never silently mangled.
    """
    fields = _PlaceholderFields(label=_image_label(image), source=_image_source_hint(image))
    template = (
        notice_override
        if notice_override and notice_override.strip()
        else (DEFAULT_REDACTION_NOTICE)
    )
    try:
        return template.format_map(fields)
    except (ValueError, KeyError):
        return template


def redacted_content(
    content: list[TextContent | ImageContent],
    indexes: set[int],
    notice_override: str | None = None,
) -> list[TextContent | ImageContent]:
    """Replace the image items at ``indexes`` with redaction placeholders."""
    from ..config import get_config

    if notice_override is None:
        try:
            notice_override = get_config().vision.redaction_notice or None
        except Exception:
            notice_override = None

    new_content: list[TextContent | ImageContent] = []
    for i, item in enumerate(content):
        if i in indexes and isinstance(item, ImageContent):
            new_content.append(TextContent(text=build_redaction_notice(item, notice_override)))
        else:
            new_content.append(item)
    return new_content


def count_images(messages: Sequence[Message]) -> int:
    """How many images the (already-redacted) message view carries."""
    count = 0
    for message in messages:
        content = getattr(message, "content", None)
        if not isinstance(content, list):
            continue
        count += sum(1 for item in content if isinstance(item, ImageContent))
    return count


def build_description_messages(image: ImageContent, prompt: str | None = None) -> list[Message]:
    """Build the single user message sent to the vision delegate."""
    content: list[TextContent | ImageContent] = [
        image,
        TextContent(text=resolve_description_prompt(prompt)),
    ]
    return [UserMessage(content=content)]


async def describe_image(
    provider: BaseProvider,
    image: ImageContent,
    *,
    prompt: str | None = None,
    max_tokens: int | None = None,
    cancel_event: asyncio.Event | None = None,
) -> str:
    """Send the image + description prompt to the vision delegate, return text.

    ``prompt`` overrides the built-in ``DESCRIPTION_PROMPT`` (see
    ``resolve_description_prompt``); it is the hook for the configurable
    ``[vision].description_prompt``.

    If ``cancel_event`` is provided and becomes set during the stream, the
    description is aborted via ``aclose()`` and ``OperationCancelledError`` is
    raised. Callers should propagate that to indicate the user interrupted the
    read.

    Raises ``RuntimeError`` if the stream completes with no text or yields a
    ``StreamError`` — a silent empty description is worse than a loud failure,
    because the caller must know the delegate never actually looked at the
    image (and must not fall back to feeding base64 to a vision-less model).
    """
    describe_messages = build_description_messages(image, prompt)

    stream = await provider.stream(
        describe_messages, system_prompt=None, tools=None, max_tokens=max_tokens
    )

    text_parts: list[str] = []
    stream_error: str | None = None

    async def _drain() -> None:
        nonlocal stream_error
        async for part in stream:
            if isinstance(part, TextPart):
                text_parts.append(part.text)
            elif isinstance(part, StreamError):
                stream_error = part.error

    try:
        drain_task = asyncio.create_task(_drain())
        await await_or_cancel(drain_task, cancel_event)
    except OperationCancelledError:
        await stream.aclose()
        raise

    if stream_error:
        raise RuntimeError(f"Vision delegate stream failed: {stream_error}")

    description = "".join(text_parts).strip()
    if not description:
        raise RuntimeError(
            "Vision delegate stream completed but produced no text. This usually "
            "means the API rejected the request (e.g. the delegate model cannot "
            "process images, or the input was malformed). Check the model and "
            "base_url in your [vision] config."
        )

    return description
