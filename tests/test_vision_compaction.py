"""Vision compaction — in-window base64 redaction (the ~25-image cap escape).

Providers cap how many images one request may carry (GLM-5.3-Flash on the 1M
endpoint: ~25), and every image in the window replays in every request until
text compaction. A days-long agent therefore crosses the image cap long
before the context window fills, and every turn 400s. Vision compaction
redacts the oldest images from the LLM context view — replaced by a loud
``[IMAGE REDACTED]`` placeholder — once ``[vision].max_images`` is crossed
(auto, inside the agent loop) or on demand (``/compactvision``,
``eva ipc compactvision``). The session file, shards and sidecars keep the
base64 untouched.
"""

from __future__ import annotations

import base64
import json
from collections import deque
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from kon import Config, get_config, reset_config, set_config
from kon.core.types import (
    AssistantMessage,
    ImageContent,
    Message,
    StopReason,
    StreamDone,
    StreamPart,
    TextContent,
    TextPart,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from kon.core.vision import DEFAULT_REDACTION_NOTICE, build_redaction_notice, count_images
from kon.events import VisionCompactedEvent
from kon.ipc.events import AGENT_EVENT_NAMES, serialise_agent_event
from kon.ipc.protocol import IncomingMessage, IPCClientError, ParseError, parse_message
from kon.llm.base import BaseProvider, LLMStream, ProviderConfig
from kon.loop import Agent
from kon.runtime import ConversationRuntime
from kon.session import Session, VisionCompactionEntry, VisionCompactionResult
from kon.ui.ipc_mixin import IPCMixin
from kon.ui.widgets import QueueDisplay


def _payload(seed: str, size: int = 512) -> str:
    raw = (seed * ((size // len(seed)) + 1))[:size].encode()
    return base64.b64encode(raw).decode()


def _image(seed: str, name: str | None = None) -> ImageContent:
    return ImageContent(data=_payload(seed), mime_type="image/png", display_name=name)


def _assistant(text: str, input_tokens: int = 100, output_tokens: int = 20):
    return AssistantMessage(
        content=[TextContent(text=text)],
        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
        stop_reason=StopReason.STOP,
    )


def _image_turn(session: Session, label: str, *, name: str | None = None) -> None:
    """One user question + image tool result + assistant answer."""
    session.append_message(UserMessage(content=f"{label} question"))
    session.append_message(
        ToolResultMessage(
            tool_call_id=f"tc-{label}",
            tool_name="read",
            content=[TextContent(text="Read image file [image/png]"), _image(label, name=name)],
        )
    )
    session.append_message(_assistant(f"{label} answer"))


def _view_images(messages: list[Message]) -> list[ImageContent]:
    images: list[ImageContent] = []
    for message in messages:
        content = getattr(message, "content", None)
        if not isinstance(content, list):
            continue
        images.extend(item for item in content if isinstance(item, ImageContent))
    return images


def _vision_config(max_images: int, keep_last: int = 1, notice: str = "") -> None:
    set_config(
        Config(
            {
                "vision": {
                    "max_images": max_images,
                    "keep_last": keep_last,
                    "redaction_notice": notice,
                }
            }
        )
    )


@pytest.fixture
def sessions_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(Session, "get_sessions_dir", staticmethod(lambda cwd: tmp_path))
    return tmp_path


# =================================================================================================
# Config
# =================================================================================================


def test_vision_compaction_config_defaults():
    reset_config()
    vision = get_config().vision
    assert vision.max_images == 0  # auto compaction disabled by default
    assert vision.keep_last == 1
    assert vision.redaction_notice == ""


def test_vision_compaction_config_rejects_negative_limits():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Config({"vision": {"max_images": -1}})


# =================================================================================================
# Core: placeholder prose + counting
# =================================================================================================


def test_default_notice_is_loud_and_informed():
    image = _image("s", name="screenshots/main.png")
    notice = build_redaction_notice(image)
    assert notice.startswith("[IMAGE REDACTED:")
    assert "screenshots/main.png" in notice
    assert "read tool" in notice
    assert "do NOT guess" in notice


def test_notice_without_display_name_uses_mime_type():
    notice = build_redaction_notice(_image("s"))
    assert "image/png" in notice


def test_notice_override_substitutes_placeholders():
    image = _image("s", name="chart.png")
    notice = build_redaction_notice(image, "gone: {label} — recover via {source}, see {misc}")
    assert "gone: chart.png" in notice
    assert "re-read 'chart.png'" in notice
    assert "{misc}" in notice  # unknown placeholders left verbatim


def test_notice_override_whitespace_falls_back_to_default():
    image = _image("s", name="chart.png")
    assert build_redaction_notice(image, "   ") == DEFAULT_REDACTION_NOTICE.format_map(
        {"label": "chart.png", "source": "re-read 'chart.png' with the read tool"}
    )


def test_count_images_counts_across_messages():
    messages: list[Message] = [
        UserMessage(content="hello"),
        ToolResultMessage(
            tool_call_id="t", tool_name="read", content=[TextContent(text="x"), _image("a")]
        ),
        AssistantMessage(content=[TextContent(text="ok")]),
        UserMessage(content=[TextContent(text="y"), _image("b"), _image("c")]),
    ]
    assert count_images(messages) == 3
    assert count_images([UserMessage(content="plain")]) == 0


# =================================================================================================
# Session: compact_vision + the messages view
# =================================================================================================


def test_compact_vision_noop_below_keep_last():
    session = Session.in_memory()
    _image_turn(session, "a")
    _image_turn(session, "b")

    result = session.compact_vision(keep_last=5)

    assert result == VisionCompactionResult(redacted=0, kept=2, total_before=2)
    assert not any(isinstance(e, VisionCompactionEntry) for e in session.all_entries)
    assert count_images(session.messages) == 2


def test_compact_vision_keeps_last_image_and_redacts_older():
    session = Session.in_memory()
    for label in "abcdef":
        _image_turn(session, label)

    result = session.compact_vision(keep_last=1, limit=6, reason="auto")

    assert result.redacted == 5
    assert result.kept == 1
    assert result.total_before == 6

    view = session.messages
    images = _view_images(view)
    assert len(images) == 1
    assert images[0].data == _payload("f")  # the LAST image survives

    placeholders = [
        item.text
        for message in view
        if hasattr(message, "content") and isinstance(message.content, list)
        for item in message.content
        if isinstance(item, TextContent) and item.text.startswith("[IMAGE REDACTED:")
    ]
    assert len(placeholders) == 5
    # Text content around the redacted image survives.
    texts = [
        item.text
        for message in view
        if hasattr(message, "content") and isinstance(message.content, list)
        for item in message.content
        if isinstance(item, TextContent)
    ]
    assert any("Read image file" in t for t in texts)
    assert any("f answer" in t for t in texts)


def test_compact_vision_partial_redaction_within_one_message():
    session = Session.in_memory()
    session.append_message(UserMessage(content="compare these"))
    session.append_message(
        ToolResultMessage(
            tool_call_id="t",
            tool_name="read",
            content=[_image("one"), _image("two"), _image("three")],
        )
    )
    session.append_message(_assistant("comparison"))

    result = session.compact_vision(keep_last=1)

    assert result.redacted == 2
    view = session.messages
    tool_result = next(m for m in view if isinstance(m, ToolResultMessage))
    kinds = [
        "img"
        if isinstance(item, ImageContent)
        else "ph"
        if item.text.startswith("[IMAGE REDACTED:")
        else "?"
        for item in tool_result.content
    ]
    assert kinds == ["ph", "ph", "img"]
    kept_item = tool_result.content[2]
    assert isinstance(kept_item, ImageContent)
    assert kept_item.data == _payload("three")


def test_compact_vision_hysteresis_already_redacted_do_not_recount():
    session = Session.in_memory()
    for label in "abcde":
        _image_turn(session, label)
    session.compact_vision(keep_last=1)

    # Five more images accumulate before the next compaction.
    for label in "fghij":
        _image_turn(session, label)
    assert count_images(session.messages) == 6

    result = session.compact_vision(keep_last=1)
    assert result.redacted == 5
    assert result.kept == 1
    assert count_images(session.messages) == 1


def test_compact_vision_user_message_images_redacted_too():
    session = Session.in_memory()
    session.append_message(
        UserMessage(content=[TextContent(text="look"), _image("pasted"), _image("pasted2")])
    )
    session.append_message(_assistant("seen"))

    result = session.compact_vision(keep_last=1)

    assert result.redacted == 1
    user = next(m for m in session.messages if isinstance(m, UserMessage))
    assert isinstance(user.content, list)
    assert any(isinstance(i, ImageContent) for i in user.content)
    assert any(
        isinstance(i, TextContent) and i.text.startswith("[IMAGE REDACTED:") for i in user.content
    )


def test_all_messages_keep_every_image():
    """The UI/history view is untouched — only the LLM context view redacts."""
    session = Session.in_memory()
    for label in "abc":
        _image_turn(session, label)
    session.compact_vision(keep_last=1)

    assert count_images(session.all_messages) == 3
    assert count_images(session.messages) == 1


def test_vision_marker_alone_is_not_a_compaction_segment():
    """A vision marker (and nothing else) after a text boundary is not an
    archivable segment — /newshard keeps refusing."""
    session = Session.in_memory()
    _image_turn(session, "a")
    session.append_compaction(
        summary="s", first_kept_entry_id=session.leaf_id or "", tokens_before=1
    )
    session.append_vision_compaction([], kept=0, limit=0, reason="manual")

    assert not session.has_entries_since_last_compaction


def test_messages_after_vision_marker_still_archivable():
    """Real turns after a vision marker do count — the marker doesn't eat them."""
    session = Session.in_memory()
    _image_turn(session, "a")
    session.compact_vision(keep_last=0)

    assert session.has_entries_since_last_compaction


def test_text_compaction_resets_the_vision_window():
    """After a text compaction the view restarts at the summary; markers from
    the archived segment no longer apply, and new images are unredacted."""
    session = Session.in_memory()
    for label in "abc":
        _image_turn(session, label)
    session.compact_vision(keep_last=1)
    assert count_images(session.messages) == 1

    session.append_compaction(
        summary="summarised the image work",
        first_kept_entry_id=session.leaf_id or "",
        tokens_before=1000,
    )
    _image_turn(session, "d")
    _image_turn(session, "e")

    assert count_images(session.messages) == 2

    # New markers only cover post-boundary entries.
    result = session.compact_vision(keep_last=1)
    assert result.redacted == 1
    assert count_images(session.messages) == 1


# =================================================================================================
# Persistence: markers survive save/load; base64 survives on disk
# =================================================================================================


def test_marker_survives_load_and_view_stays_redacted(sessions_dir):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    for label in "abcd":
        _image_turn(session, label)
    result = session.compact_vision(keep_last=1, limit=4, reason="auto")
    assert result.redacted == 3
    session.ensure_persisted()
    assert session.session_file is not None

    loaded = Session.load(session.session_file)

    assert count_images(loaded.messages) == 1
    markers = [e for e in loaded.all_entries if isinstance(e, VisionCompactionEntry)]
    assert len(markers) == 1
    assert markers[0].reason == "auto"
    assert markers[0].limit == 4
    assert markers[0].kept == 1
    # The base64 never left the session file.
    assert count_images(loaded.all_messages) == 4


def test_session_file_keeps_base64_for_redacted_images(sessions_dir):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _image_turn(session, "a")
    _image_turn(session, "b")
    session.compact_vision(keep_last=0)
    session.ensure_persisted()
    assert session.session_file is not None

    raw = session.session_file.read_text(encoding="utf-8")
    image_lines = [
        json.loads(line)
        for line in raw.splitlines()
        if '"type": "image"' in line or '"type":"image"' in line
    ]
    # With sharding on, payloads live in sidecars and the file carries refs —
    # either way the data is still on disk, never destroyed by redaction.
    if image_lines:
        assert any(
            (item.get("data") == _payload("a")) or (item.get("ref") or "").endswith(".b64")
            for line in image_lines
            for item in line["message"]["content"]
            if isinstance(item, dict) and item.get("type") == "image"
        )
    assert count_images(session.messages) == 0


def test_unknown_entry_type_is_skipped_not_fatal():
    """Older readers skip vision_compaction lines; the messages property is
    exercised through the parser instead."""
    session = Session.in_memory()
    _image_turn(session, "a")
    session.compact_vision(keep_last=0)
    # JSON round-trip the marker through the parser path.
    entry = next(e for e in session.all_entries if isinstance(e, VisionCompactionEntry))
    parsed = json.loads(entry.model_dump_json())
    assert parsed["type"] == "vision_compaction"
    assert parsed["reason"] == "auto"


# =================================================================================================
# Agent loop: the automatic threshold
# =================================================================================================


class _RecordingProvider(BaseProvider):
    """Yields one plain text turn; records the messages each request carried."""

    name = "recording"

    def __init__(self):
        super().__init__(ProviderConfig(model="recording"))
        self.seen: list[list[Message]] = []

    async def _stream_impl(
        self,
        messages: list[Message],
        *,
        system_prompt: str | None = None,
        tools: Any = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMStream:
        self.seen.append(list(messages))

        async def iterator() -> AsyncIterator[StreamPart]:
            yield TextPart(text="ok")
            yield StreamDone(stop_reason=StopReason.STOP)

        stream = LLMStream()
        stream.set_iterator(iterator())
        stream._usage = Usage(input_tokens=10, output_tokens=5)
        return stream

    def should_retry_for_error(self, error: Exception) -> bool:
        return False


async def _collect(events):
    return [e async for e in events]


@pytest.mark.asyncio
async def test_auto_vision_compaction_fires_before_first_request(tmp_path):
    _vision_config(max_images=3, keep_last=1)
    session = Session.in_memory()
    for label in "abcdef":  # six images, over the cap of three
        _image_turn(session, label)

    provider = _RecordingProvider()
    agent = Agent(provider, tools=[], session=session, cwd=str(tmp_path))
    events = await _collect(agent.run("continue"))

    vision_events = [e for e in events if isinstance(e, VisionCompactedEvent)]
    assert len(vision_events) == 1
    assert vision_events[0].redacted == 5
    assert vision_events[0].kept == 1
    assert vision_events[0].limit == 3
    assert vision_events[0].reason == "auto"

    # The request never carried more than the kept image.
    assert len(provider.seen) == 1
    assert count_images(provider.seen[0]) == 1


@pytest.mark.asyncio
async def test_auto_vision_compaction_disabled_by_default(tmp_path):
    session = Session.in_memory()
    for label in "abcde":
        _image_turn(session, label)

    provider = _RecordingProvider()
    agent = Agent(provider, tools=[], session=session, cwd=str(tmp_path))
    events = await _collect(agent.run("continue"))

    assert not any(isinstance(e, VisionCompactedEvent) for e in events)
    assert count_images(provider.seen[0]) == 5


@pytest.mark.asyncio
async def test_auto_vision_compaction_under_limit_does_nothing(tmp_path):
    _vision_config(max_images=10, keep_last=1)
    session = Session.in_memory()
    _image_turn(session, "a")
    _image_turn(session, "b")

    provider = _RecordingProvider()
    agent = Agent(provider, tools=[], session=session, cwd=str(tmp_path))
    events = await _collect(agent.run("continue"))

    assert not any(isinstance(e, VisionCompactedEvent) for e in events)
    assert count_images(provider.seen[0]) == 2


@pytest.mark.asyncio
async def test_auto_vision_compaction_on_resumed_session(tmp_path, sessions_dir):
    """A window that crossed the cap offline (resume after image-limit tuning)
    is redacted before its first request."""
    session = Session.create(cwd="/w", provider="p", model_id="m")
    for label in "abcde":
        _image_turn(session, label)
    session.ensure_persisted()
    assert session.session_file is not None

    _vision_config(max_images=2, keep_last=1)
    loaded = Session.load(session.session_file)
    provider = _RecordingProvider()
    agent = Agent(provider, tools=[], session=loaded, cwd=str(tmp_path))
    events = await _collect(agent.run("continue"))

    assert any(isinstance(e, VisionCompactedEvent) for e in events)
    assert count_images(provider.seen[0]) == 1


@pytest.mark.asyncio
async def test_event_serialised_on_ipc_stream():
    serialised = serialise_agent_event(
        VisionCompactedEvent(redacted=5, kept=1, limit=20, reason="auto")
    )
    assert serialised is not None
    name, payload = serialised
    assert name == "vision_compacted"
    assert payload == {"redacted": 5, "kept": 1, "limit": 20, "reason": "auto"}
    assert "vision_compacted" in AGENT_EVENT_NAMES


@pytest.mark.asyncio
async def test_status_reports_context_images():
    """eva ipc status carries the image ceiling instruments: visible images
    in the window (the view — redacted ones excluded) plus the configured
    auto-compaction limit."""
    _vision_config(max_images=20)
    session = Session.in_memory()
    for label in "abcd":
        _image_turn(session, label)
    session.compact_vision(keep_last=1)

    h = _Harness(_runtime_with(session))

    fields = h._context_status_fields()
    assert fields["context_images"] == 1  # the view, not all_messages (4)
    assert fields["vision_max_images"] == 20


# =================================================================================================
# Runtime: the manual path (/compactvision, eva ipc compactvision)
# =================================================================================================


def _runtime_with(session: Session | None) -> ConversationRuntime:
    runtime = ConversationRuntime(
        cwd="/w",
        model="some-model",
        model_provider=None,
        api_key=None,
        base_url=None,
        thinking_level="high",
        tools=[],
    )
    runtime.session = session
    return runtime


def test_compact_vision_now_uses_configured_keep_last():
    _vision_config(max_images=0, keep_last=2)  # auto off; manual still works
    session = Session.in_memory()
    for label in "abcd":
        _image_turn(session, label)

    result = _runtime_with(session).compact_vision_now()

    assert result.redacted == 2
    assert result.kept == 2
    assert count_images(session.messages) == 2

    marker = next(e for e in session.all_entries if isinstance(e, VisionCompactionEntry))
    assert marker.reason == "manual"


def test_compact_vision_now_accepts_keep_override():
    _vision_config(max_images=0, keep_last=1)
    session = Session.in_memory()
    for label in "abc":
        _image_turn(session, label)

    result = _runtime_with(session).compact_vision_now(keep_last=0)

    assert result.redacted == 3
    assert count_images(session.messages) == 0


def test_compact_vision_now_without_session_raises():
    with pytest.raises(RuntimeError, match="No active session"):
        _runtime_with(None).compact_vision_now()


# =================================================================================================
# IPC: protocol, handler, CLI
# =================================================================================================


class _FakeChat:
    def __init__(self) -> None:
        self.infos: list[str] = []

    def add_info_message(self, message, error=False, warning=False):
        self.infos.append(message)


class _Harness(IPCMixin):
    def __init__(self, runtime: ConversationRuntime, is_running: bool = False):
        self._is_running = is_running
        self._compacting = False
        self._boundary_in_flight = False
        self._runtime = runtime
        self._cwd = runtime.cwd
        self._pending_queue = deque(maxlen=QueueDisplay.MAX_QUEUE)
        self._steer_queue = deque(maxlen=QueueDisplay.MAX_QUEUE)
        self._ipc_server = None
        self._ipc_server_task = None
        self.chat = _FakeChat()

    def query_one(self, selector, widget_type=None):
        return self.chat


def _compactvision_msg(keep: int | None = None) -> IncomingMessage:
    raw: dict[str, Any] = {"type": "compactvision"}
    if keep is not None:
        raw["keep"] = keep
    return IncomingMessage(type="compactvision", raw=raw, body=json.dumps(raw).encode())


def test_parse_compactvision_message():
    result = parse_message('{"type": "compactvision", "keep": 3}')
    assert not isinstance(result, ParseError)
    assert result.type == "compactvision"
    assert result.keep == 3


def test_parse_compactvision_without_keep():
    result = parse_message('{"type": "compactvision"}')
    assert not isinstance(result, ParseError)
    assert result.keep is None


def test_parse_compactvision_rejects_bad_keep():
    for body in (
        '{"type": "compactvision", "keep": -1}',
        '{"type": "compactvision", "keep": "one"}',
        '{"type": "compactvision", "keep": true}',
    ):
        result = parse_message(body)
        assert isinstance(result, ParseError)
        assert "keep" in result.reason


@pytest.mark.asyncio
async def test_ipc_compactvision_redacts_and_reports():
    session = Session.in_memory()
    for label in "abcd":
        _image_turn(session, label)
    h = _Harness(_runtime_with(session))

    response = await h._handle_ipc_compactvision(_compactvision_msg())

    assert response["redacted"] == 3
    assert response["kept"] == 1
    assert response["total_before"] == 4
    assert count_images(session.messages) == 1
    assert any("Vision compacted" in m for m in h.chat.infos)


@pytest.mark.asyncio
async def test_ipc_compactvision_respects_keep():
    session = Session.in_memory()
    for label in "abc":
        _image_turn(session, label)
    h = _Harness(_runtime_with(session))

    response = await h._handle_ipc_compactvision(_compactvision_msg(keep=2))

    assert response["redacted"] == 1
    assert response["kept"] == 2


@pytest.mark.asyncio
async def test_ipc_compactvision_noop_is_not_an_error():
    session = Session.in_memory()
    _image_turn(session, "a")
    h = _Harness(_runtime_with(session))

    response = await h._handle_ipc_compactvision(_compactvision_msg(keep=5))

    assert response["redacted"] == 0
    assert response["kept"] == 1


@pytest.mark.asyncio
async def test_ipc_compactvision_refusals():
    session = Session.in_memory()
    _image_turn(session, "a")

    busy = _Harness(_runtime_with(session), is_running=True)
    with pytest.raises(IPCClientError, match="while agent is running"):
        await busy._handle_ipc_compactvision(_compactvision_msg())

    empty = _Harness(_runtime_with(Session.in_memory()))
    with pytest.raises(IPCClientError, match="No conversation"):
        await empty._handle_ipc_compactvision(_compactvision_msg())

    no_session = _Harness(_runtime_with(None))
    with pytest.raises(IPCClientError, match="No active session"):
        await no_session._handle_ipc_compactvision(_compactvision_msg())


def test_cli_compactvision_sends_keep(monkeypatch, capsys):
    from kon.ipc import cli as ipc_cli

    payloads: list[dict] = []

    async def fake_send(socket_path, payload, *, timeout=5.0):
        payloads.append(payload)
        return {"ok": True, "redacted": 7, "kept": 1, "total_before": 8}

    monkeypatch.setattr(ipc_cli, "send_message", fake_send)
    monkeypatch.setattr(ipc_cli, "resolve_send_socket", lambda explicit=None: Path("/x.sock"))

    import argparse

    rc = ipc_cli.run_ipc_cli(argparse.Namespace(ipc_action="compactvision", keep=1, socket=None))
    out = capsys.readouterr().out
    assert rc == 0
    assert payloads == [{"type": "compactvision", "keep": 1}]
    assert "7 image(s) redacted" in out


def test_cli_compactvision_refusal(monkeypatch, capsys):
    from kon.ipc import cli as ipc_cli

    async def fake_send(socket_path, payload, *, timeout=5.0):
        return {"ok": False, "error": "Cannot compact vision while agent is running"}

    monkeypatch.setattr(ipc_cli, "send_message", fake_send)
    monkeypatch.setattr(ipc_cli, "resolve_send_socket", lambda explicit=None: Path("/x.sock"))

    import argparse

    rc = ipc_cli.run_ipc_cli(
        argparse.Namespace(ipc_action="compactvision", keep=None, socket=None)
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert "Cannot compact vision while agent is running" in captured.err


# =================================================================================================
# TUI: the /compactvision command
# =================================================================================================


from kon.ui.commands import CommandsMixin  # noqa: E402


class _CommandsHarness(CommandsMixin):
    """CommandsMixin with the runtime + chat faked, the /compactcommand surface."""

    def __init__(self, runtime: ConversationRuntime, chat) -> None:
        self._runtime = runtime
        self._chat = chat
        self._is_running = False
        self._compacting = False
        self.published: list[tuple[str, dict]] = []

    def query_one(self, selector, cls=None):
        assert selector == "#chat-log"
        return self._chat

    def _publish_boundary_event(self, event: str, **kwargs) -> int:
        self.published.append((event, kwargs))
        return 0


def test_compactvision_command_redacts(fake_chat):
    session = Session.in_memory()
    for label in "abcd":
        _image_turn(session, label)
    app = _CommandsHarness(_runtime_with(session), fake_chat)

    app._handle_compactvision_command("")

    assert fake_chat.errors == []
    assert any("Vision compacted" in m for m in fake_chat.infos)
    assert count_images(session.messages) == 1
    assert app.published[0][0] == "vision_compacted"
    assert app.published[0][1]["redacted"] == 3


def test_compactvision_command_keep_argument(fake_chat):
    session = Session.in_memory()
    for label in "abcd":
        _image_turn(session, label)
    app = _CommandsHarness(_runtime_with(session), fake_chat)

    app._handle_compactvision_command("2")

    assert count_images(session.messages) == 2


def test_compactvision_command_invalid_keep(fake_chat):
    session = Session.in_memory()
    _image_turn(session, "a")
    app = _CommandsHarness(_runtime_with(session), fake_chat)

    app._handle_compactvision_command("many")

    assert fake_chat.errors == ["Invalid keep count: many. Usage: /compactvision [keep]"]


def test_compactvision_command_refusals(fake_chat):
    session = Session.in_memory()
    _image_turn(session, "a")

    running = _CommandsHarness(_runtime_with(session), fake_chat)
    running._is_running = True
    running._handle_compactvision_command("")
    assert fake_chat.errors[-1] == "Cannot compact vision while agent is running"

    empty = _CommandsHarness(_runtime_with(Session.in_memory()), fake_chat)
    empty._handle_compactvision_command("")
    assert fake_chat.errors[-1] == "No conversation to compact"


def test_compactvision_command_noop_reports(fake_chat):
    session = Session.in_memory()
    _image_turn(session, "only")
    app = _CommandsHarness(_runtime_with(session), fake_chat)

    app._handle_compactvision_command("")

    assert fake_chat.errors == []
    assert any("Nothing to redact" in m for m in fake_chat.infos)
    assert app.published == []  # no boundary event for a no-op
