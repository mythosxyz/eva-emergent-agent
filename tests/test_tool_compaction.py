"""Tool call compaction — in-window tool output redaction.

Tool outputs are the text equivalent of base64 images: huge, replayed in
every request until text compaction, and mostly needed once. A days-long
agent's context therefore fills with stale tool output long before the
conversation itself warrants a summary — and text compaction is the
sledgehammer (it discards the conversation too and spends an LLM call).
Tool call compaction redacts the oldest tool results from the LLM context
view — replaced by a loud ``[TOOL OUTPUT REDACTED]`` pointer — once
``[tool_compaction].max_chars`` live tool-result chars are crossed (auto,
inside the agent loop, before the request) or on demand (``/compacttools``,
``eva ipc compacttools``). The session file, shards and the chat history
keep the verbatim output untouched.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from kon import Config, get_config, reset_config, set_config
from kon.core.tool_compaction import (
    DEFAULT_TOOL_REDACTION_NOTICE,
    build_tool_redaction_notice,
    count_tool_chars,
)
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
from kon.events import ToolCompactedEvent
from kon.ipc.events import AGENT_EVENT_NAMES, serialise_agent_event
from kon.ipc.protocol import IncomingMessage, IPCClientError, ParseError, parse_message
from kon.llm.base import BaseProvider, LLMStream, ProviderConfig
from kon.loop import Agent
from kon.runtime import ConversationRuntime
from kon.session import Session, ToolCompactionEntry, ToolCompactionResult
from kon.ui.ipc_mixin import IPCMixin
from kon.ui.widgets import QueueDisplay


def _payload(size: int) -> str:
    return "x" * size


def _assistant(text: str, input_tokens: int = 100, output_tokens: int = 20):
    return AssistantMessage(
        content=[TextContent(text=text)],
        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
        stop_reason=StopReason.STOP,
    )


def _tool_turn(session: Session, label: str, *, size: int = 3000, tool: str = "read") -> None:
    """One user question + heavy tool result + assistant answer."""
    session.append_message(UserMessage(content=f"{label} question"))
    session.append_message(
        ToolResultMessage(
            tool_call_id=f"tc-{label}", tool_name=tool, content=[TextContent(text=_payload(size))]
        )
    )
    session.append_message(_assistant(f"{label} answer"))


def _view_tool_results(messages: list[Message]) -> list[ToolResultMessage]:
    return [m for m in messages if isinstance(m, ToolResultMessage)]


def _first_text(message: ToolResultMessage) -> str:
    """Text of the first content item ("" for images) — pyright-safe."""
    item = message.content[0]
    return item.text if isinstance(item, TextContent) else ""


def _tool_config(
    max_chars: int, keep_last: int = 10, min_chars: int = 2000, notice: str = ""
) -> None:
    set_config(
        Config(
            {
                "tool_compaction": {
                    "max_chars": max_chars,
                    "keep_last": keep_last,
                    "min_chars": min_chars,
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


def test_tool_compaction_config_defaults():
    reset_config()
    tc = get_config().tool_compaction
    assert tc.max_chars == 0  # auto compaction disabled by default
    assert tc.keep_last == 10
    assert tc.min_chars == 2000
    assert tc.redaction_notice == ""


def test_tool_compaction_config_rejects_negative_limits():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Config({"tool_compaction": {"max_chars": -1}})
    with pytest.raises(ValidationError):
        Config({"tool_compaction": {"keep_last": -1}})
    with pytest.raises(ValidationError):
        Config({"tool_compaction": {"min_chars": -1}})


# =================================================================================================
# Core: pointer prose + counting
# =================================================================================================


def test_default_pointer_is_loud_and_names_recovery():
    notice = build_tool_redaction_notice("bash", 12000)
    assert notice.startswith("[TOOL OUTPUT REDACTED: bash result, ~12,000 chars removed]")
    assert "do not guess" in notice.lower()
    assert "re-run" in notice
    assert "session transcript" in notice


def test_pointer_zero_and_unknown_tool():
    assert "~0" in build_tool_redaction_notice("", 0)
    assert "[TOOL OUTPUT REDACTED: tool result" in build_tool_redaction_notice("", 5)


def test_pointer_override_substitutes_placeholders():
    notice = build_tool_redaction_notice("grep", 2500, "gone: {tool} lost {chars} — see {misc}")
    assert "gone: grep lost ~2,500" in notice
    assert "{misc}" in notice  # unknown placeholders left verbatim


def test_pointer_override_whitespace_falls_back_to_default():
    assert build_tool_redaction_notice("read", 10, "   ") == (
        DEFAULT_TOOL_REDACTION_NOTICE.format_map(
            {"tool": "read", "chars": "~10", "tool_or": "x"}
        ).replace("{tool_or}", "")
    )


def test_count_tool_chars_only_counts_tool_results():
    big = _payload(5000)
    messages: list[Message] = [
        UserMessage(content=big),  # user text doesn't count
        ToolResultMessage(tool_call_id="t", tool_name="read", content=[TextContent(text=big)]),
        _assistant(big),
        ToolResultMessage(tool_call_id="t2", tool_name="bash", content=[]),
    ]
    assert count_tool_chars(messages) == 5000


# =================================================================================================
# Session: compact_tools + the messages view
# =================================================================================================


def test_compact_tools_noop_below_keep_last():
    session = Session.in_memory()
    _tool_turn(session, "a")
    _tool_turn(session, "b")

    result = session.compact_tools(keep_last=5, min_chars=2000)

    assert result == ToolCompactionResult(
        redacted=0, kept=2, total_before=2, chars_before=6000, chars_redacted=0
    )
    assert not any(isinstance(e, ToolCompactionEntry) for e in session.all_entries)
    assert count_tool_chars(session.messages) == 6000


def test_compact_tools_keeps_last_result_and_redacts_older():
    session = Session.in_memory()
    for label in "abcdef":
        _tool_turn(session, label)

    result = session.compact_tools(keep_last=1, min_chars=0, limit=1000, reason="auto")

    assert result.redacted == 5
    assert result.kept == 1
    assert result.total_before == 6
    assert result.chars_redacted == 5 * 3000

    view = _view_tool_results(session.messages)
    assert len(view) == 6  # messages stay (tool roles must match their calls)
    live = [m for m in view if len(_first_text(m)) == 3000]
    pointers = [m for m in view if _first_text(m).startswith("[TOOL OUTPUT REDACTED:")]
    assert len(live) == 1
    assert len(pointers) == 5
    # The conversation text around the results survives.
    texts = [m.content for m in session.messages if isinstance(m, UserMessage)]
    assert any("a question" in t for t in texts)
    answers = [
        "".join(p.text for p in m.content if isinstance(p, TextContent))
        for m in session.messages
        if isinstance(m, AssistantMessage)
    ]
    assert any("f answer" in t for t in answers)


def test_compact_tools_min_chars_spares_small_results():
    session = Session.in_memory()
    _tool_turn(session, "small", size=200)
    _tool_turn(session, "big1", size=3000)
    _tool_turn(session, "big2", size=3000)

    result = session.compact_tools(keep_last=1, min_chars=2000)

    # Only the big results are occurrences; the small one stays live forever.
    assert result.total_before == 2
    assert result.redacted == 1
    view = _view_tool_results(session.messages)
    sizes = [len(_first_text(m)) for m in view]
    assert 200 in sizes  # small result untouched
    assert 3000 in sizes  # last big result live
    assert any(_first_text(m).startswith("[TOOL OUTPUT REDACTED:") for m in view)


def test_compact_tools_pointer_keeps_tool_identity_fields():
    session = Session.in_memory()
    _tool_turn(session, "a")
    _tool_turn(session, "b")

    session.compact_tools(keep_last=0, min_chars=0)

    first = _view_tool_results(session.messages)[0]
    assert first.tool_name == "read"
    assert first.tool_call_id == "tc-a"
    assert "read" in _first_text(first)


def test_compact_tools_hysteresis_already_redacted_do_not_recount():
    session = Session.in_memory()
    for label in "abcde":
        _tool_turn(session, label)
    session.compact_tools(keep_last=1, min_chars=0)

    # Five more heavy results accumulate before the next compaction.
    for label in "fghij":
        _tool_turn(session, label)

    result = session.compact_tools(keep_last=1, min_chars=0)
    assert result.redacted == 5
    assert result.kept == 1
    live = [
        m
        for m in _view_tool_results(session.messages)
        if not _first_text(m).startswith("[TOOL OUTPUT REDACTED:")
    ]
    assert len(live) == 1


def test_all_messages_keep_every_output():
    """The UI/history view is untouched — only the LLM context view redacts."""
    session = Session.in_memory()
    for label in "abc":
        _tool_turn(session, label)
    session.compact_tools(keep_last=1, min_chars=0)

    assert count_tool_chars(session.all_messages) == 9000
    assert count_tool_chars(session.messages) == 3000 + 2 * len(
        "[TOOL OUTPUT REDACTED: read result, ~3,000 chars removed]\nThis tool output was "
        "removed from the conversation context by tool call compaction to keep the context "
        "small. It is preserved verbatim in the session transcript. Do NOT guess at what it "
        "contained — if you need it again, re-run the call (re-read the file, re-run the "
        "command) or consult the session history."
    )


def test_tool_marker_alone_is_not_a_compaction_segment():
    session = Session.in_memory()
    _tool_turn(session, "a")
    session.append_compaction(
        summary="s", first_kept_entry_id=session.leaf_id or "", tokens_before=1
    )
    session.append_tool_compaction([], kept=0, limit=0, chars_redacted=0, reason="manual")

    assert not session.has_entries_since_last_compaction


def test_messages_after_tool_marker_still_archivable():
    session = Session.in_memory()
    _tool_turn(session, "a")
    session.compact_tools(keep_last=0, min_chars=0)

    assert session.has_entries_since_last_compaction


def test_text_compaction_resets_the_tool_window():
    session = Session.in_memory()
    for label in "abc":
        _tool_turn(session, label)
    session.compact_tools(keep_last=1, min_chars=0)
    assert count_tool_chars(session.messages) < 9000

    session.append_compaction(
        summary="summarised the tool work",
        first_kept_entry_id=session.leaf_id or "",
        tokens_before=1000,
    )
    _tool_turn(session, "d")
    _tool_turn(session, "e")

    # Markers from the archived segment no longer apply.
    view = _view_tool_results(session.messages)
    live = [m for m in view if len(_first_text(m)) == 3000]
    assert len(live) == 2

    result = session.compact_tools(keep_last=1, min_chars=0)
    assert result.redacted == 1


def test_tool_and_vision_compaction_coexist():
    """A tool-redacted result takes its images out of the view too; a
    vision-redacted result keeps its text live for tool compaction."""
    session = Session.in_memory()
    session.append_message(UserMessage(content="go"))
    session.append_message(
        ToolResultMessage(
            tool_call_id="t1",
            tool_name="read",
            content=[
                TextContent(text=_payload(3000)),
                ImageContent(data="aGk=", mime_type="image/png", display_name="one.png"),
            ],
        )
    )
    session.append_message(_assistant("ok"))
    session.append_message(
        ToolResultMessage(
            tool_call_id="t2",
            tool_name="read",
            content=[
                TextContent(text=_payload(3000)),
                ImageContent(data="aGk=", mime_type="image/png", display_name="two.png"),
            ],
        )
    )
    session.append_message(_assistant("ok2"))

    session.compact_vision(keep_last=1)
    session.compact_tools(keep_last=1, min_chars=0)

    view = _view_tool_results(session.messages)
    # The older result is fully pointered (its vision-redacted content never
    # materialises — the tool marker replaces the whole list).
    assert _first_text(view[0]).startswith("[TOOL OUTPUT REDACTED:")
    # The kept result: text still live, kept image still visible.
    assert _first_text(view[1]) == _payload(3000)
    assert isinstance(view[1].content[1], ImageContent)


def test_auto_threshold_recomputes_view_chars_not_raw():
    """count_tool_chars must see the redacted view, not all_messages."""
    from kon.core.tool_compaction import count_tool_chars as count

    session = Session.in_memory()
    for label in "abc":
        _tool_turn(session, label)
    session.compact_tools(keep_last=1, min_chars=0)

    assert count(session.all_messages) == 9000
    assert count(session.messages) < 9000


# =================================================================================================
# Persistence: markers survive save/load; output survives on disk
# =================================================================================================


def test_marker_survives_load_and_view_stays_redacted(sessions_dir):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    for label in "abcd":
        _tool_turn(session, label)
    result = session.compact_tools(keep_last=1, min_chars=0, limit=1000, reason="auto")
    assert result.redacted == 3
    session.ensure_persisted()
    assert session.session_file is not None

    loaded = Session.load(session.session_file)

    markers = [e for e in loaded.all_entries if isinstance(e, ToolCompactionEntry)]
    assert len(markers) == 1
    assert markers[0].reason == "auto"
    assert markers[0].limit == 1000
    assert markers[0].kept == 1
    assert markers[0].chars_redacted == 3 * 3000
    # The verbatim output never left the session file.
    assert count_tool_chars(loaded.all_messages) == 4 * 3000
    live = [
        m
        for m in _view_tool_results(loaded.messages)
        if not _first_text(m).startswith("[TOOL OUTPUT REDACTED:")
    ]
    assert len(live) == 1


def test_session_file_keeps_verbatim_output_for_redacted_results(sessions_dir):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _tool_turn(session, "a")
    _tool_turn(session, "b")
    session.compact_tools(keep_last=0, min_chars=0)
    session.ensure_persisted()
    assert session.session_file is not None

    raw = session.session_file.read_text(encoding="utf-8")
    tool_lines = [
        json.loads(line)
        for line in raw.splitlines()
        if '"role": "tool_result"' in line or '"role":"tool_result"' in line
    ]
    assert len(tool_lines) == 2
    texts = [
        item["text"]
        for line in tool_lines
        for item in line["message"]["content"]
        if isinstance(item, dict) and item.get("type") == "text"
    ]
    assert any(t == _payload(3000) for t in texts)  # verbatim, not pointers


def test_marker_roundtrips_through_json():
    session = Session.in_memory()
    _tool_turn(session, "a")
    session.compact_tools(keep_last=0, min_chars=0)
    entry = next(e for e in session.all_entries if isinstance(e, ToolCompactionEntry))
    parsed = json.loads(entry.model_dump_json())
    assert parsed["type"] == "tool_compaction"
    assert parsed["reason"] == "auto"
    assert parsed["redacted"][0]["entry_id"]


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
async def test_auto_tool_compaction_fires_before_first_request(tmp_path):
    _tool_config(max_chars=3000, keep_last=1, min_chars=0)
    session = Session.in_memory()
    for label in "abcdef":  # six heavy results, over the 3000-char budget
        _tool_turn(session, label)

    provider = _RecordingProvider()
    agent = Agent(provider, tools=[], session=session, cwd=str(tmp_path))
    events = await _collect(agent.run("continue"))

    tool_events = [e for e in events if isinstance(e, ToolCompactedEvent)]
    assert len(tool_events) == 1
    assert tool_events[0].redacted == 5
    assert tool_events[0].kept == 1
    assert tool_events[0].limit == 3000
    assert tool_events[0].chars_redacted == 5 * 3000
    assert tool_events[0].reason == "auto"

    # The request never carried more than the kept result + pointers.
    assert len(provider.seen) == 1
    assert count_tool_chars(provider.seen[0]) < 3000 + 5 * 500


@pytest.mark.asyncio
async def test_auto_tool_compaction_disabled_by_default(tmp_path):
    reset_config()
    session = Session.in_memory()
    for label in "abcde":
        _tool_turn(session, label)

    provider = _RecordingProvider()
    agent = Agent(provider, tools=[], session=session, cwd=str(tmp_path))
    events = await _collect(agent.run("continue"))

    assert not any(isinstance(e, ToolCompactedEvent) for e in events)
    assert count_tool_chars(provider.seen[0]) == 5 * 3000


@pytest.mark.asyncio
async def test_auto_tool_compaction_under_limit_does_nothing(tmp_path):
    _tool_config(max_chars=100000, keep_last=1, min_chars=0)
    session = Session.in_memory()
    _tool_turn(session, "a")
    _tool_turn(session, "b")

    provider = _RecordingProvider()
    agent = Agent(provider, tools=[], session=session, cwd=str(tmp_path))
    events = await _collect(agent.run("continue"))

    assert not any(isinstance(e, ToolCompactedEvent) for e in events)
    assert count_tool_chars(provider.seen[0]) == 6000


@pytest.mark.asyncio
async def test_auto_tool_compaction_respects_min_chars(tmp_path):
    _tool_config(max_chars=100, keep_last=0, min_chars=2000)
    session = Session.in_memory()
    _tool_turn(session, "small", size=200)  # below min_chars: never redacted

    provider = _RecordingProvider()
    agent = Agent(provider, tools=[], session=session, cwd=str(tmp_path))
    events = await _collect(agent.run("continue"))

    # Trigger fires (chars over budget) but nothing is redactable → no event.
    assert not any(isinstance(e, ToolCompactedEvent) for e in events)


@pytest.mark.asyncio
async def test_auto_tool_compaction_on_resumed_session(tmp_path, sessions_dir):
    """A window that crossed the budget offline (resume after tuning) is
    redacted before its first request."""
    session = Session.create(cwd="/w", provider="p", model_id="m")
    for label in "abcde":
        _tool_turn(session, label)
    session.ensure_persisted()
    assert session.session_file is not None

    _tool_config(max_chars=3000, keep_last=1, min_chars=0)
    loaded = Session.load(session.session_file)
    provider = _RecordingProvider()
    agent = Agent(provider, tools=[], session=loaded, cwd=str(tmp_path))
    events = await _collect(agent.run("continue"))

    assert any(isinstance(e, ToolCompactedEvent) for e in events)


@pytest.mark.asyncio
async def test_event_serialised_on_ipc_stream():
    serialised = serialise_agent_event(
        ToolCompactedEvent(redacted=5, kept=1, limit=150000, chars_redacted=15000, reason="auto")
    )
    assert serialised is not None
    name, payload = serialised
    assert name == "tool_compacted"
    assert payload == {
        "redacted": 5,
        "kept": 1,
        "limit": 150000,
        "chars_redacted": 15000,
        "reason": "auto",
    }
    assert "tool_compacted" in AGENT_EVENT_NAMES


@pytest.mark.asyncio
async def test_status_reports_context_tool_chars():
    """eva ipc status carries the tool-output instruments: live tool-result
    chars in the window (the view) plus the configured auto-compaction budget."""
    _tool_config(max_chars=150000)
    session = Session.in_memory()
    for label in "abcd":
        _tool_turn(session, label)
    session.compact_tools(keep_last=1, min_chars=0)

    h = _Harness(_runtime_with(session))

    fields = h._context_status_fields()
    # The view (kept result + pointers), strictly below the raw history.
    assert fields["context_tool_chars"] == count_tool_chars(session.messages)
    assert fields["context_tool_chars"] < count_tool_chars(session.all_messages)
    assert fields["tool_compaction_max_chars"] == 150000


# =================================================================================================
# Runtime: the manual path (/compacttools, eva ipc compacttools)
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


def test_compact_tools_now_uses_configured_keep_last():
    _tool_config(max_chars=0, keep_last=2, min_chars=0)  # auto off; manual still works
    session = Session.in_memory()
    for label in "abcd":
        _tool_turn(session, label)

    result = _runtime_with(session).compact_tools_now()

    assert result.redacted == 2
    assert result.kept == 2
    live = [
        m
        for m in _view_tool_results(session.messages)
        if not _first_text(m).startswith("[TOOL OUTPUT REDACTED:")
    ]
    assert len(live) == 2

    marker = next(e for e in session.all_entries if isinstance(e, ToolCompactionEntry))
    assert marker.reason == "manual"


def test_compact_tools_now_accepts_keep_override():
    _tool_config(max_chars=0, keep_last=1, min_chars=0)
    session = Session.in_memory()
    for label in "abc":
        _tool_turn(session, label)

    result = _runtime_with(session).compact_tools_now(keep_last=0)

    assert result.redacted == 3
    live = [
        m
        for m in _view_tool_results(session.messages)
        if not _first_text(m).startswith("[TOOL OUTPUT REDACTED:")
    ]
    assert live == []


def test_compact_tools_now_without_session_raises():
    with pytest.raises(RuntimeError, match="No active session"):
        _runtime_with(None).compact_tools_now()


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


def _compacttools_msg(keep: int | None = None) -> IncomingMessage:
    raw: dict[str, Any] = {"type": "compacttools"}
    if keep is not None:
        raw["keep"] = keep
    return IncomingMessage(type="compacttools", raw=raw, body=json.dumps(raw).encode())


def test_parse_compacttools_message():
    result = parse_message('{"type": "compacttools", "keep": 3}')
    assert not isinstance(result, ParseError)
    assert result.type == "compacttools"
    assert result.keep == 3


def test_parse_compacttools_without_keep():
    result = parse_message('{"type": "compacttools"}')
    assert not isinstance(result, ParseError)
    assert result.keep is None


def test_parse_compacttools_rejects_bad_keep():
    for body in (
        '{"type": "compacttools", "keep": -1}',
        '{"type": "compacttools", "keep": "one"}',
        '{"type": "compacttools", "keep": true}',
    ):
        result = parse_message(body)
        assert isinstance(result, ParseError)
        assert "keep" in result.reason


@pytest.mark.asyncio
async def test_ipc_compacttools_redacts_and_reports():
    _tool_config(max_chars=0, keep_last=1, min_chars=0)
    session = Session.in_memory()
    for label in "abcd":
        _tool_turn(session, label)
    h = _Harness(_runtime_with(session))

    response = await h._handle_ipc_compacttools(_compacttools_msg())

    assert response["redacted"] == 3
    assert response["kept"] == 1
    assert response["total_before"] == 4
    assert response["chars_redacted"] == 3 * 3000
    live = [
        m
        for m in _view_tool_results(session.messages)
        if not _first_text(m).startswith("[TOOL OUTPUT REDACTED:")
    ]
    assert len(live) == 1
    assert any("Tool compacted" in m for m in h.chat.infos)


@pytest.mark.asyncio
async def test_ipc_compacttools_respects_keep():
    _tool_config(max_chars=0, keep_last=1, min_chars=0)
    session = Session.in_memory()
    for label in "abc":
        _tool_turn(session, label)
    h = _Harness(_runtime_with(session))

    response = await h._handle_ipc_compacttools(_compacttools_msg(keep=2))

    assert response["redacted"] == 1
    assert response["kept"] == 2


@pytest.mark.asyncio
async def test_ipc_compacttools_noop_is_not_an_error():
    _tool_config(max_chars=0, keep_last=1, min_chars=0)
    session = Session.in_memory()
    _tool_turn(session, "a")
    h = _Harness(_runtime_with(session))

    response = await h._handle_ipc_compacttools(_compacttools_msg(keep=5))

    assert response["redacted"] == 0
    assert response["kept"] == 1


@pytest.mark.asyncio
async def test_ipc_compacttools_refusals():
    _tool_config(max_chars=0, keep_last=1, min_chars=0)
    session = Session.in_memory()
    _tool_turn(session, "a")

    busy = _Harness(_runtime_with(session), is_running=True)
    with pytest.raises(IPCClientError, match="while agent is running"):
        await busy._handle_ipc_compacttools(_compacttools_msg())

    empty = _Harness(_runtime_with(Session.in_memory()))
    with pytest.raises(IPCClientError, match="No conversation"):
        await empty._handle_ipc_compacttools(_compacttools_msg())

    no_session = _Harness(_runtime_with(None))
    with pytest.raises(IPCClientError, match="No active session"):
        await no_session._handle_ipc_compacttools(_compacttools_msg())


def test_cli_compacttools_sends_keep(monkeypatch, capsys):
    from kon.ipc import cli as ipc_cli

    payloads: list[dict] = []

    async def fake_send(socket_path, payload, *, timeout=5.0):
        payloads.append(payload)
        return {
            "ok": True,
            "redacted": 7,
            "kept": 1,
            "total_before": 8,
            "chars_redacted": 21000,
            "chars_before": 24000,
        }

    monkeypatch.setattr(ipc_cli, "send_message", fake_send)
    monkeypatch.setattr(ipc_cli, "resolve_send_socket", lambda explicit=None: Path("/x.sock"))

    import argparse

    rc = ipc_cli.run_ipc_cli(argparse.Namespace(ipc_action="compacttools", keep=1, socket=None))
    out = capsys.readouterr().out
    assert rc == 0
    assert payloads == [{"type": "compacttools", "keep": 1}]
    assert "7 result(s) redacted" in out


def test_cli_compacttools_refusal(monkeypatch, capsys):
    from kon.ipc import cli as ipc_cli

    async def fake_send(socket_path, payload, *, timeout=5.0):
        return {"ok": False, "error": "Cannot compact tools while agent is running"}

    monkeypatch.setattr(ipc_cli, "send_message", fake_send)
    monkeypatch.setattr(ipc_cli, "resolve_send_socket", lambda explicit=None: Path("/x.sock"))

    import argparse

    rc = ipc_cli.run_ipc_cli(argparse.Namespace(ipc_action="compacttools", keep=None, socket=None))
    captured = capsys.readouterr()
    assert rc == 1
    assert "Cannot compact tools while agent is running" in captured.err


# =================================================================================================
# TUI: the /compacttools command
# =================================================================================================


from kon.ui.commands import CommandsMixin  # noqa: E402


class _CommandsHarness(CommandsMixin):
    """CommandsMixin with the runtime + chat faked, the /compacttools surface."""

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


def test_compacttools_command_redacts(fake_chat):
    _tool_config(max_chars=0, keep_last=1, min_chars=0)
    session = Session.in_memory()
    for label in "abcd":
        _tool_turn(session, label)
    app = _CommandsHarness(_runtime_with(session), fake_chat)

    app._handle_compacttools_command("")

    assert fake_chat.errors == []
    assert any("Tool compacted" in m for m in fake_chat.infos)
    live = [
        m
        for m in _view_tool_results(session.messages)
        if not _first_text(m).startswith("[TOOL OUTPUT REDACTED:")
    ]
    assert len(live) == 1
    assert app.published[0][0] == "tool_compacted"
    assert app.published[0][1]["redacted"] == 3


def test_compacttools_command_keep_argument(fake_chat):
    _tool_config(max_chars=0, keep_last=1, min_chars=0)
    session = Session.in_memory()
    for label in "abcd":
        _tool_turn(session, label)
    app = _CommandsHarness(_runtime_with(session), fake_chat)

    app._handle_compacttools_command("2")

    live = [
        m
        for m in _view_tool_results(session.messages)
        if not _first_text(m).startswith("[TOOL OUTPUT REDACTED:")
    ]
    assert len(live) == 2


def test_compacttools_command_invalid_keep(fake_chat):
    _tool_config(max_chars=0, keep_last=1, min_chars=0)
    session = Session.in_memory()
    _tool_turn(session, "a")
    app = _CommandsHarness(_runtime_with(session), fake_chat)

    app._handle_compacttools_command("many")

    assert fake_chat.errors == ["Invalid keep count: many. Usage: /compacttools [keep]"]


def test_compacttools_command_refusals(fake_chat):
    _tool_config(max_chars=0, keep_last=1, min_chars=0)
    session = Session.in_memory()
    _tool_turn(session, "a")

    running = _CommandsHarness(_runtime_with(session), fake_chat)
    running._is_running = True
    running._handle_compacttools_command("")
    assert fake_chat.errors[-1] == "Cannot compact tools while agent is running"

    empty = _CommandsHarness(_runtime_with(Session.in_memory()), fake_chat)
    empty._handle_compacttools_command("")
    assert fake_chat.errors[-1] == "No conversation to compact"


def test_compacttools_command_noop_reports(fake_chat):
    _tool_config(max_chars=0, keep_last=1, min_chars=0)
    session = Session.in_memory()
    _tool_turn(session, "only")
    app = _CommandsHarness(_runtime_with(session), fake_chat)

    app._handle_compacttools_command("")

    assert fake_chat.errors == []
    assert any("Nothing to redact" in m for m in fake_chat.infos)
    assert app.published == []  # no boundary event for a no-op
