"""Tests for /newshard — the manual, LLM-free shard boundary.

The whole point of /newshard is that it works when no LLM is reachable
(provider death, possibly including the compaction delegate), so these tests
run with ``runtime.provider = None`` throughout: any provider access would
fail loudly.
"""

from pathlib import Path

import pytest

from kon.core.types import AssistantMessage, StopReason, TextContent, Usage, UserMessage
from kon.runtime import NEWSHARD_STUB_SUMMARY, ConversationRuntime
from kon.session import Session
from kon.sharding import CURRENT_FILENAME, is_shard_file


@pytest.fixture
def sessions_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(Session, "get_sessions_dir", staticmethod(lambda cwd: tmp_path))
    return tmp_path


def _user(text):
    return UserMessage(content=text)


def _assistant(text):
    return AssistantMessage(
        content=[TextContent(text=text)],
        usage=Usage(input_tokens=1200, output_tokens=300),
        stop_reason=StopReason.STOP,
    )


def _turn(session, question, answer):
    session.append_message(_user(question))
    session.append_message(_assistant(answer))


def _runtime_with_session(cwd: str, session: Session) -> ConversationRuntime:
    runtime = ConversationRuntime(
        cwd=cwd,
        model="some-dead-model",
        model_provider=None,
        api_key=None,
        base_url=None,
        thinking_level="high",
        tools=[],
    )
    # provider deliberately left as None: /newshard must not need one
    runtime.session = session
    return runtime


def _shards(directory: Path) -> list[Path]:
    return sorted(p for p in directory.iterdir() if is_shard_file(p))


def _summary_text(messages) -> str:
    """The compaction-carried summary as seen by the LLM context."""
    assert len(messages) >= 2
    assistant = messages[1]
    content = assistant.content
    return "".join(part.text for part in content if isinstance(part, TextContent))


# =================================================================================================
# rotate_now: rotation mechanics without any LLM
# =================================================================================================


def test_newshard_rotates_without_llm(sessions_dir):
    session = Session.create(cwd="/w", provider="p", model_id="some-dead-model")
    _turn(session, "q1", "a1")
    _turn(session, "q2", "a2")
    runtime = _runtime_with_session("/w", session)

    result = runtime.rotate_now("migration summary: we moved providers")

    # One shard archived, active file rotated to current.jsonl, same session id.
    shards = _shards(sessions_dir)
    assert len(shards) == 1
    current = sessions_dir / CURRENT_FILENAME
    assert session.session_file == current
    assert current.exists()
    assert Session.load(current).id == session.id
    # tokens_before reflects the last assistant usage, no LLM involved
    assert result.tokens_before == 1500


def test_newshard_authored_summary_carries_context(sessions_dir):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session("/w", session)

    runtime.rotate_now("a seat's own handoff: the launcher refactor is half done.")

    messages = session.messages
    # Compacted context = synthetic user question + assistant summary; nothing else.
    assert len(messages) == 2
    assert _summary_text(messages) == "a seat's own handoff: the launcher refactor is half done."


def test_newshard_stub_summary_when_no_args(sessions_dir):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session("/w", session)

    runtime.rotate_now()

    assert _summary_text(session.messages) == NEWSHARD_STUB_SUMMARY


def test_newshard_marks_boundary_as_manual(sessions_dir):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session("/w", session)

    runtime.rotate_now("summary")

    from kon.session import CompactionEntry

    boundary = next(e for e in reversed(session.all_entries) if isinstance(e, CompactionEntry))
    assert boundary.details is not None
    # Manual markers survive the Layer A snapshot merge...
    assert boundary.details["manual"] is True
    assert boundary.details["reason"] == "newshard"
    # ...and the snapshot records the settings the closed window ran on.
    assert boundary.details["settings"]["model"] == {"provider": "p", "id": "m", "base_url": None}
    assert boundary.details["settings"]["thinking_level"] == "high"


def test_newshard_resume_preserves_chain_and_context(sessions_dir):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    _turn(session, "q2", "a2")
    runtime = _runtime_with_session("/w", session)
    runtime.rotate_now("the carried context")

    resumed = Session.load(sessions_dir / CURRENT_FILENAME)

    assert resumed.id == session.id
    # Shard stitched back in on resume: full history in memory, one file on disk.
    assert len(_shards(sessions_dir)) == 1
    assert resumed.messages[0].content == "What did we do so far?"
    assert _summary_text(resumed.messages) == "the carried context"
    # Post-resume writes still go to current.jsonl only.
    _turn(resumed, "q3", "a3")
    current_text = (sessions_dir / CURRENT_FILENAME).read_text()
    assert "q3" in current_text  # new turn appended to the active file...
    assert len(_shards(sessions_dir)) == 1  # ...and no new shard from ordinary appends


def test_newshard_second_rotation_archives_next_segment(sessions_dir):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session("/w", session)
    runtime.rotate_now("first boundary")

    _turn(session, "q2", "a2")
    runtime.rotate_now("second boundary")

    shards = _shards(sessions_dir)
    assert len(shards) == 2
    assert _summary_text(session.messages) == "second boundary"


# =================================================================================================
# Guards: no session, nothing to archive, empty segment
# =================================================================================================


def test_newshard_requires_session(sessions_dir):
    runtime = ConversationRuntime(
        cwd="/w",
        model="m",
        model_provider=None,
        api_key=None,
        base_url=None,
        thinking_level="high",
        tools=[],
    )
    with pytest.raises(RuntimeError, match="No active session"):
        runtime.rotate_now("summary")


def test_newshard_refuses_empty_segment(sessions_dir):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session("/w", session)
    runtime.rotate_now("first boundary")

    # Nothing new since the boundary: a second rotation would archive an
    # empty shard (just the boundary line).
    assert session.has_entries_since_last_compaction is False
    with pytest.raises(RuntimeError, match="Nothing new since the last boundary"):
        runtime.rotate_now("again")


def test_has_entries_since_last_compaction_states(sessions_dir):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    runtime = _runtime_with_session("/w", session)

    assert session.has_entries_since_last_compaction is True
    runtime.rotate_now("boundary")
    assert session.has_entries_since_last_compaction is False
    session.append_message(_user("q2"))
    assert session.has_entries_since_last_compaction is True
