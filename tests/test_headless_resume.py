"""Acceptance tests for resumable non-interactive sessions (the isolated self).

The pattern under test: `eva -r <session> -p '<prompt>'` driven by a cron.
Each nightly run appends its turn to the same session file, so the
reflection-self accumulates linear time — turns from previous nights are in
the context of the next one. Isolation: the reflection session lives in its
own file, never touches the workspace's shared `current.jsonl` (the main
session's home), and a second concurrent headless resume errors cleanly.
"""

import os
import time
from pathlib import Path

import pytest

from kon.core.types import AssistantMessage, StopReason, TextContent, UserMessage
from kon.headless import run_headless
from kon.llm.providers.mock import MockProvider
from kon.session import CompactionEntry, Session
from kon.session_lock import SessionBusyError, headless_session_lock, lock_path_for
from kon.sharding import CURRENT_FILENAME, find_session_shards, is_shard_file


async def _run(prompt_arg, *, resume_session=None, continue_recent=False):
    return await run_headless(
        prompt_arg=prompt_arg,
        model=None,
        provider=None,
        api_key=None,
        base_url=None,
        openai_compat_auth_mode=None,
        anthropic_compat_auth_mode=None,
        extra_tools=None,
        resume_session=resume_session,
        continue_recent=continue_recent,
    )


@pytest.fixture
def mock_provider(monkeypatch):
    monkeypatch.setattr(
        "kon.runtime.create_provider",
        lambda api_type, config: MockProvider(config, scenario="simple_text"),
    )


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _session_id_from_stderr(stderr: str) -> str:
    for line in stderr.splitlines():
        if line.startswith("session: "):
            return line.split(" ", 1)[1].strip()
    raise AssertionError(f"no session id in stderr: {stderr!r}")


def _make_main_session(workspace) -> tuple[Session, Path]:
    """Build an interactive-style session living in current.jsonl (with a shard).

    Returns (session, current.jsonl path) with the path narrowed for callers.
    """
    from kon import config as kon_config

    # Record a real catalog provider/model: resume resolves the session's
    # recorded model through get_model() before the provider is built.
    provider = kon_config.llm.default_provider
    model_id = kon_config.llm.default_model
    main = Session.create(cwd=str(workspace), provider=provider, model_id=model_id)
    main.append_message(UserMessage(content="main interactive turn"))
    main.append_message(
        AssistantMessage(content=[TextContent(text="main reply")], stop_reason=StopReason.STOP)
    )
    main.ensure_persisted()
    main.append_compaction(
        summary="main session boundary", first_kept_entry_id=main.leaf_id or "", tokens_before=100
    )
    assert main.session_file is not None
    assert main.session_file.name == CURRENT_FILENAME
    return main, main.session_file


def _user_texts(session: Session) -> list[str]:
    return [
        m.content
        for m in session.all_messages
        if isinstance(m, UserMessage) and isinstance(m.content, str)
    ]


@pytest.mark.asyncio
async def test_headless_resumes_accumulate_turns_across_runs(workspace, mock_provider, capsys):
    """Two consecutive -p resumes of one session accumulate turns (linear time)."""
    code = await _run("night one reflection")
    assert code == 0
    session_id = _session_id_from_stderr(capsys.readouterr().err)

    for night in ("night two reflection", "night three reflection"):
        code = await _run(night, resume_session=session_id)
        assert code == 0
        # the id is only reported on creation, not on every nightly run
        assert "session: " not in capsys.readouterr().err

    sessions = Session.list(str(workspace))
    info = next(s for s in sessions if s.id == session_id)
    loaded = Session.load(info.path)
    assert _user_texts(loaded) == [
        "night one reflection",
        "night two reflection",
        "night three reflection",
    ]
    assert sum(1 for m in loaded.all_messages if isinstance(m, AssistantMessage)) == 3, (
        "every nightly run must have appended its assistant reply"
    )

    timestamps = [e.timestamp for e in loaded.all_entries]
    assert timestamps == sorted(timestamps), "turns must land in linear order"

    # no lock residue after a clean run
    sessions_dir = info.path.parent
    assert not list(sessions_dir.glob(".*.lock"))


@pytest.mark.asyncio
async def test_headless_continue_recent_appends_to_most_recent(workspace, mock_provider, capsys):
    code = await _run("night one")
    assert code == 0
    session_id = _session_id_from_stderr(capsys.readouterr().err)
    capsys.readouterr()

    code = await _run("night two", continue_recent=True)
    assert code == 0

    loaded = Session.load(next(s for s in Session.list(str(workspace)) if s.id == session_id).path)
    assert _user_texts(loaded) == ["night one", "night two"]


@pytest.mark.asyncio
async def test_headless_resume_by_id_prefix(workspace, mock_provider, capsys):
    code = await _run("night one")
    assert code == 0
    session_id = _session_id_from_stderr(capsys.readouterr().err)

    code = await _run("night two", resume_session=session_id[:8])
    assert code == 0

    loaded = Session.load(next(s for s in Session.list(str(workspace)) if s.id == session_id).path)
    assert _user_texts(loaded) == ["night one", "night two"]


@pytest.mark.asyncio
async def test_headless_resume_unknown_session_errors_cleanly(workspace, mock_provider, capsys):
    code = await _run("x", resume_session="deadbeef")
    assert code == 2
    assert "not found" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_second_concurrent_resume_errors_cleanly(workspace, mock_provider, capsys):
    """A second -p resume while one is active errors cleanly and appends nothing."""
    code = await _run("night one")
    assert code == 0
    session_id = _session_id_from_stderr(capsys.readouterr().err)
    info = next(s for s in Session.list(str(workspace)) if s.id == session_id)

    with headless_session_lock(info.path.parent, session_id):
        code = await _run("night two", resume_session=session_id)
        assert code == 2
        stderr = capsys.readouterr().err
        assert "already being run by another process" in stderr
        assert f"pid {os.getpid()}" in stderr  # names the holder

    # nothing was appended while the lock was held
    loaded = Session.load(info.path)
    assert _user_texts(loaded) == ["night one"]

    # once released, the same resume goes through
    code = await _run("night two", resume_session=session_id)
    assert code == 0
    loaded = Session.load(info.path)
    assert _user_texts(loaded) == ["night one", "night two"]


@pytest.mark.asyncio
async def test_headless_resume_never_touches_main_session(workspace, mock_provider, capsys):
    """Isolation: zero writes to the main session (current.jsonl + its shards)."""
    main, main_path = _make_main_session(workspace)
    main_before = main_path.read_bytes()
    shards_before = {
        p.name: p.read_bytes() for p in find_session_shards(main_path.parent, main.id)
    }
    assert shards_before, "test setup: the main session must have an archived shard"

    code = await _run("night one reflection")
    assert code == 0
    reflection_id = _session_id_from_stderr(capsys.readouterr().err)
    reflection_info = next(s for s in Session.list(str(workspace)) if s.id == reflection_id)

    # the isolated self lives in its own file, never in the main session's
    assert reflection_info.path.name != CURRENT_FILENAME
    assert reflection_info.path != main_path

    code = await _run("night two reflection", resume_session=reflection_id)
    assert code == 0

    assert main_path.read_bytes() == main_before, "current.jsonl must be byte-identical"
    after = {p.name: p.read_bytes() for p in find_session_shards(main_path.parent, main.id)}
    assert after == shards_before, "the main session's shards must be untouched"

    loaded = Session.load(reflection_info.path)
    assert _user_texts(loaded) == ["night one reflection", "night two reflection"]


@pytest.mark.asyncio
async def test_headless_resume_of_sharded_session_stitches(workspace, mock_provider, capsys):
    """Shard/stitch intact: resuming a session that lives in current.jsonl
    (with archived shards) still sees its full history across the headless run."""
    main, main_path = _make_main_session(workspace)
    main_id = main.id

    code = await _run("nightly reflection", resume_session=main_id)
    assert code == 0

    loaded = Session.load(main_path)
    # pre-compaction turn (from the stitched shard) + the new headless turn
    assert _user_texts(loaded) == ["main interactive turn", "nightly reflection"]
    # the compacted view: synthetic summary pair + post-boundary turns only
    compacted = [m for m in loaded.messages if isinstance(m, UserMessage)]
    assert [m.content for m in compacted if isinstance(m.content, str)] == [
        "What did we do so far?",
        "nightly reflection",
    ]


@pytest.mark.asyncio
async def test_failed_run_still_anchors_session(workspace, capsys):
    """A run that fails before the first assistant message still anchors its
    session file — the next dispatch (-c / -r) must resume it, not
    re-initialise. This is the reported sub-agent bug: 'the Main TUI can
    initialise but not hold the headless session'."""
    monkeypatch = pytest.MonkeyPatch()

    def _broken(api_type, config):
        from kon.llm.providers.mock import MockProvider

        return MockProvider(config, scenario="retry_exhausted")

    monkeypatch.setattr("kon.runtime.create_provider", _broken)
    try:
        code = await _run("first dispatch")
        assert code == 1  # the run failed
        session_id = _session_id_from_stderr(capsys.readouterr().err)

        sessions = Session.list(str(workspace))
        info = next(s for s in sessions if s.id == session_id)
        loaded = Session.load(info.path)
        assert _user_texts(loaded) == ["first dispatch"], (
            "the failed run's prompt must be on disk so the next dispatch resumes it"
        )

        # recovery: provider works again — the dispatch resumes the SAME session
        monkeypatch.setattr(
            "kon.runtime.create_provider",
            lambda api_type, config: MockProvider(config, scenario="simple_text"),
        )
        code = await _run("second dispatch", continue_recent=True)
        assert code == 0
        loaded = Session.load(info.path)
        assert _user_texts(loaded) == ["first dispatch", "second dispatch"]
    finally:
        monkeypatch.undo()


@pytest.mark.asyncio
async def test_headless_runs_disable_shard_rotation(workspace, mock_provider, capsys):
    """Wiring check: every session a headless run touches gets rotation disabled."""
    created: list[Session] = []
    orig_create = Session.create.__func__
    orig_load = Session.load.__func__

    def spy_create(cls, *args, **kwargs):
        session = orig_create(cls, *args, **kwargs)
        created.append(session)
        return session

    def spy_load(cls, *args, **kwargs):
        session = orig_load(cls, *args, **kwargs)
        created.append(session)
        return session

    from unittest.mock import patch

    with (
        patch.object(Session, "create", classmethod(spy_create)),
        patch.object(Session, "load", classmethod(spy_load)),
    ):
        code = await _run("night one")
        assert code == 0
        session_id = _session_id_from_stderr(capsys.readouterr().err)
        code = await _run("night two", resume_session=session_id)
        assert code == 0

    assert len(created) == 2  # created + resumed
    assert all(s.shard_on_compaction is False for s in created)


def test_session_without_rotation_keeps_its_file_across_compaction(workspace):
    """A headless session that compacts appends the boundary but never rotates
    into the shared current.jsonl — even when a live main session owns it."""
    _main, main_path = _make_main_session(workspace)
    main_before = main_path.read_bytes()

    reflection = Session.create(cwd=str(workspace), provider="mock", model_id="mock-model")
    reflection.append_message(UserMessage(content="night one"))
    reflection.append_message(
        AssistantMessage(content=[TextContent(text="reply")], stop_reason=StopReason.STOP)
    )
    reflection.ensure_persisted()
    own_path = reflection.session_file
    assert own_path is not None and own_path.name != CURRENT_FILENAME

    reflection.shard_on_compaction = False
    reflection.append_compaction(
        summary="reflection boundary",
        first_kept_entry_id=reflection.leaf_id or "",
        tokens_before=50,
    )

    # the boundary landed in the session's own file...
    assert reflection.session_file == own_path
    assert own_path.exists()
    loaded = Session.load(own_path)
    assert any(isinstance(e, CompactionEntry) for e in loaded.all_entries)
    # ...and the main session was not touched
    assert main_path.read_bytes() == main_before
    assert find_session_shards(own_path.parent, reflection.id) == []


def test_lock_steals_dead_pid(workspace):
    sessions_dir = workspace / "sessions"
    sessions_dir.mkdir()
    lock = lock_path_for(sessions_dir, "abc123")
    lock.write_text("999999999\n")  # no such process

    with headless_session_lock(sessions_dir, "abc123"):
        assert lock.read_text().strip() == str(os.getpid())
    assert not lock.exists()


def test_lock_steals_ancient_empty_file(workspace):
    sessions_dir = workspace / "sessions"
    sessions_dir.mkdir()
    lock = lock_path_for(sessions_dir, "abc123")
    lock.write_text("")
    old = time.time() - 3600
    os.utime(lock, (old, old))

    with headless_session_lock(sessions_dir, "abc123"):
        pass
    assert not lock.exists()


def test_lock_refuses_fresh_empty_file(workspace):
    sessions_dir = workspace / "sessions"
    sessions_dir.mkdir()
    lock = lock_path_for(sessions_dir, "abc123")
    lock.write_text("")  # mid-write window

    with pytest.raises(SessionBusyError), headless_session_lock(sessions_dir, "abc123"):
        pass


# ---------------------------------------------------------------------
# Sub-agent workspaces: headless sessions rotate into their own current.jsonl
# ("resuming a non-interactive session as we do with current.jsonl")
# ---------------------------------------------------------------------


@pytest.fixture
def tiny_window(monkeypatch):
    """Force an overflow compaction inside one headless run.

    MockProvider reports 17 tokens of usage per turn; with the catalog out
    of the way (get_model -> None) the loop falls back to the configured
    window, which we shrink below the reported usage.
    """
    from kon import get_config
    from kon.llm import ApiType

    monkeypatch.setattr("kon.runtime.get_model", lambda model, provider=None: None)
    monkeypatch.setattr(
        "kon.runtime.resolve_provider_api_type", lambda provider: ApiType.OPENAI_COMPLETIONS
    )
    cfg = get_config()
    monkeypatch.setattr(cfg.agent, "default_context_window", 10)
    monkeypatch.setattr(cfg.compaction, "buffer_tokens", 0)


@pytest.mark.asyncio
async def test_headless_in_main_workspace_keeps_fixed_file(workspace, mock_provider, capsys):
    """No workspace config.toml -> the isolated-self guarantee stands: the
    session file never rotates into current.jsonl, even across compaction."""
    code = await _run("night one")
    assert code == 0
    session_id = _session_id_from_stderr(capsys.readouterr().err)
    info = next(s for s in Session.list(str(workspace)) if s.id == session_id)
    assert info.path.name != CURRENT_FILENAME


@pytest.mark.asyncio
async def test_headless_agent_workspace_rotates_to_own_current(
    tmp_path, monkeypatch, mock_provider, tiny_window, capsys
):
    """A workspace with its own config.toml IS an agent: its headless session
    compacts, archives dated shards and rotates into the workspace's own
    current.jsonl — the same session model as --main."""
    ws = tmp_path / "reflecta"
    ws.mkdir()
    (ws / "config.toml").write_text(
        '# agent workspace marker\n[compaction]\non_overflow = "continue"\n', encoding="utf-8"
    )
    monkeypatch.chdir(ws)

    code = await _run("night one")
    assert code == 0
    session_id = _session_id_from_stderr(capsys.readouterr().err)

    sessions_dir = Session.get_sessions_dir(str(ws))
    current = sessions_dir / CURRENT_FILENAME
    assert current.exists(), "the headless session must have rotated into current.jsonl"

    loaded = Session.load(current)
    assert loaded.id == session_id
    # the compaction boundary landed and the pre-boundary segment was archived
    assert any(isinstance(e, CompactionEntry) for e in loaded.all_entries)
    assert find_session_shards(sessions_dir, session_id), "a dated shard was archived"
    # the original timestamped file is gone (replaced by current.jsonl)
    leftovers = [p for p in sessions_dir.glob("*.jsonl") if p != current]
    assert all(is_shard_file(p) for p in leftovers), leftovers


@pytest.mark.asyncio
async def test_agent_workspace_headless_resume_continues_current(
    tmp_path, monkeypatch, mock_provider, tiny_window, capsys
):
    """Successive headless runs in an agent workspace resume the workspace's
    current.jsonl (-c) and accumulate turns — the sub-agent cron pattern."""
    ws = tmp_path / "reflecta"
    ws.mkdir()
    (ws / "config.toml").write_text("", encoding="utf-8")
    monkeypatch.chdir(ws)

    code = await _run("night one")
    assert code == 0
    session_id = _session_id_from_stderr(capsys.readouterr().err)

    code = await _run("night two", continue_recent=True)
    assert code == 0

    sessions_dir = Session.get_sessions_dir(str(ws))
    loaded = Session.load(sessions_dir / CURRENT_FILENAME)
    assert loaded.id == session_id
    texts = _user_texts(loaded)
    assert texts[0] == "night one"
    assert texts[-1] == "night two"
    # the synthetic continue prompt from the tiny-window compaction sits between
    assert "Continue if you have next steps" in " ".join(texts)


@pytest.mark.asyncio
async def test_headless_reports_compaction_events_on_stderr(
    tmp_path, monkeypatch, mock_provider, tiny_window, capsys
):
    """Compaction is fully automatic in headless runs and visible on stderr
    (the stream captured by the sub-agent dispatch's .cron.log)."""
    ws = tmp_path / "reflecta"
    ws.mkdir()
    (ws / "config.toml").write_text("", encoding="utf-8")
    monkeypatch.chdir(ws)

    code = await _run("night one")
    assert code == 0
    stderr = capsys.readouterr().err
    assert "compaction boundary" in stderr
