"""Layer B (PRD-002): settings re-evaluation at the compaction boundary.

``[sessions] reevaluate = "boundary"`` — every window starts from config.toml.
config.toml is reloaded from disk at each boundary, so these tests write real
config files into an isolated XDG_CONFIG_HOME and exercise the actual
reload-then-adopt path (the Eva self-migration runbook).
"""

import json

import pytest

from kon import reset_config
from kon.config import CURRENT_CONFIG_VERSION
from kon.core.types import AssistantMessage, StopReason, TextContent, Usage, UserMessage
from kon.runtime import ConversationRuntime
from kon.session import CompactionEntry, ModelChangeEntry, Session
from kon.sharding import CURRENT_FILENAME, is_shard_file


@pytest.fixture
def sessions_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(Session, "get_sessions_dir", staticmethod(lambda cwd: tmp_path))
    return tmp_path


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    """Isolated config dir; config.toml resolves from here after reset."""
    home = tmp_path / "xdg"
    (home / "eva").mkdir(parents=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home))
    reset_config()
    return home / "eva"


def _write_config(
    config_dir,
    *,
    model,
    provider="zhipu",
    api_key="test-key",
    reevaluate="boundary",
    thinking="high",
):
    config_dir.joinpath("config.toml").write_text(
        f"""
[meta]
config_version = {CURRENT_CONFIG_VERSION}

[llm]
default_provider = "{provider}"
default_model = "{model}"
default_api_key = "{api_key}"
default_thinking_level = "{thinking}"

[sessions]
reevaluate = "{reevaluate}"
""",
        encoding="utf-8",
    )
    reset_config()


def _assistant(text):
    return AssistantMessage(
        content=[TextContent(text=text)],
        usage=Usage(input_tokens=100, output_tokens=50),
        stop_reason=StopReason.STOP,
    )


def _turn(session, question, answer):
    session.append_message(UserMessage(content=question))
    session.append_message(_assistant(answer))


def _text(message) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(part.text for part in content if isinstance(part, TextContent))


def _runtime(cwd: str, session: Session) -> ConversationRuntime:
    runtime = ConversationRuntime(
        cwd=cwd,
        model="old-dead-model",
        model_provider="old-provider",
        api_key="old-key",
        base_url=None,
        thinking_level="high",
        tools=[],
    )
    runtime.session = session
    return runtime


def _boundary(session: Session) -> CompactionEntry:
    return next(e for e in reversed(session.all_entries) if isinstance(e, CompactionEntry))


def _shard(directory):
    shards = [p for p in directory.iterdir() if is_shard_file(p)]
    assert len(shards) == 1
    return shards[0]


# =================================================================================================
# Layer A: boundary snapshot
# =================================================================================================


def test_boundary_snapshots_effective_settings(sessions_dir):
    session = Session.create(cwd="/w", provider="prov", model_id="model-a")
    _turn(session, "q1", "a1")
    session.set_thinking_level("low")

    session.append_compaction(summary="s", first_kept_entry_id="", tokens_before=1)

    details = _boundary(session).details
    assert details is not None
    assert details["settings"]["model"] == {"provider": "prov", "id": "model-a", "base_url": None}
    assert details["settings"]["thinking_level"] == "low"


def test_boundary_snapshot_survives_resume_without_model_entries(sessions_dir):
    """The keep_shards future: a trimmed stitch has no ModelChangeEntry and no
    initial values in the header — the snapshot is the only record."""
    session = Session.create(cwd="/w", provider="prov", model_id="model-b")
    _turn(session, "q1", "a1")
    session.append_compaction(summary="s", first_kept_entry_id="", tokens_before=1)

    resumed = Session.load(sessions_dir / CURRENT_FILENAME)

    assert resumed.model == ("prov", "model-b", None)
    assert resumed.thinking_level == "high"


def test_pre_boundary_model_changes_are_historical(sessions_dir):
    """A ModelChangeEntry older than the newest boundary no longer wins —
    the snapshot records what the window actually ran on."""
    session = Session.create(cwd="/w", provider="prov", model_id="model-a")
    _turn(session, "q1", "a1")
    session.set_model("prov", "model-b")  # pre-boundary change
    session.append_compaction(summary="s", first_kept_entry_id="", tokens_before=1)

    assert session.model == ("prov", "model-b", None)  # snapshot captured it

    resumed = Session.load(sessions_dir / CURRENT_FILENAME)
    # In-memory tree keeps the pre-boundary change; a post-boundary /model
    # would still win. Fresh in-window change after resume:
    resumed.set_model("prov", "model-c")
    assert resumed.model == ("prov", "model-c", None)


# =================================================================================================
# refresh_system_prompt
# =================================================================================================


def test_refresh_system_prompt_rewrites_header_only(sessions_dir):
    session = Session.create(cwd="/w", provider="p", model_id="m")
    _turn(session, "q1", "a1")
    session.append_compaction(summary="s", first_kept_entry_id="", tokens_before=1)

    changed = session.refresh_system_prompt("a fresh prompt")

    assert changed is True
    lines = (sessions_dir / CURRENT_FILENAME).read_text().strip().splitlines()
    header = json.loads(lines[0])
    assert header["system_prompt"] == "a fresh prompt"
    assert len(lines) >= 2  # entries intact
    # Idempotent: same value again is a no-op.
    assert session.refresh_system_prompt("a fresh prompt") is False
    # And resume sees it.
    assert Session.load(sessions_dir / CURRENT_FILENAME).system_prompt == "a fresh prompt"


def test_refresh_system_prompt_keeps_shard_headers(sessions_dir):
    session = Session.create(cwd="/w", provider="p", model_id="m", system_prompt="the old prompt")
    _turn(session, "q1", "a1")
    session.append_compaction(summary="s", first_kept_entry_id="", tokens_before=1)
    shard = _shard(sessions_dir)

    session.refresh_system_prompt("the new prompt")

    shard_header = json.loads(shard.read_text().splitlines()[0])
    assert shard_header["system_prompt"] == "the old prompt"
    current_header = json.loads((sessions_dir / CURRENT_FILENAME).read_text().splitlines()[0])
    assert current_header["system_prompt"] == "the new prompt"


# =================================================================================================
# Layer B: reevaluate = "off" (default) vs "boundary"
# =================================================================================================


def test_reevaluate_off_keeps_session_settings(sessions_dir, config_dir):
    _write_config(config_dir, model="glm-5.3-flash", reevaluate="off")
    session = Session.create(cwd="/w", provider="old-provider", model_id="old-dead-model")
    _turn(session, "q1", "a1")
    runtime = _runtime("/w", session)

    runtime.rotate_now("summary")

    assert session.model == ("old-provider", "old-dead-model", None)
    changes = [e for e in session.all_entries if isinstance(e, ModelChangeEntry)]
    assert changes == []


def test_reevaluate_boundary_adopts_config_model(sessions_dir, config_dir):
    _write_config(config_dir, model="glm-5.3-flash")
    session = Session.create(cwd="/w", provider="old-provider", model_id="old-dead-model")
    _turn(session, "q1", "a1")
    runtime = _runtime("/w", session)

    runtime.rotate_now("migration summary")

    # Session now records the configured model, appended after the boundary
    # (so it lands in current.jsonl and survives resume).
    assert session.model is not None
    assert session.model[1] == "glm-5.3-flash"
    boundary = _boundary(session)
    change = [e for e in session.all_entries if isinstance(e, ModelChangeEntry)][-1]
    assert change.parent_id is not None
    # Provider was rebuilt and wired everywhere.
    assert runtime.provider is not None
    assert runtime.provider.config.model == "glm-5.3-flash"
    assert runtime.agent is not None
    assert runtime.agent.provider is runtime.provider
    # The fresh system prompt is persisted into current.jsonl's header.
    current_header = json.loads((sessions_dir / CURRENT_FILENAME).read_text().splitlines()[0])
    assert current_header["system_prompt"]
    # The shard keeps the header the closed window ran with (null prompt).
    shard_header = json.loads(_shard(sessions_dir).read_text().splitlines()[0])
    assert shard_header["system_prompt"] is None
    # The snapshot recorded the OLD model (what the closed window ran on).
    assert boundary.details is not None
    assert boundary.details["settings"]["model"]["id"] == "old-dead-model"


def test_reevaluate_boundary_same_config_is_noop(sessions_dir, config_dir):
    _write_config(config_dir, model="old-dead-model", provider="old-provider")
    session = Session.create(
        cwd="/w",
        provider="old-provider",
        model_id="old-dead-model",
        system_prompt="unchanged prompt",
    )
    _turn(session, "q1", "a1")
    runtime = _runtime("/w", session)
    from kon.llm.providers.mock import MockProvider

    provider = MockProvider()
    runtime.provider = provider

    runtime.rotate_now("summary")

    assert runtime.provider is provider  # no rebuild
    changes = [e for e in session.all_entries if isinstance(e, ModelChangeEntry)]
    assert changes == []
    assert session.system_prompt == "unchanged prompt"


def test_reevaluate_boundary_survives_resume(sessions_dir, config_dir):
    _write_config(config_dir, model="glm-5.3-flash")
    session = Session.create(cwd="/w", provider="old-provider", model_id="old-dead-model")
    _turn(session, "q1", "a1")
    runtime = _runtime("/w", session)
    runtime.rotate_now("migration summary")

    resumed = Session.load(sessions_dir / CURRENT_FILENAME)

    assert resumed.model is not None
    assert resumed.model[1] == "glm-5.3-flash"
    assert resumed.messages  # compaction context survives


# =================================================================================================
# The provider-death runbook: dead provider, edited config, /newshard
# =================================================================================================


def test_newshard_dead_provider_runbook(sessions_dir, config_dir):
    """config edited mid-process + dead (None) provider: /newshard rebuilds
    the provider from the fresh config — no restart, no LLM calls."""
    _write_config(config_dir, model="old-dead-model")  # process started here
    session = Session.create(cwd="/w", provider="old-provider", model_id="old-dead-model")
    _turn(session, "q1", "a1")
    runtime = _runtime("/w", session)
    assert runtime.provider is None  # e.g. initialize failed / provider died

    # an operator edits their config.toml while the process is down/idle:
    _write_config(config_dir, model="glm-5.3-flash")

    runtime.rotate_now("the seat's own continuity summary")

    assert runtime.provider is not None
    assert runtime.provider.config.model == "glm-5.3-flash"
    assert runtime.agent is not None
    assert session.model is not None
    assert session.model[1] == "glm-5.3-flash"
    assert _text(session.messages[1]) == "the seat's own continuity summary"


def test_boundary_hook_wired_into_agent(sessions_dir, config_dir):
    _write_config(config_dir, model="glm-5.3-flash")
    session = Session.create(cwd="/w", provider="old-provider", model_id="old-dead-model")
    _turn(session, "q1", "a1")
    runtime = _runtime("/w", session)
    runtime.rotate_now("summary")

    assert runtime.agent is not None
    assert runtime.agent.boundary_hook == runtime._on_compaction_boundary


# =================================================================================================
# Auto-overflow path: the loop fires the hook between turns
# =================================================================================================


@pytest.mark.asyncio
async def test_auto_compaction_fires_boundary_hook(config_dir):
    from kon.events import CompactionEndEvent
    from kon.llm.providers.mock import MockProvider
    from kon.loop import Agent, AgentConfig

    _write_config(config_dir, model="glm-5.3-flash")
    session = Session.in_memory()
    session.append_message(UserMessage(content="hi"))
    session.append_message(
        AssistantMessage(
            content=[TextContent(text="hello")],
            stop_reason=StopReason.STOP,
            usage=Usage(input_tokens=250_000, output_tokens=100),
        )
    )
    fired = []
    agent = Agent(
        provider=MockProvider(),
        tools=[],
        session=session,
        config=AgentConfig(),
        boundary_hook=lambda: fired.append(1),
    )

    events = []
    async for ev in agent._check_compaction(StopReason.STOP, "sys", None):
        events.append(ev)

    assert any(isinstance(ev, CompactionEndEvent) and not ev.aborted for ev in events)
    assert fired == [1]


@pytest.mark.asyncio
async def test_auto_compaction_survives_raising_hook(config_dir):
    """A failing hook must never take the run down — the boundary (summary +
    rotation) has already landed by the time it fires."""
    from kon.events import CompactionEndEvent
    from kon.llm.providers.mock import MockProvider
    from kon.loop import Agent, AgentConfig

    _write_config(config_dir, model="glm-5.3-flash")
    session = Session.in_memory()
    session.append_message(UserMessage(content="hi"))
    session.append_message(
        AssistantMessage(
            content=[TextContent(text="hello")],
            stop_reason=StopReason.STOP,
            usage=Usage(input_tokens=250_000, output_tokens=100),
        )
    )

    def boom():
        raise RuntimeError("re-evaluation exploded")

    agent = Agent(
        provider=MockProvider(),
        tools=[],
        session=session,
        config=AgentConfig(),
        boundary_hook=boom,
    )

    events = []
    async for ev in agent._check_compaction(StopReason.STOP, "sys", None):
        events.append(ev)

    assert any(isinstance(ev, CompactionEndEvent) and not ev.aborted for ev in events)
    # The compaction entry still landed.
    assert any(isinstance(e, CompactionEntry) for e in session.all_entries)
