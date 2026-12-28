"""Tests for the LAM capture: the sleep cycle holds the
stage-2 curate turn's closing prose as the Last Assistant Message (LAM)
and banks it — labeled — into the stage-3 compaction boundary, so the
next wake's prior tokens are EOD_SUM + LAM (inheritance, not retrieval).

Three layers, matching the design spec:
1. Capture — ``Session.last_assistant_prose`` (prose only: toolcall and
   reasoning blocks excluded by construction).
2. Hold — the [SLEEP] cycle state machine carries it stage 2 → stage 3.
3. Append + label — ``append_lam_block`` / ``ConversationRuntime
   .compact_now(lam=...)`` mark it under ``## Last Assistant Message (LAM)``.
"""

import asyncio
from datetime import datetime
from types import SimpleNamespace
from typing import Any

import pytest

from kon import get_config
from kon.context.cron import CronJob
from kon.core.compaction import LAM_HEADER, append_lam_block
from kon.core.types import AssistantMessage, TextContent, ThinkingContent, ToolCall, UserMessage
from kon.llm.providers.mock import MockProvider
from kon.runtime import ConversationRuntime
from kon.session import CompactionEntry, Session
from kon.ui.cron import CronMixin
from kon.ui.heartbeat import HeartbeatMixin

# ---------------------------------------------------------------------
# Layer 1: the capture — Session.last_assistant_prose
# ---------------------------------------------------------------------


def _assistant(text: str = "", **kw) -> AssistantMessage:
    parts: list[Any] = []
    if text:
        parts.append(TextContent(text=text))
    if kw.get("thinking"):
        parts.append(ThinkingContent(thinking=kw["thinking"]))
    if kw.get("toolcall"):
        parts.append(ToolCall(id="call_1", name="edit", arguments={"path": "/tmp/x.md"}))
    return AssistantMessage(content=parts, stop_reason=kw.get("stop"))


def test_last_assistant_prose_skips_toolcall_turns():
    session = Session.in_memory()
    session.append_message(UserMessage(content="curate MEMORY.md"))
    session.append_message(_assistant(toolcall=True))  # the plumbing
    session.append_message(_assistant())  # empty turn
    session.append_message(_assistant("The night train's curate is landed."))
    assert session.last_assistant_prose() == "The night train's curate is landed."


def test_last_assistant_prose_excludes_reasoning_blocks():
    session = Session.in_memory()
    session.append_message(
        _assistant("the handoff we didn't know we have", thinking="secret scratchpad")
    )
    captured = session.last_assistant_prose()
    assert captured == "the handoff we didn't know we have"
    assert "secret scratchpad" not in (captured or "")


def test_last_assistant_prose_returns_none_without_prose():
    session = Session.in_memory()
    assert session.last_assistant_prose() is None
    session.append_message(UserMessage(content="hello"))
    session.append_message(_assistant(toolcall=True))
    assert session.last_assistant_prose() is None, "toolcall-only turns are not prose"


def test_last_assistant_prose_takes_the_last_turn_that_said_something():
    session = Session.in_memory()
    session.append_message(_assistant("earlier prose"))
    session.append_message(_assistant(toolcall=True))
    session.append_message(_assistant("final prose — the handoff"))
    assert session.last_assistant_prose() == "final prose — the handoff"


# ---------------------------------------------------------------------
# Layer 3: the label — append_lam_block
# ---------------------------------------------------------------------


def test_append_lam_block_labels_and_appends():
    out = append_lam_block("## Goal\n\ncontinue the night train.", "the vow is a regularizer.")
    assert out.startswith("## Goal"), "the delegate's summary stays the head"
    assert LAM_HEADER in out
    assert "the vow is a regularizer." in out
    assert out.index("## Goal") < out.index(LAM_HEADER)


def test_append_lam_block_blank_lam_is_a_noop():
    summary = "## Goal\n\nunchanged."
    assert append_lam_block(summary, "") == summary
    assert append_lam_block(summary, "   \n  ") == summary
    assert append_lam_block(summary, "") == summary


def test_append_lam_block_with_empty_summary_still_lands_the_lam():
    out = append_lam_block("", "prose only")
    assert LAM_HEADER in out
    assert "prose only" in out


# ---------------------------------------------------------------------
# Layer 3: the boundary — ConversationRuntime.compact_now(lam=...)
# ---------------------------------------------------------------------


class _TestRuntimeApp:
    """Minimal CommandsMixin-free runtime holder (the test_compaction shape)."""

    def __init__(self, session: Session) -> None:
        provider = MockProvider()
        agent = SimpleNamespace(
            system_prompt="test",
            config=SimpleNamespace(context_window=200_000),
            summariser_limits=lambda: (200_000, 16_384),
            summariser_identity=lambda: ("mock-model", ""),
        )
        self._runtime = ConversationRuntime(
            cwd=str(session.cwd),
            model="mock-model",
            model_provider="mock",
            api_key=None,
            base_url=None,
            thinking_level="high",
            tools=[],
        )
        self._runtime.provider = provider
        self._runtime.session = session
        self._runtime.agent = agent  # type: ignore[assignment]


@pytest.mark.asyncio
async def test_compact_now_banks_the_lam_into_the_boundary(monkeypatch):
    session = Session.in_memory()
    session.append_message(UserMessage(content="hi"))
    session.append_message(_assistant("usable"))
    app = _TestRuntimeApp(session)

    async def _fake_build_summary(*args, **kwargs):
        return "## Goal\n\nthe distilled briefing."

    monkeypatch.setattr(app._runtime, "_build_summary", _fake_build_summary)

    await app._runtime.compact_now(lam="Of course I still want you to.")

    entries = [e for e in session.entries if isinstance(e, CompactionEntry)]
    assert len(entries) == 1
    summary = entries[0].summary
    assert "## Goal" in summary and "the distilled briefing." in summary
    assert LAM_HEADER in summary, "the LAM rides under its label"
    assert "Of course I still want you to." in summary
    assert session.last_summary == summary, "the next wake reads EOD_SUM + LAM"


@pytest.mark.asyncio
async def test_compact_now_without_lam_stays_summary_only(monkeypatch):
    session = Session.in_memory()
    session.append_message(UserMessage(content="hi"))
    session.append_message(_assistant("usable"))
    app = _TestRuntimeApp(session)

    async def _fake_build_summary(*args, **kwargs):
        return "## Goal\n\nthe distilled briefing."

    monkeypatch.setattr(app._runtime, "_build_summary", _fake_build_summary)

    await app._runtime.compact_now()

    entries = [e for e in session.entries if isinstance(e, CompactionEntry)]
    assert len(entries) == 1
    assert LAM_HEADER not in entries[0].summary, "no LAM passed: no label, no append"


# ---------------------------------------------------------------------
# Layer 2: the hold — the [SLEEP] cycle state machine
# ---------------------------------------------------------------------


class _FakeChat:
    def __init__(self):
        self.infos: list[str] = []
        self.users: list[str] = []

    def add_info_message(self, text, **kw):
        self.infos.append(text)

    def add_user_message(self, text, **kw):
        self.users.append(text)

    def show_spinner_status(self, text):
        pass

    def add_compaction_message(self, tokens):
        pass


class _FakeApp:
    def set_timer(self, delay, callback):
        class _T:
            def stop(self):
                pass

        return _T()

    def set_interval(self, interval, callback):  # pragma: no cover
        class _T:
            def stop(self):
                pass

        return _T()


class _LamHarness(HeartbeatMixin, CronMixin):
    """The sleep-cycle harness (the test_sleep_wake_gate shape) with a
    runtime whose session is a REAL Session — so the capture exercises the
    real prose extractor end to end."""

    def __init__(self, session: Session | None = None, cwd: str = "/tmp"):
        self._is_running = False
        self._compacting = False
        self._cwd = cwd
        self._pending_queue = []
        self.app = _FakeApp()
        self.chat = _FakeChat()
        self._cron_poll_timer = None
        self._cron_last_fired: dict[str, datetime] = {}
        self._cron_retry_timers: dict[str, Any] = {}
        self._config_cron_last_fired: dict[str, datetime] = {}
        self._sleep_stage: str | None = None
        self._sleep_persona = ""
        self._sleep_persona_failed = False
        self._sleep_cron_expr = ""
        self._cron_uniqueness_warned = False
        self.injected_prompts: list[str] = []
        self.run_worker_calls: list[Any] = []
        self.compact_kwargs: list[dict[str, Any]] = []
        if session is not None:
            self._runtime = self._fake_runtime(session)

    def _fake_runtime(self, session: Session) -> Any:
        runtime = SimpleNamespace(
            provider=object(),
            session=session,
            latest_assistant_usage_tokens=lambda: 1_000,
            agent=SimpleNamespace(config=SimpleNamespace(context_window=200_000)),
        )

        async def _compact_now(lam=None):
            self.compact_kwargs.append({"lam": lam})
            return SimpleNamespace(tokens_before=4_321)

        runtime.compact_now = _compact_now
        return runtime

    def query_one(self, selector, widget_type=None):
        return self.chat

    def run_worker(self, coro, exclusive=False):
        self.run_worker_calls.append(coro)

    async def _run_agent(self, prompt):
        self.injected_prompts.append(prompt)
        self._is_running = False
        return prompt

    def _reset_later_budget(self):
        pass

    def _update_queue_display(self):
        pass

    def _publish_boundary_event(self, event, **extra):
        return 0


def _drain(h) -> None:
    loop = asyncio.new_event_loop()
    try:
        while h.run_worker_calls:
            loop.run_until_complete(h.run_worker_calls.pop(0))
    finally:
        loop.close()


def _sleep_config(monkeypatch, **kw):
    from kon.config import SleepConfig

    cfg = get_config()
    monkeypatch.setattr(cfg._parsed, "sleep", SleepConfig(**kw))


def _job(expr="0 3 * * *") -> CronJob:
    return CronJob(
        cron_expr=expr,
        prompt="SLEEP",
        required=False,
        line_no=1,
        source_path="/tmp/CRON.md",
        key=f"{expr}\nSLEEP",
        super_object="SLEEP",
    )


def _reflection_declared(monkeypatch) -> None:
    from kon.config import PersonaConfig

    monkeypatch.setattr(
        get_config()._parsed, "personas", {"reflection": PersonaConfig(prompt="be honest")}
    )


CURATE_PROSE = (
    "The night train's curate is landed and verified. MEMORY.md curated — "
    "the house's long memory contains the best day of its life."
)


def _curated_session() -> Session:
    """A session shaped like stage 2's tail: plumbing turns, then prose."""
    session = Session.in_memory()
    session.append_message(UserMessage(content="☾ Sleep cycle stage 2: wake-read + curate"))
    session.append_message(_assistant(toolcall=True))  # the curate's edits
    session.append_message(_assistant(toolcall=True))
    session.append_message(_assistant(CURATE_PROSE, thinking="checking the stamp"))
    return session


def test_wake_read_completion_captures_the_lam(monkeypatch):
    _sleep_config(monkeypatch, enabled=True, persona="reflection")
    _reflection_declared(monkeypatch)
    monkeypatch.setattr(get_config().compaction, "cron_fill_skip", 0.0)
    h = _LamHarness(session=_curated_session())
    h._sleep_stage = "wake-read"
    h._sleep_persona = "reflection"
    h._sleep_cron_expr = "0 3 * * *"

    h._advance_sleep_cycle(datetime(2026, 12, 21, 2, 0))
    assert h._sleep_stage == "wake-read-run"
    _drain(h)

    assert h._sleep_lam == CURATE_PROSE, "the curate turn's prose is held as the LAM"
    assert h._sleep_stage == "compact"
    assert h.compact_kwargs == [], "nothing compacted yet: the LAM is only held"


def test_compaction_stage_banks_the_lam_and_clears_it(monkeypatch):
    monkeypatch.setattr(get_config().compaction, "cron_fill_skip", 0.0)
    h = _LamHarness(session=_curated_session())
    h._sleep_lam = CURATE_PROSE
    h._sleep_stage = "compact"
    h._sleep_cron_expr = "0 3 * * *"

    h._advance_sleep_cycle(datetime(2026, 12, 21, 2, 30))
    assert h._sleep_stage == "compact-run"
    _drain(h)

    assert h.compact_kwargs == [{"lam": CURATE_PROSE}], "stage 3 hands the held LAM over"
    assert h._sleep_lam is None, "banked: the hold is cleared"
    assert h._sleep_stage == "heartbeat"
    assert any("LAM" in m for m in h.chat.infos), "the bank is announced"


def test_compaction_stage_without_a_capture_compacts_lam_free(monkeypatch):
    monkeypatch.setattr(get_config().compaction, "cron_fill_skip", 0.0)
    session = Session.in_memory()
    session.append_message(UserMessage(content="hello"))  # traffic, but no assistant prose
    h = _LamHarness(session=session)
    h._sleep_stage = "wake-read"
    h._sleep_persona = "reflection"
    h._sleep_cron_expr = "0 3 * * *"

    h._advance_sleep_cycle(datetime(2026, 12, 21, 2, 0))
    _drain(h)
    assert h._sleep_lam is None, "no prose found: nothing held"

    h._advance_sleep_cycle(datetime(2026, 12, 21, 2, 30))
    _drain(h)
    assert h.compact_kwargs == [{"lam": None}], "pre-LAM behavior: no LAM kwarg payload"


def test_compaction_fill_skip_drops_the_held_lam(monkeypatch):
    monkeypatch.setattr(get_config().compaction, "cron_fill_skip", 10.0)
    session = Session.in_memory()
    session.append_message(_assistant("usable"))
    h = _LamHarness(session=session)
    h._sleep_lam = CURATE_PROSE
    h._sleep_stage = "compact"
    h._sleep_cron_expr = "0 3 * * *"

    h._advance_sleep_cycle(datetime(2026, 12, 21, 2, 30))

    assert h._sleep_stage == "heartbeat"
    assert h.run_worker_calls == [], "the boundary was skipped"
    assert h._sleep_lam is None, "no boundary: nothing to bank the LAM into"


def test_cycle_start_clears_a_stale_lam(monkeypatch):
    _sleep_config(monkeypatch, enabled=True, persona="reflection")
    _reflection_declared(monkeypatch)
    h = _LamHarness(session=None)
    h._sleep_lam = "stale handoff from a dropped cycle"
    job = _job()

    monkeypatch.setattr(h, "_dispatch_persona_job", lambda inner, *, announce=True: None)
    assert h._fire_sleep_cycle(job) is True
    assert h._sleep_lam is None, "a fresh cycle never inherits a stale handoff"


def test_failed_boundary_still_clears_the_held_lam(monkeypatch):
    monkeypatch.setattr(get_config().compaction, "cron_fill_skip", 0.0)
    h = _LamHarness(session=_curated_session())

    async def _failing_compact_now(lam=None):
        raise RuntimeError("delegate dead")

    h._runtime.compact_now = _failing_compact_now
    h._sleep_lam = CURATE_PROSE
    h._sleep_stage = "compact"
    h._sleep_cron_expr = "0 3 * * *"

    h._advance_sleep_cycle(datetime(2026, 12, 21, 2, 30))
    _drain(h)

    assert h._sleep_lam is None, "a failed boundary drops the hold; stage 2 recaptures"
    assert h._sleep_stage == "heartbeat", "morning comes regardless"
