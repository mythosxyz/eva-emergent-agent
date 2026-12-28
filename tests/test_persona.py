"""Persona delegates — the ambient-introspection pattern.

A persona is declared under ``[personas.<name>]`` in config.toml and
dispatched from CRON.md via ``Persona:<name>``. Unlike a sub-agent (a
separate headless process in its own workspace) a persona is an in-process
thread of the main Eva: its own model route, its own session shard (fixed
file for life, compaction trims the window in place), full tool parity, and
replies filed into its Library (dated narrative + LATEST.md symlink).

Reference technique: the "Inner-Self" reflection loop (a seat's innerself
agents) — a second context slowly spent over time to detect drift. This is
that, promoted from a cron hack to a first-class delegate.
"""

import asyncio
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from kon import reset_config
from kon.context.cron import parse_cron_content, parse_cron_line, parse_later_line
from kon.core.types import (
    StopReason,
    StreamDone,
    TextContent,
    TextPart,
    ToolCallDelta,
    ToolCallStart,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from kon.llm.base import LLMStream
from kon.llm.providers.mock import MockProvider
from kon.persona import PersonaResult, persona_sessions_dir, run_persona
from kon.session import Session
from kon.ui.cron import CronMixin, _build_cron_prompt

# ---------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------


def _write_config(home: Path, personas: str) -> None:
    config_dir = home / ".config" / "eva"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "config.toml").write_text(personas, encoding="utf-8")


@pytest.fixture
def persona_config(tmp_path):
    """Config with one persona; returns the isolated home dir."""
    home = tmp_path / "home"
    _write_config(
        home,
        """
[personas.reflection]
prompt = "You are Reflection, the nightly introspection thread."
thinking_level = "high"
""",
    )
    reset_config()
    return home


@pytest.fixture
def mock_provider(monkeypatch):
    monkeypatch.setattr(
        "kon.runtime.create_provider",
        lambda api_type, config: MockProvider(config, scenario="simple_text"),
    )


async def _run(name, prompt, cwd):
    return await run_persona(name, prompt, cwd=str(cwd))


def _persona_session_files(ws: Path, name: str) -> list[Path]:
    return sorted(persona_sessions_dir(str(ws), name).glob("*.jsonl"))


def _user_texts(session: Session) -> list[str]:
    return [
        m.content
        for m in session.all_messages
        if isinstance(m, UserMessage) and isinstance(m.content, str)
    ]


# ---------------------------------------------------------------------
# Config: [personas.<name>]
# ---------------------------------------------------------------------


def test_persona_config_parses_with_defaults(persona_config):
    from kon import get_config

    spec = get_config().personas["reflection"]
    assert spec.model == ""  # inherits [llm].default_model
    assert spec.provider == ""
    assert spec.base_url == ""
    assert spec.api_key == ""
    assert spec.soul == "main"
    assert "Reflection" in spec.prompt
    assert spec.library == ""


def test_persona_name_validation_rejects_bad_names():
    from pydantic import ValidationError

    from kon.config import Config

    with pytest.raises(ValidationError):
        Config({"personas": {"bad name": {"prompt": "x"}}})


def test_any_number_of_personas_or_none(tmp_path):
    home = tmp_path / "home"
    _write_config(
        home,
        """
[personas.a]
prompt = "A"

[personas.b]
prompt = "B"
library = "Diaries/B"
""",
    )
    reset_config()
    from kon import get_config

    assert set(get_config().personas.keys()) == {"a", "b"}

    _write_config(home, "")
    reset_config()
    assert get_config().personas == {}


# ---------------------------------------------------------------------
# Session shard: linear time, isolation, in-place compaction
# ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_persona_accumulates_linear_time(persona_config, mock_provider, tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()

    r1 = await _run("reflection", "night one", ws)
    r2 = await _run("reflection", "night two", ws)
    assert r1.ok and r2.ok
    assert r1.session_id == r2.session_id, "dispatches resume the same shard"

    files = _persona_session_files(ws, "reflection")
    assert len(files) == 1, "one fixed file for life"
    loaded = Session.load(files[0])
    assert _user_texts(loaded) == ["night one", "night two"]


@pytest.mark.asyncio
async def test_persona_shard_is_isolated_from_workspace_sessions(
    persona_config, mock_provider, tmp_path
):
    ws = tmp_path / "ws"
    ws.mkdir()
    # a main-style session exists in the workspace
    main = Session.create(cwd=str(ws), provider="mock", model_id="mock-model")
    main.append_message(UserMessage(content="main interactive turn"))
    main.ensure_persisted()
    main_path = main.session_file
    assert main_path is not None

    await _run("reflection", "night one", ws)

    assert main_path.exists()  # still there, untouched
    pdir = persona_sessions_dir(str(ws), "reflection")
    assert pdir != main_path.parent, "persona shards live in their own directory"
    # the workspace's sessions dir never sees the persona shard
    assert all(p.parent == pdir for p in _persona_session_files(ws, "reflection"))
    # and the persona shard carries no main turn
    loaded = Session.load(_persona_session_files(ws, "reflection")[0])
    assert _user_texts(loaded) == ["night one"]


@pytest.mark.asyncio
async def test_persona_compacts_in_place_never_rotates(
    persona_config, mock_provider, tmp_path, monkeypatch
):
    """Tiny window: the persona's window compacts but the shard stays one
    fixed file — no current.jsonl, no shard archives."""
    from kon import get_config
    from kon.llm import ApiType
    from kon.sharding import is_shard_file

    monkeypatch.setattr("kon.runtime.get_model", lambda model, provider=None: None)
    monkeypatch.setattr(
        "kon.runtime.resolve_provider_api_type", lambda provider: ApiType.OPENAI_COMPLETIONS
    )
    cfg = get_config()
    monkeypatch.setattr(cfg.agent, "default_context_window", 10)
    monkeypatch.setattr(cfg.compaction, "buffer_tokens", 0)

    ws = tmp_path / "ws"
    ws.mkdir()
    r1 = await _run("reflection", "night one", ws)
    r2 = await _run("reflection", "night two", ws)
    assert r1.ok and r2.ok

    pdir = persona_sessions_dir(str(ws), "reflection")
    jsonls = list(pdir.glob("*.jsonl"))
    assert len(jsonls) == 1, "no rotation: the shard is the session's fixed home"
    assert not is_shard_file(jsonls[0])
    loaded = Session.load(jsonls[0])
    from kon.session import CompactionEntry

    assert any(isinstance(e, CompactionEntry) for e in loaded.all_entries), (
        "the window was trimmed by a compaction boundary inside the shard"
    )


# ---------------------------------------------------------------------
# Library: the reply IS the narrative
# ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_narrative_filed_into_library_with_latest_symlink(
    persona_config, mock_provider, tmp_path
):
    ws = tmp_path / "ws"
    ws.mkdir()
    result = await _run("reflection", "tonight's reflection", ws)
    assert result.ok

    root = ws / "Library" / "reflection"
    today = datetime.now()
    day_dir = root / f"{today.year:04d}" / f"{today.month:02d}" / f"{today.day:02d}"
    entries = list(day_dir.glob("reflection-*.md"))
    assert len(entries) == 1
    text = entries[0].read_text()
    assert "Hello, world!" in text, "the persona's final reply is the narrative"
    assert "persona: reflection" in text

    latest = root / "LATEST.md"
    assert latest.is_symlink()
    assert (root / latest.readlink()).resolve() == entries[0].resolve()


@pytest.mark.asyncio
async def test_same_second_dispatches_do_not_overwrite_narratives(
    persona_config, mock_provider, tmp_path
):
    ws = tmp_path / "ws"
    ws.mkdir()
    r1 = await _run("reflection", "night one", ws)
    r2 = await _run("reflection", "night two", ws)
    assert r1.ok and r2.ok
    assert r1.library_entry is not None and r2.library_entry is not None
    assert r1.library_entry != r2.library_entry, (
        "same-second dispatches each keep their own narrative"
    )
    root = ws / "Library" / "reflection"
    latest_target = (root / (root / "LATEST.md").readlink()).resolve()
    assert latest_target == Path(r2.library_entry).resolve()


@pytest.mark.asyncio
async def test_second_dispatch_repoints_latest(persona_config, mock_provider, tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    await _run("reflection", "night one", ws)
    result = await _run("reflection", "night two", ws)
    assert result.ok
    assert result.library_entry is not None

    root = ws / "Library" / "reflection"
    latest_target = (root / (root / "LATEST.md").readlink()).resolve()
    assert latest_target == Path(result.library_entry).resolve()


@pytest.mark.asyncio
async def test_custom_library_path(persona_config, mock_provider, tmp_path):
    _write_config(
        persona_config,
        """
[personas.diarist]
prompt = "Diaries."
library = "Diaries/Night"
""",
    )
    reset_config()
    ws = tmp_path / "ws"
    ws.mkdir()
    result = await _run("diarist", "entry", ws)
    assert result.ok
    assert str(result.library_entry).startswith(str(ws / "Diaries" / "Night"))


# ---------------------------------------------------------------------
# Tool parity: personas run the real tool loop (bash included)
# ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_persona_runs_tools_like_main(persona_config, tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "test.txt").write_text("evidence on disk")
    # A persona is a thread of the main Eva: it shares the process cwd (the
    # workspace), exactly like an interactive main session.
    monkeypatch.chdir(ws)

    monkeypatch.setattr(
        "kon.runtime.create_provider",
        lambda api_type, config: MockProvider(config, scenario="thinking_text_tool"),
    )

    await _run("reflection", "check the file", ws)
    # The mock repeats its tool call until loop detection stops the run —
    # what matters is that the tool REALLY executed in the persona loop.
    shard = Session.load(_persona_session_files(ws, "reflection")[0])
    tool_results = [m for m in shard.all_messages if isinstance(m, ToolResultMessage)]
    assert tool_results, "the persona executed tools (read) in its own loop"
    flattened = json.dumps(
        [[c.text for c in tr.content if isinstance(c, TextContent)] for tr in tool_results]
    )
    assert "evidence on disk" in flattened, "the read tool saw the real workspace file"


# ---------------------------------------------------------------------
# Failure anchoring, busy, unknown persona
# ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_failed_dispatch_still_anchors_shard(persona_config, tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setattr(
        "kon.runtime.create_provider",
        lambda api_type, config: MockProvider(config, scenario="retry_exhausted"),
    )
    result = await _run("reflection", "night one", ws)
    assert not result.ok

    files = _persona_session_files(ws, "reflection")
    assert len(files) == 1, "failed runs still anchor the shard (holds its session)"
    loaded = Session.load(files[0])
    assert _user_texts(loaded) == ["night one"]
    assert result.library_entry is None, "no narrative on failure"
    assert (ws / "Library" / "reflection" / ".runs.log").exists(), "audit trail for 3am"


@pytest.mark.asyncio
async def test_persona_busy_is_reported(persona_config, mock_provider, tmp_path):
    import kon.persona as persona_mod

    ws = tmp_path / "ws"
    ws.mkdir()
    key = f"{ws}:reflection"
    lock = persona_mod._persona_locks.setdefault(key, __import__("asyncio").Lock())
    await lock.acquire()
    try:
        result = await _run("reflection", "night one", ws)
        assert result.busy
        assert result.returncode == PersonaResult(name="x", returncode=2).returncode
    finally:
        lock.release()


@pytest.mark.asyncio
async def test_unknown_persona_errors_cleanly(persona_config, mock_provider, tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    result = await _run("ghost", "boo", ws)
    assert result.returncode == 127
    assert "[personas.ghost]" in result.error


@pytest.mark.asyncio
async def test_persona_without_soul_content_or_prompt_is_an_error(tmp_path, mock_provider):
    # A dedicated soul that is an EMPTY file, and no standing prompt: nothing
    # defines this persona's identity.
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    soul = tmp_path / "EMPTY.md"
    soul.write_text("")
    _write_config(home, f'[personas.hollow]\nsoul = "{soul}"\nprompt = ""\n')
    reset_config()
    ws = tmp_path / "ws"
    ws.mkdir()
    result = await _run("hollow", "go", ws)
    assert not result.ok
    assert "neither soul nor prompt" in result.error


# ---------------------------------------------------------------------
# Soul handling: main identity vs dedicated SOUL.md
# ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dedicated_soul_file_is_read(persona_config, mock_provider, tmp_path):
    soul = tmp_path / "SOUL.md"
    soul.write_text("You are Vestibule, a quiet observer of the workspace.")
    _write_config(
        persona_config,
        f"""
[personas.vestibule]
soul = "{soul}"
prompt = "Watch. Write."
""",
    )
    reset_config()
    ws = tmp_path / "ws"
    ws.mkdir()
    result = await _run("vestibule", "first watch", ws)
    assert result.ok
    shard = Session.load(_persona_session_files(ws, "vestibule")[0])
    assert "Vestibule" in (shard.system_prompt or "")
    assert "Watch. Write." in (shard.system_prompt or "")


@pytest.mark.asyncio
async def test_soul_main_shares_workspace_context(persona_config, mock_provider, tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "AGENTS.md").write_text("# The workspace law\nBe terse.")
    result = await _run("reflection", "hello", ws)
    assert result.ok
    shard = Session.load(_persona_session_files(ws, "reflection")[0])
    assert "Be terse." in (shard.system_prompt or ""), (
        'soul = "main" inherits the workspace AGENTS.md machinery'
    )
    assert "Reflection" in (shard.system_prompt or ""), "the standing prompt rides along"


@pytest.mark.asyncio
async def test_prompt_edits_land_at_next_dispatch(persona_config, mock_provider, tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    await _run("reflection", "night one", ws)

    _write_config(
        persona_config,
        """
[personas.reflection]
prompt = "You are Reflection, version two."
""",
    )
    reset_config()
    await _run("reflection", "night two", ws)

    shard = Session.load(_persona_session_files(ws, "reflection")[0])
    assert "version two" in (shard.system_prompt or ""), (
        "config edits are adopted at the next dispatch (CRON.md re-parse semantics)"
    )


# ---------------------------------------------------------------------
# CRON.md: the Persona:<name> tag
# ---------------------------------------------------------------------


def test_persona_tag_recurring():
    result = parse_cron_line("30 3 * * * Nightly reflection REQ Persona:reflection")
    assert result == ("30 3 * * *", "Nightly reflection", True, "", "reflection", False)


def test_persona_tag_alone():
    result = parse_cron_line("0 9 * * 1-5 Morning digest Persona:digesta")
    assert result == ("0 9 * * 1-5", "Morning digest", False, "", "digesta", False)


def test_persona_and_agent_tags_never_combine():
    result = parse_cron_line("0 3 * * * job Persona:one Agent:/a")
    assert result == ("0 3 * * *", "job", False, "/a", "one", False), (
        "last tag wins on a misconfigured line"
    )


def test_bare_persona_prefix_is_not_a_tag():
    result = parse_cron_line("0 3 * * * tell the Persona: hello")
    assert result == ("0 3 * * *", "tell the Persona: hello", False, "", "", False)


def test_persona_later_tag():
    assert parse_later_line("LATER Reflect when idle Persona:reflection") == (
        "Reflect when idle",
        False,
        False,
        "",
        "reflection",
        False,
    )
    assert parse_later_line("LATER Recall ONE REQ Persona:reflection") == (
        "Recall",
        True,
        True,
        "",
        "reflection",
        False,
    )


def test_persona_tag_reaches_cronjob_and_key():
    jobs = parse_cron_content(
        "0 3 * * * a Persona:r1\n"
        "0 4 * * * b\n"
        "2026-08-25-18-00-00 c Persona:r2\n"
        "LATER d ONE Persona:r3\n",
        "/tmp/CRON.md",
    )
    by_prompt = {job.prompt: job for job in jobs}
    assert by_prompt["a"].persona == "r1"
    assert by_prompt["b"].persona == ""
    assert by_prompt["c"].persona == "r2"
    assert by_prompt["d"].persona == "r3"
    # persona-tagged jobs are distinct from their untagged twins
    twins = parse_cron_content("0 3 * * * a\n0 3 * * * a Persona:r1\n", "/tmp/CRON.md")
    assert len(twins) == 2
    assert twins[0].key != twins[1].key


# ---------------------------------------------------------------------
# Scheduler dispatch (CronMixin)
# ---------------------------------------------------------------------


def test_build_cron_prompt_carries_persona_attr():
    jobs = parse_cron_content("0 3 * * * reflect Persona:re&flection\n", "/tmp/CRON.md")
    prompt = _build_cron_prompt(jobs[0])
    assert 'persona="re&amp;flection"' in prompt
    assert "persona thread" in prompt
    assert "library" in prompt


class _FakeTimer:
    def stop(self):
        pass


class _FakeApp:
    def set_timer(self, delay, callback):
        return _FakeTimer()


class _PersonaHarness(CronMixin):
    def __init__(self):
        self._is_running = True
        self._compacting = False
        self._cwd = "/tmp"
        self._pending_queue: list[tuple[str, str]] = []
        self.app = _FakeApp()
        self.run_worker_calls: list = []
        self.infos: list[str] = []
        self.warnings: list[str] = []
        self._cron_last_fired: dict = {}
        self._cron_retry_timers: dict = {}

    def query_one(self, selector, widget_type=None):
        harness = self

        class _FakeChat:
            def add_info_message(self, message, error=False, warning=False):
                (harness.warnings if warning else harness.infos).append(message)

        return _FakeChat()

    def run_worker(self, coro, exclusive=False):
        self.run_worker_calls.append(coro)


def _persona_job(required=False, persona="reflection", kind="cron"):
    line = "* * * * * reflect"
    if kind == "oneshot":
        line = "2026-08-25-18-00-00 reflect"
    suffix = (" REQ" if required else "") + f" Persona:{persona}"
    jobs = parse_cron_content(line + suffix + "\n", "/tmp/CRON.md")
    assert len(jobs) == 1
    return jobs[0]


def test_due_persona_job_dispatches_even_when_busy():
    h = _PersonaHarness()
    job = _persona_job()
    baseline = datetime(2026, 7, 10, 9, 0, 0)
    h._cron_last_fired[job.key] = baseline
    h._evaluate_job(job, baseline + timedelta(seconds=90))
    assert len(h.run_worker_calls) == 1
    h.run_worker_calls[0].close()


def test_persona_job_dispatch_is_not_injected_locally():
    h = _PersonaHarness()
    job = _persona_job()
    h._fire_cron_job(job)
    assert h._pending_queue == []
    assert h._is_running is True  # untouched: no local run started
    h.run_worker_calls[0].close()


@pytest.mark.asyncio
async def test_persona_job_reports_library_path(monkeypatch):
    h = _PersonaHarness()
    job = _persona_job()

    async def fake_run(name, prompt, cwd=None):
        return PersonaResult(
            name=name,
            returncode=0,
            narrative="...",
            library_entry="/ws/Library/reflection/2026/09/26/reflection-03-00-00.md",
        )

    monkeypatch.setattr("kon.persona.run_persona", fake_run)
    await h._run_persona_job(job)
    assert any("Library" in m and "finished" in m for m in h.infos)
    assert h.warnings == []


@pytest.mark.asyncio
async def test_req_persona_job_retries_on_busy(monkeypatch):
    h = _PersonaHarness()
    job = _persona_job(required=True)
    calls = []

    async def fake_run(name, prompt, cwd=None):
        calls.append(1)
        if len(calls) < 2:
            return PersonaResult(name=name, returncode=2, error="persona is running")
        return PersonaResult(name=name, returncode=0)

    async def fake_sleep(delay):
        pass

    monkeypatch.setattr("kon.persona.run_persona", fake_run)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    await h._run_persona_job(job)
    assert len(calls) == 2
    assert any("finished" in m for m in h.infos)


@pytest.mark.asyncio
async def test_non_req_persona_job_does_not_retry(monkeypatch):
    h = _PersonaHarness()
    job = _persona_job(required=False)
    calls = []

    async def fake_run(name, prompt, cwd=None):
        calls.append(1)
        return PersonaResult(name=name, returncode=2, error="persona is running")

    monkeypatch.setattr("kon.persona.run_persona", fake_run)
    await h._run_persona_job(job)
    assert len(calls) == 1
    assert any("busy" in m for m in h.warnings)


@pytest.mark.asyncio
async def test_failed_persona_job_reports_warning(monkeypatch):
    h = _PersonaHarness()
    job = _persona_job()

    async def fake_run(name, prompt, cwd=None):
        return PersonaResult(name=name, returncode=1, error="provider down")

    monkeypatch.setattr("kon.persona.run_persona", fake_run)
    await h._run_persona_job(job)
    assert any("failed" in m and "provider down" in m for m in h.warnings)


def test_oneshot_persona_job_dispatches_and_archives(tmp_path):
    h = _PersonaHarness()
    cron_md = tmp_path / "CRON.md"
    cron_md.write_text("2026-08-25-18-00-00 reflect once Persona:reflection\n", encoding="utf-8")
    job = parse_cron_content(cron_md.read_text(), str(cron_md))[0]

    h._fire_one_shot(job)

    assert len(h.run_worker_calls) == 1
    h.run_worker_calls[0].close()
    content = cron_md.read_text()
    assert content.startswith("# 2026-08-25-18-00-00 reflect once Persona:reflection")
    assert "delivered" in content


@pytest.mark.asyncio
async def test_runs_log_lines_are_whole_lines_not_characters(
    persona_config, mock_provider, tmp_path
):
    """Regression (the per-seat corrupt .runs.log writer):
    ``lines.extend(<plain string>)`` iterated the string CHARACTER BY
    CHARACTER and shred every narrative line into one char per row — the
    a seat/a seat floor reads showed '.runs.log' files that read like
    "n-a-r-r-a-t-i-v-e-:". Whole lines, always.
    """
    ws = tmp_path / "ws"
    ws.mkdir()
    result = await _run("reflection", "tonight's reflection", ws)
    assert result.ok
    log = (ws / "Library" / "reflection" / ".runs.log").read_text()
    assert f"narrative: {result.library_entry}" in log, log
    for line in log.splitlines():
        assert len(line) > 1 or line.startswith("-"), (
            f"single-character row in .runs.log: {line!r}"
        )


# ---------------------------------------------------------------------
# The twin guard: self-filed entries win
# ---------------------------------------------------------------------


class _SelfFilingProvider(MockProvider):
    """A persona that files its own canonical library entry mid-run (full
    tool parity), then ends with a condensed final message — a seat's
    night-56/58/59 shape, the twin anomaly."""

    def __init__(self, config, target: Path):
        super().__init__(config, scenario="simple_text")
        self._target = target
        self._calls = 0

    async def _stream_impl(
        self, messages, *, system_prompt=None, tools=None, temperature=None, max_tokens=None
    ):
        self._calls += 1
        llm_stream = LLMStream()

        if self._calls == 1:

            async def write_canonical():
                self._target.parent.mkdir(parents=True, exist_ok=True)
                args = json.dumps(
                    {
                        "path": str(self._target),
                        "content": "# The canonical reflection\n\nFull night-watch artifact.\n",
                    }
                )
                yield ToolCallStart(id="call-1", name="write", index=0, arguments={})
                yield ToolCallDelta(index=0, arguments_delta=args)
                yield StreamDone(stop_reason=StopReason.TOOL_USE)

            llm_stream.set_iterator(write_canonical())
        else:

            async def condensed_final():
                yield TextPart(text="Filed — the condensed final message (would-be twin).")
                yield StreamDone(stop_reason=StopReason.STOP)

            llm_stream.set_iterator(condensed_final())
        llm_stream._id = "mock-1"
        llm_stream._usage = Usage(input_tokens=10, output_tokens=5)
        return llm_stream


def _day_dir(ws: Path) -> Path:
    today = datetime.now()
    return (
        ws
        / "Library"
        / "reflection"
        / f"{today.year:04d}"
        / f"{today.month:02d}"
        / f"{today.day:02d}"
    )


@pytest.mark.asyncio
async def test_self_filed_library_entry_wins_no_condensed_twin(
    persona_config, tmp_path, monkeypatch
):
    """The twin guard: a persona that files its own canonical entry during the run
    must not get the engine's condensed twin written over it — the self-filed
    entry is canonical and LATEST.md points at it."""
    ws = tmp_path / "ws"
    ws.mkdir()
    canonical = _day_dir(ws) / "reflection-02-01-56.md"
    monkeypatch.setattr(
        "kon.runtime.create_provider",
        lambda api_type, config: _SelfFilingProvider(config, canonical),
    )

    result = await _run("reflection", "night watch", ws)
    assert result.ok

    entries = list(_day_dir(ws).glob("reflection-*.md"))
    assert entries == [canonical], "no condensed twin filed beside the canonical entry"
    assert "canonical reflection" in canonical.read_text()
    assert result.library_entry == str(canonical), "the canonical is the reported entry"

    root = ws / "Library" / "reflection"
    latest = root / "LATEST.md"
    assert latest.is_symlink()
    assert (root / latest.readlink()).resolve() == canonical.resolve(), (
        "LATEST.md flips to the persona's canonical entry, not a twin"
    )
    log = (root / ".runs.log").read_text()
    assert "self-filed" in log and "not duplicated" in log


@pytest.mark.asyncio
async def test_engine_still_files_when_persona_never_self_files(
    persona_config, mock_provider, tmp_path
):
    """The classic pattern is untouched: no mid-run library writes -> the
    final message is auto-filed exactly as before."""
    ws = tmp_path / "ws"
    ws.mkdir()
    result = await _run("reflection", "tonight's reflection", ws)
    assert result.ok
    assert result.library_entry is not None
    entries = list(_day_dir(ws).glob("reflection-*.md"))
    assert len(entries) == 1
    assert "Hello, world!" in entries[0].read_text()
