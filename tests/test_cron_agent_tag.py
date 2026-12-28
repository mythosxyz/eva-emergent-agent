"""The ``Agent:/path/to/agent`` CRON.md tag: sub-agent job routing.

A tagged job is dispatched to a sub-agent workspace (headless eva process)
instead of being injected into this agent. Covers parsing (all three entry
kinds, tag orders, key identity) and the scheduler dispatch decisions.
"""

import asyncio
from datetime import datetime, timedelta
from typing import Any

import pytest

from kon.context.cron import (
    CronJob,
    find_cron,
    parse_cron_content,
    parse_cron_line,
    parse_later_line,
    parse_one_shot_line,
)
from kon.subagent import SubagentResult
from kon.ui.cron import CronMixin, _build_cron_prompt

# ---------------------------------------------------------------------
# Parsing: recurring jobs
# ---------------------------------------------------------------------


def test_agent_tag_after_req():
    result = parse_cron_line("0 3 * * * Nightly reflection REQ Agent:/opt/agents/reflecta")
    assert result == ("0 3 * * *", "Nightly reflection", True, "/opt/agents/reflecta", "", False)


def test_agent_tag_without_req():
    result = parse_cron_line("0 3 * * * Nightly reflection Agent:/opt/agents/reflecta")
    assert result == ("0 3 * * *", "Nightly reflection", False, "/opt/agents/reflecta", "", False)


def test_agent_tag_before_req():
    result = parse_cron_line("0 3 * * * Nightly reflection Agent:/opt/agents/reflecta REQ")
    assert result == ("0 3 * * *", "Nightly reflection", True, "/opt/agents/reflecta", "", False)


def test_agent_tag_accepts_relative_path():
    result = parse_cron_line("0 3 * * * reflect Agent:agents/reflecta")
    assert result == ("0 3 * * *", "reflect", False, "agents/reflecta", "", False)


def test_no_agent_tag_defaults_empty():
    result = parse_cron_line("0 3 * * * Nightly reflection REQ")
    assert result == ("0 3 * * *", "Nightly reflection", True, "", "", False)


def test_bare_agent_prefix_is_not_a_tag():
    # "Agent:" with an empty value stays part of the prompt
    result = parse_cron_line("0 3 * * * tell the Agent: hello")
    assert result == ("0 3 * * *", "tell the Agent: hello", False, "", "", False)


def test_agent_word_inside_prompt_not_trailing():
    result = parse_cron_line("0 3 * * * ask Agent:bob for the report now")
    assert result == ("0 3 * * *", "ask Agent:bob for the report now", False, "", "", False)


def test_sys_tag_with_agent_tag():
    result = parse_cron_line("0 3 * * * Nightly reflection SYS Agent:/opt/agents/reflecta")
    assert result == ("0 3 * * *", "Nightly reflection", True, "/opt/agents/reflecta", "", True)


# ---------------------------------------------------------------------
# Parsing: one-shots and LATER
# ---------------------------------------------------------------------


def test_oneshot_agent_tag():
    result = parse_one_shot_line("2026-08-25-18-00-00 Remind the operator REQ Agent:~/agents/rem")
    assert result is not None
    stamp, run_at, prompt, required, agent, persona, system = result
    assert stamp == "2026-08-25-18-00-00"
    assert run_at == datetime(2026, 8, 25, 18, 0, 0)
    assert prompt == "Remind the operator"
    assert required is True
    assert agent == "~/agents/rem"
    assert persona == ""
    assert system is False


def test_later_agent_tag():
    assert parse_later_line("LATER Check stats Agent:/opt/agents/stats") == (
        "Check stats",
        False,
        False,
        "/opt/agents/stats",
        "",
        False,
    )
    assert parse_later_line("LATER Recall ONE REQ Agent:agents/id") == (
        "Recall",
        True,
        True,
        "agents/id",
        "",
        False,
    )


# ---------------------------------------------------------------------
# parse_cron_content / find_cron: the agent field reaches CronJob
# ---------------------------------------------------------------------


def test_parse_content_carries_agent():
    jobs = parse_cron_content(
        "0 3 * * * a REQ Agent:/a\n"
        "0 4 * * * b\n"
        "2026-08-25-18-00-00 c Agent:/c\n"
        "LATER d ONE REQ Agent:/d\n",
        "/tmp/CRON.md",
    )
    by_prompt = {job.prompt: job for job in jobs}
    assert by_prompt["a"].agent == "/a"
    assert by_prompt["b"].agent == ""
    assert by_prompt["c"].agent == "/c"
    assert by_prompt["d"].agent == "/d"


def test_agent_tag_distinguishes_job_keys():
    jobs = parse_cron_content(
        "0 3 * * * same prompt\n0 3 * * * same prompt Agent:/a\n", "/tmp/CRON.md"
    )
    assert len(jobs) == 2
    assert jobs[0].key != jobs[1].key


def test_find_cron_sees_agent_jobs(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "CRON.md").write_text("0 3 * * * nightly REQ Agent:./reflecta\n", encoding="utf-8")
    parsed = find_cron(str(tmp_path))
    assert parsed is not None and len(parsed.jobs) == 1
    job = parsed.jobs[0]
    assert job.agent == "./reflecta"


# ---------------------------------------------------------------------
# The dispatch prompt
# ---------------------------------------------------------------------


def test_build_cron_prompt_carries_agent_attr():
    job = CronJob(
        cron_expr="0 3 * * *",
        prompt="do it",
        required=True,
        line_no=1,
        source_path="/tmp/CRON.md",
        key="k",
        agent="/opt/a&b",
    )
    prompt = _build_cron_prompt(job)
    assert 'agent="/opt/a&amp;b"' in prompt
    assert "sub-agent" in prompt
    assert "do it" in prompt


# ---------------------------------------------------------------------
# Scheduler dispatch
# ---------------------------------------------------------------------


class _FakeTimer:
    def stop(self):
        pass


class _FakeApp:
    def set_timer(self, delay, callback):
        return _FakeTimer()

    def set_interval(self, interval, callback):
        return _FakeTimer()


class _Harness(CronMixin):
    def __init__(self, is_running: bool = False):
        self._is_running = is_running
        self._compacting = False
        self._cwd = "/tmp"
        self._pending_queue: list[tuple[str, str]] = []
        self.app = _FakeApp()
        self.injected_prompts: list[str] = []
        self.run_worker_calls: list[Any] = []
        self.infos: list[str] = []
        self.warnings: list[str] = []
        self._cron_poll_timer = None
        self._cron_last_fired: dict[str, datetime] = {}
        self._cron_retry_timers: dict[str, Any] = {}

    def query_one(self, selector, widget_type=None):
        harness = self

        class _FakeChat:
            def add_user_message(self, content, **kw):
                pass

            def add_info_message(self, message, error=False, warning=False):
                (harness.warnings if warning else harness.infos).append(message)

        return _FakeChat()

    def run_worker(self, coro, exclusive=False):
        self.run_worker_calls.append(coro)

    def _run_agent(self, prompt):
        self.injected_prompts.append(prompt)
        return _Recorded(prompt)

    def _update_queue_display(self):
        pass

    def _reset_later_budget(self):
        pass


class _Recorded:
    def __init__(self, prompt):
        self.prompt = prompt

    def __await__(self):
        if False:
            yield  # pragma: no cover
        return self.prompt


def _agent_job(required=False, agent="/opt/agents/reflecta", kind="cron"):
    line = "* * * * * reflect"
    if kind == "oneshot":
        line = "2026-08-25-18-00-00 reflect"
    suffix = (" REQ" if required else "") + (f" Agent:{agent}" if agent else "")
    jobs = parse_cron_content(line + suffix + "\n", "/tmp/CRON.md")
    assert len(jobs) == 1
    return jobs[0]


def test_due_agent_job_dispatches_even_when_busy():
    """Sub-agent jobs don't care about THIS agent's busy state — dispatch always."""
    h = _Harness(is_running=True)
    job = _agent_job()
    baseline = datetime(2026, 7, 10, 9, 0, 0)
    h._cron_last_fired[job.key] = baseline

    h._evaluate_job(job, baseline + timedelta(seconds=90))

    assert h.injected_prompts == []
    assert len(h.run_worker_calls) == 1
    assert any("sub-agent" in m for m in h.infos)
    h.run_worker_calls[0].close()


def test_agent_job_dispatch_resolves_relative_agent_path(tmp_path):
    h = _Harness()
    job = _agent_job(agent="./reflecta")

    h._dispatch_agent_job(job)

    assert any("reflecta" in m for m in h.infos)
    coro = h.run_worker_calls[0]
    # the coroutine captures the resolved dir; sanity check via its close
    coro.close()


@pytest.mark.asyncio
async def test_run_agent_job_reports_success(monkeypatch):
    h = _Harness()
    job = _agent_job()

    async def fake_run(agent_dir, prompt, **kw):
        assert str(agent_dir).endswith("reflecta")
        assert "reflect" in prompt
        return SubagentResult(agent_path=str(agent_dir), returncode=0, stdout_tail="done")

    monkeypatch.setattr("kon.subagent.run_subagent_prompt", fake_run)
    await h._run_agent_job(job, "/opt/agents/reflecta")
    assert any("finished" in m for m in h.infos)
    assert h.warnings == []


@pytest.mark.asyncio
async def test_req_agent_job_retries_on_busy(monkeypatch):
    h = _Harness()
    job = _agent_job(required=True)
    calls = []

    async def fake_run(agent_dir, prompt, **kw):
        calls.append(1)
        # busy until the second attempt
        if len(calls) < 2:
            return SubagentResult(
                agent_path=str(agent_dir),
                returncode=2,
                stderr_tail="session x is already being run by another process (pid 1)",
            )
        return SubagentResult(agent_path=str(agent_dir), returncode=0)

    async def fake_sleep(delay):
        pass

    monkeypatch.setattr("kon.subagent.run_subagent_prompt", fake_run)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    await h._run_agent_job(job, "/opt/agents/reflecta")
    assert len(calls) == 2
    assert any("finished" in m for m in h.infos)


@pytest.mark.asyncio
async def test_non_req_agent_job_does_not_retry(monkeypatch):
    h = _Harness()
    job = _agent_job(required=False)
    calls = []

    async def fake_run(agent_dir, prompt, **kw):
        calls.append(1)
        return SubagentResult(
            agent_path=str(agent_dir),
            returncode=2,
            stderr_tail="session x is already being run by another process (pid 1)",
        )

    monkeypatch.setattr("kon.subagent.run_subagent_prompt", fake_run)
    await h._run_agent_job(job, "/opt/agents/reflecta")
    assert len(calls) == 1
    assert any("busy" in m for m in h.warnings)


@pytest.mark.asyncio
async def test_failed_agent_job_reports_warning(monkeypatch):
    h = _Harness()
    job = _agent_job()

    async def fake_run(agent_dir, prompt, **kw):
        return SubagentResult(agent_path=str(agent_dir), returncode=1, stderr_tail="boom")

    monkeypatch.setattr("kon.subagent.run_subagent_prompt", fake_run)
    await h._run_agent_job(job, "/opt/agents/reflecta")
    assert any("failed" in m for m in h.warnings)


def test_oneshot_agent_job_dispatches_and_archives(tmp_path):
    h = _Harness()
    cron_md = tmp_path / "CRON.md"
    cron_md.write_text("2026-08-25-18-00-00 reflect once Agent:./reflecta\n", encoding="utf-8")
    jobs = parse_cron_content(cron_md.read_text(), str(cron_md))
    job = jobs[0]
    assert job.agent == "./reflecta"

    h._fire_one_shot(job)

    assert len(h.run_worker_calls) == 1
    h.run_worker_calls[0].close()
    content = cron_md.read_text()
    assert content.startswith("# 2026-08-25-18-00-00 reflect once Agent:./reflecta")
    assert "# (executed" in content
    assert "delivered" in content


def test_enqueue_path_never_used_for_agent_jobs():
    """Even in the force-enqueue retry flow an agent job dispatches instead."""
    h = _Harness(is_running=True)
    job = _agent_job(required=True)

    h._fire_cron_job(job)
    assert h._pending_queue == []
    assert len(h.run_worker_calls) == 1
    h.run_worker_calls[0].close()


def test_agent_jobs_are_not_injected_locally():
    h = _Harness(is_running=False)
    job = _agent_job()
    h._fire_cron_job(job)
    assert h.injected_prompts == []
    assert h._is_running is False
    h.run_worker_calls[0].close()
