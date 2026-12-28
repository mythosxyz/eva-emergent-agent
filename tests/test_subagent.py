"""The sub-agent dispatch runner (kon.subagent).

Uses ``EVA_BIN`` to point dispatch at tiny stand-in commands — the module
under test only needs *a* process with a known exit code and output.
"""

import sys

import pytest

from kon.subagent import BUSY_MARKER, SubagentResult, resolve_agent_dir, run_subagent_prompt


@pytest.fixture
def agent_ws(tmp_path):
    ws = tmp_path / "reflecta"
    ws.mkdir()
    return ws


def test_resolve_agent_dir_absolute(tmp_path):
    assert resolve_agent_dir(str(tmp_path)) == tmp_path.resolve()


def test_resolve_agent_dir_expands_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert resolve_agent_dir("~/agents/id") == (tmp_path / "agents" / "id").resolve()


def test_resolve_agent_dir_relative_to_cron_md(tmp_path):
    cron_md = tmp_path / "workspace" / "CRON.md"
    cron_md.parent.mkdir(parents=True)
    assert (
        resolve_agent_dir("./reflecta", relative_to=str(cron_md))
        == (cron_md.parent / "reflecta").resolve()
    )


def test_resolve_agent_dir_relative_without_anchor_is_cwd_relative(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_agent_dir("reflecta") == (tmp_path / "reflecta").resolve()


@pytest.mark.asyncio
async def test_run_subagent_prompt_success(agent_ws, monkeypatch):
    monkeypatch.setenv("EVA_BIN", f"{sys.executable} -c \"print('all done')\"")
    result = await run_subagent_prompt(agent_ws, "reflect", log=False)
    assert result.ok
    assert result.stdout_tail == "all done"
    assert not (agent_ws / ".cron.log").exists()


@pytest.mark.asyncio
async def test_run_subagent_prompt_writes_cron_log(agent_ws, monkeypatch):
    monkeypatch.setenv("EVA_BIN", f"{sys.executable} -c \"print('hi')\"")
    result = await run_subagent_prompt(agent_ws, "reflect")
    log = agent_ws / ".cron.log"
    assert log.exists()
    content = log.read_text()
    assert "rc=0" in content
    assert "stdout:" in content
    assert result.log_path == str(log)


@pytest.mark.asyncio
async def test_run_subagent_prompt_busy_is_detected(agent_ws, monkeypatch):
    script = f"import sys; sys.stderr.write('session x {BUSY_MARKER} (pid 1)'); sys.exit(2)"
    monkeypatch.setenv("EVA_BIN", f"{sys.executable} -c {script!r}")
    result = await run_subagent_prompt(agent_ws, "reflect", log=False)
    assert result.returncode == 2
    assert result.busy
    assert not result.ok


@pytest.mark.asyncio
async def test_run_subagent_prompt_other_exit_2_is_not_busy(agent_ws, monkeypatch):
    monkeypatch.setenv("EVA_BIN", f'{sys.executable} -c "import sys; sys.exit(2)"')
    result = await run_subagent_prompt(agent_ws, "reflect", log=False)
    assert result.returncode == 2
    assert not result.busy


@pytest.mark.asyncio
async def test_run_subagent_prompt_missing_workspace(tmp_path):
    result = await run_subagent_prompt(tmp_path / "nope", "reflect", log=False)
    assert result.returncode == 127
    assert "not found" in result.stderr_tail


@pytest.mark.asyncio
async def test_run_subagent_prompt_timeout(agent_ws, monkeypatch):
    monkeypatch.setenv("EVA_BIN", f'{sys.executable} -c "import time; time.sleep(30)"')
    result = await run_subagent_prompt(agent_ws, "reflect", timeout=0.2, log=False)
    assert not result.ok
    assert "timeout" in result.stderr_tail


@pytest.mark.asyncio
async def test_run_subagent_prompt_spawn_failure_never_raises(agent_ws, monkeypatch):
    monkeypatch.setenv("EVA_BIN", "/definitely/not/a/real/binary")
    result = await run_subagent_prompt(agent_ws, "reflect", log=False)
    assert not result.ok
    assert result.returncode != 0


def test_subagent_result_busy_requires_marker():
    ok = SubagentResult(agent_path="/x", returncode=2, stderr_tail="some other startup error")
    assert not ok.busy
    busy = SubagentResult(agent_path="/x", returncode=2, stderr_tail=f"x {BUSY_MARKER} y")
    assert busy.busy
