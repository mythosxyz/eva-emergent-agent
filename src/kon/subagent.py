"""Headless sub-agent dispatch — "agents need agents too".

A **sub-agent workspace** is a directory with its own ``config.toml``
(workspace config override): its model, system prompt, compaction policy,
delegates and tool set are all defined by that file, and its sessions live
in their own per-directory sessions dir with their own ``current.jsonl``.
The workspace *is* the agent.

This module runs one prompt in such a workspace as a headless eva process:

- ``eva -c -p <prompt>`` with ``cwd = <agent workspace>`` — resume the
  workspace's most recent session (its ``current.jsonl``) and append one
  non-interactive turn, exactly like the interactive ``--main`` resume
  flow, but headless;
- the child is a separate process: the parent TUI's state, provider and
  event loop are untouched, and the workspace's cross-process session lock
  serialises concurrent dispatches into the same sub-agent;
- compaction, Continuation Recovery, vision compaction and tool
  compaction all run automatically inside the child (it is the same agent
  loop), so a sub-agent's context stays bounded without any babysitting;
- sub-agents are not the ``--main`` agent: the headless path never starts
  IPC, CRON.md or HEARTBEAT.md automation, so a sub-agent needs neither
  file.

Output lands in ``<workspace>/.cron.log`` (one appended block per run) so
3am failures leave a trace even when nobody watches the parent TUI.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shlex
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

# Exit code 2 = headless startup error, which includes session-lock
# contention ("already being run by another process") — the sub-agent
# equivalent of "agent busy".
BUSY_EXIT_CODE = 2
BUSY_MARKER = "already being run by another process"

# Exit code used locally for an unresolvable workspace (mirrors the shell
# convention for "not found").
NOT_FOUND_EXIT_CODE = 127

# How much of the child's stdout/stderr to keep/report.
_MAX_CAPTURE_CHARS = 4000

CRON_LOG_FILENAME = ".cron.log"


@dataclass(frozen=True)
class SubagentResult:
    """Outcome of one dispatched sub-agent run."""

    agent_path: str
    returncode: int
    stdout_tail: str = ""
    stderr_tail: str = ""
    log_path: str | None = None

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    @property
    def busy(self) -> bool:
        """True when the run was rejected because the sub-agent was busy."""
        return self.returncode == BUSY_EXIT_CODE and BUSY_MARKER in self.stderr_tail


def resolve_agent_dir(agent: str, *, relative_to: str | None = None) -> Path:
    """Resolve an ``Agent:<path>`` tag value to a directory.

    ``~`` is expanded. Relative paths resolve against ``relative_to`` —
    the CRON.md file's directory — so a workspace ships with its own CRON
    file and agent dirs without absolute-path lock-in.
    """
    path = Path(agent).expanduser()
    if not path.is_absolute() and relative_to:
        base = Path(relative_to).expanduser()
        if base.suffix in (".md", ".MD"):
            base = base.parent
        path = base / path
    return path.resolve()


def _self_command() -> list[str]:
    """Command that runs this eva, for dispatching sub-agents.

    ``EVA_BIN`` (operator override, split with shlex) wins; otherwise the
    running interpreter executes ``-m kon`` (``kon/__main__.py`` invokes the
    CLI), which guarantees the child runs the same eva install as the
    dispatching process.
    """
    explicit = os.environ.get("EVA_BIN", "").strip()
    if explicit:
        return shlex.split(explicit)
    return [sys.executable, "-m", "kon"]


def _tail(text: str) -> str:
    return text[-_MAX_CAPTURE_CHARS:].strip()


async def run_subagent_prompt(
    agent_dir: Path | str, prompt: str, *, timeout: float | None = None, log: bool = True
) -> SubagentResult:
    """Run one headless turn in a sub-agent workspace and return its outcome.

    Never raises: every failure mode (missing workspace, spawn failure,
    timeout, non-zero exit) is reported through the returned result so a
    broken sub-agent can never take the dispatching agent down.
    """
    agent_path = Path(agent_dir).expanduser().resolve()
    if not agent_path.is_dir():
        return SubagentResult(
            agent_path=str(agent_path),
            returncode=NOT_FOUND_EXIT_CODE,
            stderr_tail=f"agent workspace not found: {agent_path}",
        )

    log_path = agent_path / CRON_LOG_FILENAME
    cmd = [*_self_command(), "--continue", "--prompt", prompt]

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(agent_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        result = SubagentResult(
            agent_path=str(agent_path),
            returncode=NOT_FOUND_EXIT_CODE,
            stderr_tail=f"could not start eva ({' '.join(cmd[:3])} ...): {exc}",
        )
        if log:
            _append_cron_log(log_path, prompt, result)
        return result

    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        returncode = proc.returncode if proc.returncode is not None else -1
        timed_out = False
    except TimeoutError:
        proc.kill()
        with contextlib.suppress(Exception):
            await proc.communicate()
        returncode = -9
        timed_out = True
        stdout_b, stderr_b = b"", b""

    stdout = _tail(stdout_b.decode("utf-8", errors="replace")) if stdout_b else ""
    stderr = _tail(stderr_b.decode("utf-8", errors="replace")) if stderr_b else ""
    if timed_out:
        stderr = (stderr + "\n").strip() + f"\ndispatch aborted: timeout after {timeout}s"

    result = SubagentResult(
        agent_path=str(agent_path),
        returncode=returncode,
        stdout_tail=stdout,
        stderr_tail=stderr.strip(),
        log_path=str(log_path) if log else None,
    )
    if log:
        _append_cron_log(log_path, prompt, result)
    return result


def _append_cron_log(log_path: Path, prompt: str, result: SubagentResult) -> None:
    """Append one audit block per dispatched run to the workspace log."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        f"--- {now} rc={result.returncode} agent={result.agent_path}",
        f"prompt: {prompt.splitlines()[0][:200] if prompt else ''}",
    ]
    if result.stdout_tail:
        lines.append("stdout:")
        lines.extend(result.stdout_tail.splitlines())
    if result.stderr_tail:
        lines.append("stderr:")
        lines.extend(result.stderr_tail.splitlines())
    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    except OSError:
        pass  # the log is best-effort; never fail a run over it
