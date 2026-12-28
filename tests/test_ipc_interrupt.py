"""IPC interrupt end-to-end: abort a running turn from outside the body.

The scenario: an agent mid-turn on a long (stalled) API stream
receives ``{"type": "interrupt"}`` over the IPC socket. The turn must exit
cleanly through the same graceful path ESC uses — partial response finalized
as interrupted, session file persisted with the audit entry, queue drained,
prompt returns — and the abort must not depend on the stream delivering
another chunk (the cancel-flag race is independent of the stream read).

A second scenario interrupts while a tool (a real bash subprocess) is
mid-execution: the tool's subprocess is cancelled, not left behind.
"""

from __future__ import annotations

import asyncio
import json
from collections import deque
from types import SimpleNamespace
from typing import Any

import pytest

from kon.core.types import Message, StopReason, StreamDone, TextPart, ToolCallStart, ToolDefinition
from kon.events import AgentEndEvent, InterruptedEvent
from kon.ipc.client import send_interrupt, send_status
from kon.ipc.protocol import IncomingMessage
from kon.ipc.server import IPCServer, get_socket_path
from kon.llm.base import BaseProvider, LLMStream, ProviderConfig
from kon.llm.providers.mock import MockProvider
from kon.loop import Agent
from kon.session import CustomMessageEntry, Session
from kon.tools import BashTool
from kon.ui.ipc_mixin import IPCMixin
from kon.ui.queue_ui import QueuedPrompt
from kon.ui.widgets import QueueDisplay

pytestmark = pytest.mark.asyncio


class _Chat:
    def __init__(self) -> None:
        self.statuses: list[str] = []
        self.aborted: list[str] = []

    def show_status(self, message: str) -> None:
        self.statuses.append(message)

    def add_info_message(self, message, error=False, warning=False) -> None:
        self.statuses.append(message)


class _Harness(IPCMixin):
    """IPCMixin plus the essential slice of AgentRunnerMixin's run loop."""

    def __init__(self, runtime, cwd: str):
        self._is_running = False
        self._compacting = False
        self._cwd = cwd
        self._pending_queue: deque[QueuedPrompt] = deque(maxlen=QueueDisplay.MAX_QUEUE)
        self._steer_queue: deque[QueuedPrompt] = deque(maxlen=QueueDisplay.MAX_QUEUE)
        self._ipc_server = None
        self._ipc_server_task = None
        self._steer_event: asyncio.Event | None = None
        self._cancel_event: asyncio.Event | None = None
        self._interrupt_requested = False
        self._runtime = runtime
        self.chat = _Chat()

    def query_one(self, selector, widget_type=None):
        return self.chat

    def run_worker(self, coro, exclusive=False):
        raise AssertionError("harness drives run_turn directly")

    def _update_queue_display(self) -> None: ...

    def _reset_later_budget(self) -> None: ...

    async def run_turn(self, prompt: str) -> list[Any]:
        """The slice of _run_agent that matters for interrupts."""
        self._is_running = True
        self._publish_ipc_state_event()
        events: list[Any] = []
        self._cancel_event = asyncio.Event()
        self._steer_event = asyncio.Event()
        if self._interrupt_requested:
            self._cancel_event.set()

        was_interrupted = False
        async for event in self._runtime.agent.run(
            prompt, cancel_event=self._cancel_event, steer_event=self._steer_event
        ):
            events.append(event)
            if isinstance(event, InterruptedEvent):
                was_interrupted = True
            if isinstance(event, AgentEndEvent) and event.stop_reason == StopReason.INTERRUPTED:
                was_interrupted = True

        if was_interrupted:
            # AgentRunnerMixin renders the notice here (add_aborted_message).
            if self._ipc_interrupt_notice:
                self.chat.aborted.append(self._ipc_interrupt_notice)
                self._ipc_interrupt_notice = None
            self._pending_queue.clear()
            self._steer_queue.clear()

        self._interrupt_requested = False
        self._cancel_event = None
        self._ipc_interrupt_notice = None
        self._is_running = False
        self._publish_ipc_state_event()
        return events


class _BashCallProvider(BaseProvider):
    """Emits one bash tool call (a long sleep), then TOOL_USE."""

    name = "bash-call"

    def __init__(self, command: str):
        super().__init__(ProviderConfig(model="bash-call"))
        self._command = command

    async def _stream_impl(
        self,
        messages: list[Message],
        *,
        system_prompt: str | None = None,
        tools: list[ToolDefinition] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMStream:
        command = self._command

        async def iterator():
            yield TextPart(text="Running the long command.")
            yield ToolCallStart(id="call-1", name="bash", index=0, arguments={"command": command})
            yield StreamDone(stop_reason=StopReason.TOOL_USE)

        stream = LLMStream()
        stream.set_iterator(iterator())
        return stream

    def should_retry_for_error(self, error: Exception) -> bool:
        return False


def _file_session(cwd: str) -> Session:
    return Session.create(cwd=cwd, provider="mock", model_id="mock-model")


def _runtime_for(agent: Agent, session: Session) -> SimpleNamespace:
    return SimpleNamespace(
        session=session,
        agent=agent,
        provider=agent.provider,
        model="mock-model",
        current_window_usage_tokens=lambda: 0,
    )


async def _wait_until(predicate, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise TimeoutError("condition not reached")
        await asyncio.sleep(0.01)


def _read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


async def test_interrupt_aborts_stalled_stream_and_persists_session(tmp_path, monkeypatch):
    """Mid-turn on a stalled stream: interrupt → clean exit, resumable session."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "runtime"))

    session = _file_session("/tmp/fake-ws")
    assert session.session_file is not None
    # text_stall: two tokens, then the stream goes silent for an hour — the
    # "long API stream" from the scenario. The interrupt must not wait for it.
    agent = Agent(MockProvider(scenario="text_stall"), [], session)
    harness = _Harness(_runtime_for(agent, session), cwd="/tmp/fake-ws")

    server = IPCServer(harness._handle_ipc_message, get_socket_path())
    await server.start()
    try:
        run_task = asyncio.create_task(harness.run_turn("long work"))
        await _wait_until(lambda: harness._is_running and harness._cancel_event is not None)
        # Let the stream deliver its two tokens and enter the stall.
        await asyncio.sleep(0.1)
        assert not run_task.done()  # genuinely mid-turn, stream stalled

        response = await send_interrupt(
            get_socket_path(), "lounge", "operator needs the agent NOW"
        )
        assert response["ok"] is True
        assert response["interrupted"] is True
        assert response["principal"] == "lounge"

        events = await asyncio.wait_for(run_task, timeout=10.0)

        # The turn exited cleanly as interrupted — without the stream ever
        # yielding another chunk (the stall sleeps for an hour).
        assert any(isinstance(e, InterruptedEvent) for e in events)
        end = next(e for e in events if isinstance(e, AgentEndEvent))
        assert end.stop_reason == StopReason.INTERRUPTED

        # Notice rendered, prompt state restored.
        assert harness.chat.aborted == ["[interrupted by lounge]"]
        assert harness._is_running is False
        assert harness._interrupt_requested is False

        # Audit entry + interrupted turn persisted to the session file.
        lines = _read_jsonl(session.session_file)
        audits = [ln for ln in lines if ln.get("custom_type") == "ipc_interrupt"]
        assert len(audits) == 1
        assert audits[0]["details"]["principal"] == "lounge"
        assert audits[0]["details"]["reason"] == "operator needs the agent NOW"
        assert any(ln.get("type") == "message" and ln["message"]["role"] == "user" for ln in lines)

        # Session resumable: reloads from disk with the turn intact.
        reloaded = Session.load(session.session_file)
        persisted_audits = [
            e
            for e in reloaded.entries
            if isinstance(e, CustomMessageEntry) and e.custom_type == "ipc_interrupt"
        ]
        assert len(persisted_audits) == 1
        assert any(m.role == "user" for m in reloaded.messages)

        # No zombies: the runner task completed and the server still serves.
        assert run_task.done() and not run_task.cancelled()
        status = await send_status(get_socket_path())
        assert status["ok"] is True
        assert status["running"] is False
    finally:
        await server.stop()


async def test_interrupt_mid_tool_cancels_subprocess(tmp_path, monkeypatch):
    """Interrupt while a bash tool runs: subprocess cancelled, turn exits."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "runtime"))

    session = _file_session("/tmp/fake-ws-2")
    agent = Agent(_BashCallProvider("sleep 30 && echo done"), [BashTool()], session)
    harness = _Harness(_runtime_for(agent, session), cwd="/tmp/fake-ws-2")

    server = IPCServer(harness._handle_ipc_message, get_socket_path())
    await server.start()
    try:
        run_task = asyncio.create_task(harness.run_turn("run the long command"))
        await _wait_until(lambda: harness._is_running and harness._cancel_event is not None)
        # Wait until the bash tool is executing (past stream + approval).
        await asyncio.sleep(0.3)
        assert not run_task.done()

        response = await send_interrupt(get_socket_path(), "watchdog")
        assert response["ok"] is True

        # The turn must end well before the 30s sleep would.
        events = await asyncio.wait_for(run_task, timeout=10.0)
        end = next(e for e in events if isinstance(e, AgentEndEvent))
        assert end.stop_reason == StopReason.INTERRUPTED
        assert harness.chat.aborted == ["[interrupted by watchdog]"]

        # No orphaned sleep: the tool layer killed the process group.
        await asyncio.sleep(0.2)
        probe = asyncio.create_task(
            asyncio.create_subprocess_exec(
                "pgrep", "-f", "sleep 30", stdout=asyncio.subprocess.PIPE
            )
        )
        try:
            proc = await asyncio.wait_for(probe, timeout=5.0)
            out, _ = await proc.communicate()
            assert out.strip() == b""
        finally:
            if not probe.done():
                probe.cancel()
    finally:
        await server.stop()


async def test_interrupt_before_run_starts_cancels_next_iteration(tmp_path, monkeypatch):
    """The _interrupt_requested flag covers the between-prompts race."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "runtime"))

    session = _file_session("/tmp/fake-ws-3")
    agent = Agent(MockProvider(scenario="simple_text"), [], session)
    runtime = _runtime_for(agent, session)
    harness = _Harness(runtime, cwd="/tmp/fake-ws-3")

    # Simulate the race: interrupt lands while no cancel_event exists yet
    # (the runner recreates it per prompt iteration).
    harness._is_running = True
    msg = IncomingMessage(
        type="interrupt", raw={"type": "interrupt", "principal": "pulse"}, body=b""
    )
    response = await harness._handle_ipc_message(msg)
    assert isinstance(response, dict)
    assert response["interrupted"] is True
    assert harness._interrupt_requested is True

    harness._is_running = False  # runner never actually started
    events = await harness.run_turn("queued work")
    end = next(e for e in events if isinstance(e, AgentEndEvent))
    assert end.stop_reason == StopReason.INTERRUPTED
    assert harness._interrupt_requested is False
