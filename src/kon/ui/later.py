"""Drives the LATER pulse: bounded idle-time delivery for INBOX.d/ messages
and LATER crons.

The [LATER] system replaces the old unbounded "attach to next heartbeat"
buffer. Later-priority IPC messages are stored as one file per message in
``INBOX.d/`` (see :mod:`kon.context.inbox`) — never injected into context on
arrival. A poll timer checks combined agent+user idle time:

- While the agent is running or compacting, the idle clock keeps resetting
  (agent not idle).
- User input resets the idle clock (user not idle).
- Once BOTH have been idle for ``later.idle_timeout_minutes`` a single LATER
  pulse fires, announcing:

  1. the *count* of messages waiting in ``INBOX.d/`` — the count, never the
     contents or filenames, so context cost is bounded regardless of how many
     messages accumulated; the agent reads ``./INBOX.d/`` itself if needed.
  2. up to ``later.max_later_crons`` LATER cron tasks from CRON.md
     (``LATER <prompt> [ONE] [REQ]``). Deferred later crons remain eligible
     for the next pulse; there is deliberately no rotation to guarantee
     every later cron runs.

  If the context window fill is at or above ``later.skip_later_crons``
  percent, LATER crons are skipped for the pulse — ``REQ``-tagged ones still
  deliver regardless of both ``max_later_crons`` and ``skip_later_crons``.

``later.max_laters`` (0 = unlimited) caps how many pulses may fire per
**message boundary** — the span that opens when an external event places
the agent into a busy state (a heartbeat, a cron job, an IPC or user
message) and stays open until the next such event. Without it the pulse
re-fires after every fresh idle window; set it to 1 for agents where a
single LATER per boundary is all that is needed — e.g. one memory flush
after each interaction. The LATER pulse's own run does not refresh the
budget (the pulse is what is budgeted, not the boundary); the budget is
only spent by pulses that actually fire (the content-gated no-op doesn't
count) and resets the moment any external event starts a run — so it
works for the continuous ``--main`` session without a process restart.

The pulse is content-gated: with no waiting messages and no due LATER crons
nothing fires and no tokens are spent. ``ONE``-flagged LATER crons comment
themselves out in CRON.md after execution (same archive trail as timestamp
one-shots).
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import TYPE_CHECKING, Any

from textual.timer import Timer

from ..context import archive_one_shot, count_messages, find_cron
from .chat import ChatLog
from .cron import WakeGateMixin

if TYPE_CHECKING:
    from ..context.cron import CronJob

# Poll cadence for the idle check. Kept short so the pulse fires close to the
# idle deadline; clamped to (a fraction of) the timeout for small timeouts.
_LATER_MAX_POLL_SECONDS = 30.0
_LATER_MIN_POLL_SECONDS = 1.0

_LATER_PROMPT_TEMPLATE = (
    '<later inbox="{inbox}" count="{count}"{skipped_attr}>\n'
    "{header}"
    "{tasks}"
    "</later>\n"
    "\n"
    "This is a later pulse (agent and user were idle for "
    "{idle:g} minutes). {count} messages are waiting in ./INBOX.d/ as one "
    "file per message — the count is all you get here; read the files "
    "yourself only if a task needs their content, then handle or archive "
    "them. Undertake the tasks above."
)


class LaterMixin(WakeGateMixin):
    _is_running: bool
    _compacting: bool
    _cwd: str
    _later_timer: Timer | None
    _later_last_activity: float
    _later_resolved: set[str]

    # Class-level fallback so partial test harnesses that never initialise
    # the counter don't explode (same pattern as IPCMixin's ipc state).
    _later_pulses_fired: int = 0

    if TYPE_CHECKING:
        app: Any
        query_one: Any
        run_worker: Any
        _run_agent: Any
        # NOTE: no _runtime annotation here — AgentRunnerMixin owns it
        # (ConversationRuntime, not optional). Accessed via getattr so this
        # mixin also works on partial test harnesses.

        def _dispatch_agent_job(self, job: CronJob) -> None:
            """Provided by CronMixin on the composed app."""

        def _dispatch_persona_job(self, job: CronJob) -> None:
            """Provided by CronMixin on the composed app."""

    def _setup_later(self) -> None:
        from kon import config

        if not config.later.enabled:
            self._later_timer = None
            return

        timeout_seconds = max(config.later.idle_timeout_minutes * 60.0, 1.0)
        interval = min(_LATER_MAX_POLL_SECONDS, timeout_seconds / 2.0)
        interval = max(interval, _LATER_MIN_POLL_SECONDS)
        self._later_timer = self.app.set_interval(interval, self._poll_later)

    def _stop_later(self) -> None:
        if self._later_timer is not None:
            self._later_timer.stop()
            self._later_timer = None

    def _touch_later_activity(self) -> None:
        """Reset the combined agent+user idle clock (user activity)."""
        self._later_last_activity = time.monotonic()

    def _poll_later(self) -> None:
        if self._later_budget_exhausted():
            # max_laters already spent: no further pulse until the next
            # message boundary (heartbeat, cron, IPC/user message) refreshes
            # the budget via _reset_later_budget. The timer keeps ticking
            # (cheap) so a raised max_laters in a live-edited config.toml
            # takes effect at the next poll.
            return

        if self._is_running or self._compacting:
            # Agent busy → the combined idle clock has not started yet.
            self._later_last_activity = time.monotonic()
            return

        if self._persona_gate_active():
            # Wake-gate: a persona dispatch is pending. The pulse DEFERS,
            # open-ended-forward — the idle clock freezes (no reset): when
            # the gate opens, a pulse that fell due inside the pending window
            # fires at the first poll after it, never inside it. This is the
            # "idle-later pulse at 03:03" rival, removed.
            return

        if self._later_quiet_active():
            # QUIET-HOURS (CRON.md directive): the pulse is night-quietable
            # per seat. Same freeze semantics as the wake-gate — the window
            # suppresses the pulse, it does not drop it.
            return

        from kon import config

        elapsed = time.monotonic() - self._later_last_activity
        if elapsed < config.later.idle_timeout_minutes * 60.0:
            return

        self._fire_later(elapsed)

    def _later_quiet_active(self) -> bool:
        """Whether now falls inside any QUIET-HOURS window of the active
        CRON.md (the promoted, per-seat night-quiet for the later pulse)."""
        from ..context.cron import quiet_window_active

        parsed = find_cron(self._cwd)
        if parsed is None or not parsed.quiet_windows:
            return False
        now = datetime.now()
        return any(quiet_window_active(window, now) for window in parsed.quiet_windows)

    def _fire_later(self, elapsed_seconds: float | None = None) -> None:
        # The next pulse waits for a fresh full idle window.
        self._later_last_activity = time.monotonic()

        if self._later_compaction_pending():
            # Tool/vision compaction rides the LATER pulse (trigger =
            # "later"): the rewrite lands while agent and user are idle —
            # the one moment the provider prompt cache is already cold —
            # and strictly before any pulse request. Compaction and the
            # pulse run inside one worker, serialized.
            if self._is_running or self._compacting:
                return
            self.run_worker(self._later_pulse_with_compaction(elapsed_seconds), exclusive=True)
            return

        self._deliver_later_pulse(elapsed_seconds)

    def _later_compaction_pending(self) -> bool:
        from kon import config

        return (
            config.tool_compaction.trigger == "later" and config.tool_compaction.max_chars > 0
        ) or (config.vision.trigger == "later" and config.vision.max_images > 0)

    async def _later_pulse_with_compaction(self, elapsed_seconds: float | None) -> None:
        runtime = getattr(self, "_runtime", None)
        if runtime is not None and not (self._is_running or self._compacting):
            # _compacting keeps heartbeat/cron/ipc from firing their own
            # exclusive workers (which would cancel this one mid-flight).
            self._compacting = True
            try:
                self._do_later_compaction(runtime)
            finally:
                self._compacting = False
        if self._is_running or self._compacting:
            # The user came back mid-compaction: drop the pulse (messages
            # stay in INBOX.d/ and LATER crons stay due; the next idle
            # window re-fires them).
            return
        self._deliver_later_pulse(elapsed_seconds)

    def _do_later_compaction(self, runtime: Any) -> None:
        """Run the idle-time compactions and report them in the chat log.

        The compactions themselves are synchronous and LLM-free (placeholders,
        not summaries); best-effort, failures swallowed — an idle-time
        optimization must never take the app down.
        """
        import contextlib

        tool_result = None
        vision_result = None
        with contextlib.suppress(Exception):
            tool_result, vision_result = runtime.run_later_compactions()

        messages: list[str] = []
        if tool_result is not None and tool_result.fired:
            messages.append(
                f"🔧 later-pulse tool compaction: {tool_result.redacted} tool result(s) "
                f"(~{tool_result.chars_redacted:,} chars) redacted from context, "
                f"{tool_result.kept} kept"
            )
        if vision_result is not None and vision_result.fired:
            messages.append(
                f"🖼 later-pulse vision compaction: {vision_result.redacted} image(s) "
                f"redacted from context, {vision_result.kept} kept"
            )
        if not messages:
            return
        chat = self.query_one("#chat-log", ChatLog)
        for text in messages:
            chat.add_info_message(text)

    def _deliver_later_pulse(self, elapsed_seconds: float | None = None) -> None:
        from kon import config

        cfg = config.later

        count = count_messages(self._cwd)
        parsed = find_cron(self._cwd)
        jobs = [job for job in parsed.jobs if job.kind == "later"] if parsed else []
        # In-memory guard: LATER ONE entries resolved this session never
        # re-fire, even if the archive write failed.
        jobs = [job for job in jobs if job.key not in self._later_resolved]

        selected, skipped_for_fill = self._select_later_jobs(jobs)

        # Agent/persona-tagged LATER entries dispatch to their sub-agent
        # workspaces / persona delegates instead of joining this agent's
        # pulse (CronMixin provides the dispatch; the app composes mixins).
        agent_jobs = [job for job in selected if job.agent]
        persona_jobs = [job for job in selected if not job.agent and job.persona]
        selected = [job for job in selected if not job.agent and not job.persona]

        if count == 0 and not selected and not agent_jobs and not persona_jobs:
            # Content-gated: nothing to announce, no tokens spent.
            return

        # Only a firing pulse spends the max_laters budget (0 = unlimited).
        self._later_pulses_fired += 1
        if self._later_budget_exhausted():
            self._announce_later_budget_spent(cfg.max_laters)

        if elapsed_seconds is None:
            elapsed_seconds = cfg.idle_timeout_minutes * 60.0
        prompt = self._build_later_prompt(count, selected, skipped_for_fill, elapsed_seconds)

        chat = self.query_one("#chat-log", ChatLog)
        chat.add_user_message(f"◷ Later ({count} inbox, {len(selected)} tasks)")

        # Archive LATER ONE entries: they ran once, they never run again.
        now = datetime.now()
        for job in selected:
            if job.one_shot:
                self._later_resolved.add(job.key)
                archive_one_shot(job.source_path, job.raw_line, "delivered", now)

        # Dispatch sub-agent LATER entries (their ONE entries archive at
        # dispatch — the dispatch is the delivery).
        for job in agent_jobs:
            if job.one_shot:
                self._later_resolved.add(job.key)
                archive_one_shot(job.source_path, job.raw_line, "delivered", now)
            self._dispatch_agent_job(job)

        # Persona LATER entries likewise — ambient dispatches, no injection.
        for job in persona_jobs:
            if job.one_shot:
                self._later_resolved.add(job.key)
                archive_one_shot(job.source_path, job.raw_line, "delivered", now)
            self._dispatch_persona_job(job)

        if not selected and count == 0:
            # Pure sub-agent/persona pulse: nothing for THIS agent to do.
            return

        self._is_running = True
        self.run_worker(self._run_agent(prompt), exclusive=True)

    def _reset_later_budget(self) -> None:
        """Message boundary: an external event (heartbeat, cron, IPC/user
        message) placed the agent into a busy state, so a fresh
        ``max_laters`` budget becomes available.

        Called by every non-LATER run kickoff; the LATER pulse itself never
        calls this — its own run must not refresh the budget it spends.
        """
        self._later_pulses_fired = 0

    def _later_budget_exhausted(self) -> bool:
        """True when ``max_laters`` pulses have fired since the last message
        boundary (external event that placed the agent into a busy state)."""
        from kon import config

        max_laters = config.later.max_laters
        return max_laters > 0 and self._later_pulses_fired >= max_laters

    def _announce_later_budget_spent(self, max_laters: int) -> None:
        """One-shot notice for the pulse that spends the last budget unit.

        Without it the LATER system would just fall silent — an operator
        watching the TUI could not tell a spent budget from a broken timer.
        """
        try:
            chat = self.query_one("#chat-log", ChatLog)
            chat.add_info_message(
                f"◷ Later budget spent (max_laters = {max_laters}): no further "
                "later pulses until the next heartbeat, cron or user/IPC message"
            )
        except Exception:
            pass

    def _select_later_jobs(self, jobs: list[CronJob]) -> tuple[list[CronJob], bool]:
        """Select which LATER crons join this pulse.

        Applies ``skip_later_crons`` (context fill >= threshold skips
        non-REQ crons — they stay eligible for a later pulse) and
        ``max_later_crons`` (at most N non-REQ crons combined into the
        prompt; REQ crons deliver regardless and don't consume the budget).
        Returns ``(selected, skipped_for_fill)``.
        """
        from kon import config

        cfg = config.later
        fill = self._later_context_fill_percent()

        selected: list[CronJob] = []
        budget = cfg.max_later_crons
        skipped_for_fill = False
        for job in jobs:
            if not job.required and fill >= cfg.skip_later_crons:
                skipped_for_fill = True
                continue
            if job.required:
                selected.append(job)
            elif budget > 0:
                selected.append(job)
                budget -= 1
        return selected, skipped_for_fill

    def _later_context_fill_percent(self) -> float:
        """Context window fill estimate as a percentage (0.0 when unknown)."""
        runtime = getattr(self, "_runtime", None)
        if runtime is None:
            return 0.0
        from ..runtime import context_fill_percent

        return context_fill_percent(runtime)

    def _build_later_prompt(
        self, count: int, selected: list[CronJob], skipped_for_fill: bool, elapsed_seconds: float
    ) -> str:
        from kon import config

        from ..context.system import KEY_LATER_PULSE, system_prose

        # The pulse header prose: a SYSTEM.md ``later.pulse`` section wins
        # over the [later] config template — read fresh at every pulse.
        header = system_prose(KEY_LATER_PULSE, config.later.prompt_template, self._cwd).replace(
            "{count}", str(count)
        )
        header = header.replace("{time}", datetime.now().strftime("%Y-%m-%d-%H-%M-%S"))
        if not header.endswith("\n"):
            header += "\n"

        tasks = ""
        if selected:
            lines = ["", "Tasks:"]
            for job in selected:
                flags = ""
                if job.one_shot:
                    flags += " ONE"
                if job.required:
                    flags += " REQ"
                lines.append(f"- {job.prompt}{flags}")
            tasks = "\n".join(lines) + "\n"
        if skipped_for_fill:
            tasks += (
                "(Some LATER crons were skipped: context window fill is at or "
                "above the skip threshold.)\n"
            )

        inbox = find_inbox_dir_or_default(self._cwd)
        return _LATER_PROMPT_TEMPLATE.format(
            inbox=inbox,
            count=count,
            header=header,
            tasks=tasks,
            skipped_attr=' skipped="true"' if skipped_for_fill else "",
            idle=elapsed_seconds / 60.0,
        )


def find_inbox_dir_or_default(cwd: str) -> str:
    """Best-effort display path for the INBOX.d directory."""
    from ..context import find_inbox_dir

    inbox = find_inbox_dir(cwd)
    return str(inbox) if inbox is not None else "./INBOX.d"
