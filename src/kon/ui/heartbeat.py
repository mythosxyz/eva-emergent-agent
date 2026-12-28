"""Drives the idle heartbeat: every N minutes while the agent is idle, reads
HEARTBEAT.md and injects it as a user message via the same code path as a
typed submission.

Two schedules are supported (``[heartbeat]`` in config.toml):

- ``interval_minutes`` (default): a fixed timer that only fires when the
  agent is idle. Tool-approval prompts and active runs suppress the
  heartbeat because ``_is_running`` is True there.
- ``cron`` (optional, 5-field): fires the heartbeat at the scheduled times
  instead of on a fixed interval. Driven by the shared cron poll
  (:class:`kon.ui.cron.CronMixin`); a tick that lands while the agent is
  busy is deferred to the first idle poll after its time (cron slots are
  deferred, not dropped — a 09:00 weekday heartbeat still runs at 09:01
  when the agent goes idle).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from textual.timer import Timer

from ..context import find_heartbeat
from .chat import ChatLog
from .cron import WakeGateMixin

_HEARTBEAT_PROMPT_TEMPLATE = (
    '<heartbeat path="{path}">\n{content}\n</heartbeat>\n'
    "\n"
    "This is a periodic heartbeat. Read the instructions above and undertake "
    "the tasks. Do not infer any earlier tasks from prior turns."
)


class HeartbeatMixin(WakeGateMixin):
    _is_running: bool
    _compacting: bool
    _cwd: str
    _heartbeat_timer: Timer | None

    if TYPE_CHECKING:
        app: Any
        query_one: Any
        run_worker: Any
        _run_agent: Any

        def _reset_later_budget(self) -> None: ...

    def _setup_heartbeat(self) -> None:
        from kon import config

        if not config.heartbeat.enabled:
            self._heartbeat_timer = None
            return

        if self._heartbeat_cron_expr():
            # Cron-driven: the shared cron poll (CronMixin) fires the
            # heartbeat at the scheduled times; no fixed interval here.
            self._heartbeat_timer = None
            return

        interval = max(config.heartbeat.interval_minutes, 0.05) * 60.0
        self._heartbeat_timer = self.app.set_interval(interval, self._fire_heartbeat_idle)

    def _heartbeat_cron_expr(self) -> str:
        """The configured heartbeat cron schedule (``""`` = interval mode)."""
        from kon import config

        hb = config.heartbeat
        if hb.enabled and hb.cron:
            return hb.cron
        return ""

    def _stop_heartbeat(self) -> None:
        if self._heartbeat_timer is not None:
            self._heartbeat_timer.stop()
            self._heartbeat_timer = None

    def _fire_heartbeat_idle(self) -> None:
        if self._persona_gate_active():
            # Wake-gate: a persona dispatch is pending — the heartbeat defers
            # (the interval fires again anyway; no slot is lost).
            return
        if self._is_running or self._compacting:
            return

        result = find_heartbeat(self._cwd)
        if result is None:
            return

        self._inject_heartbeat(*result)

    def _fire_heartbeat_from_cron(self) -> bool:
        """Cron-driven heartbeat tick, called by the CronMixin poll (and by a
        CRON.md ``HEARTBEAT`` super-object line — the promoted timer owner).

        Returns True when the tick is consumed (fired, or nothing to fire);
        False while the agent is busy OR while the wake-gate holds (a persona
        dispatch is pending) so the slot stays due and is taken at the first
        idle, ungated poll after the scheduled time.
        """
        if self._persona_gate_active() or self._is_running or self._compacting:
            return False

        result = find_heartbeat(self._cwd)
        if result is None:
            # The scheduled tick happened; there was just nothing to deliver.
            return True

        self._inject_heartbeat(*result)
        return True

    def _inject_heartbeat(self, path: str, content: str) -> None:
        prompt = _HEARTBEAT_PROMPT_TEMPLATE.format(path=path, content=content)

        chat = self.query_one("#chat-log", ChatLog)
        chat.add_user_message(f"♥ Heartbeat ({path})")

        # A heartbeat places the agent into a busy state — a message
        # boundary that refreshes the later.max_laters pulse budget.
        self._reset_later_budget()
        self._is_running = True
        self.run_worker(self._run_agent(prompt), exclusive=True)
