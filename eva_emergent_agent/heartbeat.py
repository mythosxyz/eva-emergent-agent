"""The heartbeat — HEARTBEAT.md discovery and the idle cadence (peel layer).

``HEARTBEAT.md`` is the agent's to-do list about itself: discovered by the
cwd→ancestor walk (``find_heartbeat``), fired on the idle cadence or a cron
schedule (the ``HEARTBEAT`` super-object — see :mod:`eva_emergent_agent.cron`).
Implementation home until the synthesis moves it: ``kon.context.heartbeat``.
"""

from kon.config import HeartbeatConfig
from kon.context.heartbeat import find_heartbeat

__all__ = ["HeartbeatConfig", "find_heartbeat"]
