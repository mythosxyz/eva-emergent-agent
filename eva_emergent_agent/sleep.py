"""The sleep cycle — the night watch, the curate, the compaction + LAM (peel layer).

The stage machine (stage 1 watch → stage 2 curate → stage 3 compaction,
banking the curate turn's closing prose as the LAM) rides the TUI cron
harness today (``kon.ui.cron`` — ``CronMixin._fire_sleep_cycle`` /
``_advance_sleep_cycle``); the delegates' prose rides SYSTEM.md
(``sleep.persona`` / ``sleep.main`` keys); the LAM lands through the
compaction engine (``kon.core.compaction``, ``compact_now(lam=...)``).
``[SLEEP]`` on a CRON.md line is the ``SLEEP`` super-object. The prose keys
and the stage seams are the peel surface; the harness itself stays in the
runtime until the synthesis gives the shell its own harness.
"""

from kon.config import SleepConfig
from kon.context.cron import SUPER_OBJECT_SLEEP
from kon.context.system import KEY_SLEEP_MAIN, KEY_SLEEP_PERSONA

__all__ = ["KEY_SLEEP_MAIN", "KEY_SLEEP_PERSONA", "SUPER_OBJECT_SLEEP", "SleepConfig"]
