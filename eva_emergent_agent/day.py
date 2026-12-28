"""The day system — the day-file trio and the rotation (peel layer).

``DAY.md`` / ``YESTERDAY.md`` / ``JOURNAL/`` — today's surface, yesterday's
record, the archive. ``rotate_day_files`` is the smart rotation (checkbox
carry, NOTES/ map, reflection links, the 0.5.4 filled-shape carry); the day
PULSES that fire it ride the cron machinery (see :mod:`eva_emergent_agent.cron`).
Implementation home until the synthesis moves it: ``kon.context.day``.
"""

from kon.config import DayConfig
from kon.context.day import (
    DAY_FILENAME,
    JOURNAL_DIRNAME,
    NOTES_DIRNAME,
    YESTERDAY_FILENAME,
    DayRotation,
    rotate_day_files,
)

__all__ = [
    "DAY_FILENAME",
    "JOURNAL_DIRNAME",
    "NOTES_DIRNAME",
    "YESTERDAY_FILENAME",
    "DayConfig",
    "DayRotation",
    "rotate_day_files",
]
