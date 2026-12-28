"""Cron — CRON.md parsing, the headless tick, the super-objects (peel layer).

``CRON.md`` is the notification surface: recurring and one-shot jobs,
``LATER`` idle tasks, ``Agent:``/``Persona:`` dispatches, QUIET-HOURS, and
the super-objects (``HEARTBEAT`` / ``COMPACTION`` / ``SLEEP`` / ``DAY``).
``run_cron_tick`` is the headless dispatcher (``eva cron tick``); the live
harness that fires the super-objects inside a session rides the TUI cron
mixin (``kon.ui.cron``) and stays there until the synthesis gives the shell
its own harness. Implementation homes until then: ``kon.context.cron`` and
``kon.cron_tick``.
"""

from kon.config import CronConfig
from kon.context.cron import (
    AGENT_TAG_PREFIX,
    LATER_CRON_EXPR,
    PERSONA_TAG_PREFIX,
    QUIET_HOURS_PREFIX,
    SUPER_OBJECT_COMPACTION,
    SUPER_OBJECT_DAY,
    SUPER_OBJECT_HEARTBEAT,
    SUPER_OBJECT_SLEEP,
    SUPER_OBJECTS,
    CronJob,
    ParsedCronFile,
    QuietWindow,
    archive_one_shot,
    build_cron_prompt,
    find_cron,
    looks_like_later,
    looks_like_one_shot,
    parse_cron_content,
    parse_cron_line,
    parse_day_prompt,
    parse_later_line,
    parse_one_shot_line,
    parse_one_shot_timestamp,
    parse_quiet_hours_line,
    parse_quiet_windows,
    quiet_window_active,
)
from kon.cron_tick import run_cron_tick

__all__ = [
    "AGENT_TAG_PREFIX",
    "LATER_CRON_EXPR",
    "PERSONA_TAG_PREFIX",
    "QUIET_HOURS_PREFIX",
    "SUPER_OBJECTS",
    "SUPER_OBJECT_COMPACTION",
    "SUPER_OBJECT_DAY",
    "SUPER_OBJECT_HEARTBEAT",
    "SUPER_OBJECT_SLEEP",
    "CronConfig",
    "CronJob",
    "ParsedCronFile",
    "QuietWindow",
    "archive_one_shot",
    "build_cron_prompt",
    "find_cron",
    "looks_like_later",
    "looks_like_one_shot",
    "parse_cron_content",
    "parse_cron_line",
    "parse_day_prompt",
    "parse_later_line",
    "parse_one_shot_line",
    "parse_one_shot_timestamp",
    "parse_quiet_hours_line",
    "parse_quiet_windows",
    "quiet_window_active",
    "run_cron_tick",
]
