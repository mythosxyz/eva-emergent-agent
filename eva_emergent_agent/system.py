"""The SYSTEM.md machinery — the system arm, the delegates' standing prose (peel layer).

``SYSTEM.md`` in the workspace holds the prose the delegates read fresh at
every fire — compaction briefings, sleep stages, DAY wakes, the LATER pulse
header, persona standing prompts (``persona.<name>`` keys) — no gateway
restart, ever. ``system_prose`` is the resolver the whole runtime calls.
Implementation home until the synthesis moves it: ``kon.context.system``.
"""

from kon.context.system import (
    KEY_COMPACTION_AUTO,
    KEY_COMPACTION_CONTINUE,
    KEY_COMPACTION_MANUAL,
    KEY_COMPACTION_RECOVERY,
    KEY_COMPACTION_WARNING,
    KEY_DAY_PULSE,
    KEY_DAY_START,
    KEY_LATER_PULSE,
    KEY_SLEEP_MAIN,
    KEY_SLEEP_PERSONA,
    PERSONA_KEY_PREFIX,
    SYSTEM_FILENAME,
    find_system,
    find_system_sections,
    load_system_sections,
    persona_system_prompt,
    system_prose,
)

__all__ = [
    "KEY_COMPACTION_AUTO",
    "KEY_COMPACTION_CONTINUE",
    "KEY_COMPACTION_MANUAL",
    "KEY_COMPACTION_RECOVERY",
    "KEY_COMPACTION_WARNING",
    "KEY_DAY_PULSE",
    "KEY_DAY_START",
    "KEY_LATER_PULSE",
    "KEY_SLEEP_MAIN",
    "KEY_SLEEP_PERSONA",
    "PERSONA_KEY_PREFIX",
    "SYSTEM_FILENAME",
    "find_system",
    "find_system_sections",
    "load_system_sections",
    "persona_system_prompt",
    "system_prose",
]
