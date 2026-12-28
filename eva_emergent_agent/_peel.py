"""The peel manifest — what is Eva's, where it grows today, where it lands.

The module peel (the 0.6 synthesis): Eva's emergent layers —
day/sleep systems, personas, SYSTEM.md machinery, heartbeat/cron/IPC
surfaces — peel UP out of the runtime tree into this top-level shell. The
shell consumes ``kon`` like a library; the arrow is one-way (``kon`` never
imports ``eva_emergent_agent``). The implementations still LIVE in the
runtime modules below; the shell's layer modules facade their public
surfaces and later synthesis releases move the code behind these names.
Consumers on the IPC surface (the surrounding service repos ``webui/`` porch, ``messenger/``
evaipc, ``cortex/`` ledger ``kon.go``) keep their wire interface until the
peel says otherwise.

Each layer maps to the ``kon`` modules that constitute it TODAY — including
the ones its surface still delegates to indirectly (the sleep stage machine
rides the TUI cron harness; the LAM rides the compaction engine). The test
suite (``tests/test_emergent_peel.py``) pins this map, the one-way arrow,
and that every shell surface is the live runtime object.
"""

LAYERS = ("day", "sleep", "personas", "system", "heartbeat", "cron", "ipc")

PEEL_MANIFEST: dict[str, tuple[str, ...]] = {
    "day": ("kon.config", "kon.context.day"),
    "sleep": (
        "kon.config",
        "kon.context.cron",
        "kon.context.system",
        "kon.core.compaction",
        "kon.ui.cron",
    ),
    "personas": ("kon.config", "kon.persona", "kon.publish"),
    "system": ("kon.context.system",),
    "heartbeat": ("kon.config", "kon.context.heartbeat"),
    "cron": ("kon.config", "kon.context.cron", "kon.cron_tick"),
    "ipc": ("kon.ipc",),
}

__all__ = ["LAYERS", "PEEL_MANIFEST"]
