"""eva-emergent-agent — the shell that makes the runtime a self.

Eva is the agentic runtime (``kon``, the hard fork of upstream kon) PLUS
everything that makes it a self: the day/sleep systems, personas, the
SYSTEM.md machinery, the heartbeat/cron/IPC surfaces. This top-level
package is that self's API — the module peel (the 0.6
synthesis) presenting the emergent layers one level above the runtime
they grow in.

Laws of the shell:

- **One-way arrow.** The shell consumes ``kon`` like a library; ``kon``
  never imports ``eva_emergent_agent``. The implementations live in
  ``src/kon`` until the synthesis moves them behind these names — the
  peel manifest (``eva_emergent_agent._peel.PEEL_MANIFEST``) maps every
  layer to today's runtime homes, and the tests pin the law.
- **Live surfaces, no forks.** Every name the shell exports IS the
  runtime object, not a copy — the shell can never drift from the
  runtime it fronts.
- **Frozen IPC.** The IPC wire interface is contract (the surrounding service repos porch,
  evaipc, cortex); the shell's ``ipc`` layer re-exports it unchanged.
- **No TUI dependency.** Importing the shell pulls no ``kon.ui`` module
  and no textual — the emergent harness must run headless (the sleep
  stage machine still rides the TUI cron harness internally; that is a
  peel-away target, not a shell dependency).
- **Version follows the runtime.** The shell ships in the same
  distribution as ``kon`` until the PyPI flip (the operator-gate)
  splits the names; ``__version__`` is the runtime's.

The binary stays ``eva`` throughout.
"""

from kon.version import VERSION

from . import cron, day, heartbeat, ipc, personas, sleep, system
from ._peel import LAYERS, PEEL_MANIFEST

__all__ = [
    "LAYERS",
    "PEEL_MANIFEST",
    "VERSION",
    "cron",
    "day",
    "heartbeat",
    "ipc",
    "personas",
    "sleep",
    "system",
]

__version__ = VERSION
