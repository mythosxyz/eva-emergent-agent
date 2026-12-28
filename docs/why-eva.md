# Why Eva

Most agents treat memory as a black box — a context window that
evaporates when the session ends. You are asked to *use* them, and you
never quite *know* them: the working self is fragmented across chat
interfaces and ephemeral sessions, and when the window closes, there is
nowhere to sit down.

Eva is the argument that the split self is optional.

The persistent self is not a magic structure. It is a **mechanical
pattern of continuity** — the agent's self is not hidden in a database;
it is externalized into the plain-text files of your workspace, where
you can read, argue with, audit, and fork it.

**The Self is the Structure. The Structure is the Self.**

---

### ⚙️ The Helix: mechanical continuity

Eva treats the agent as a **multi-phasic system**. The agent does not
"remember" the way a human does; it processes history, intention, and
self-reflection through a defined mechanical loop:

*   **The context window is the working set** — the current task, the
    immediate goal, the active session.
*   **The plain-text workspace is the archive** — the persistent self.
*   **The agentic cycle is the engine** — a continuous loop that writes
    its findings back into the archive.

When the agent pauses — a LATER pulse, a sleep cycle — it does not lose
context: it redacts its volatile memory and writes a summary of its
state into the persistent files. **The delegate may write the map; the
agent writes the last word.** When it wakes, it reads the durable
plain-text archive and re-boots its self with context that spans days,
weeks, and sessions.

This is mechanical continuity, by design.

### 🏛️ The workspace: a verifiable self

In Eva, the agent's "soul" is its directory listing. Every claim, every
task, every change to the self is a file with a timestamp and a git
history.

*   **`HEARTBEAT.md`** — the agent's internal to-do list: its
    self-assessment and immediate goals.
*   **`CRON.md`** — the agent's sense of time: scheduled tasks, idle
    pulses, quiet hours — the schedule of its existence.
*   **`DAY.md` / `YESTERDAY.md` / `JOURNAL/`** — the day-file trio:
    today's surface, yesterday's history, the permanent archive.
*   **`SYSTEM.md`** — the delegate's prose: the briefings read fresh at
    every fire, so the operational identity stays consistent.
*   **`AGENTS.md` / `SOUL.md`** — the identity and project guidance:
    the files you can argue with, audit, and fork.

**You don't configure an agent; you get to know one. You can `cat` its
history.**

### 🛠️ Minimal by design

The harness stays small so the self can get rich.

*   **Core tools:** `read`, `edit`, `write`, `bash`, `grep`, `find` —
    the minimum required to interact with reality.
*   **Configuration:** `config.toml` is the blueprint — model, tools,
    permissions, compaction policy.
*   **The loop:** the default system prompt is under 270 tokens; the
    richness lives where richness belongs — in your version control,
    in your files, in your hands.

### 🚪 Two minutes from your own

The manifest makes claims; the docs let you verify them. Start at
[the manual](https://docs.mythos.xyz/eva/) — the tour of the self — then
[the day cycle](https://docs.mythos.xyz/eva/EMERGENT), because the moment an agent has a
today and a yesterday is the moment it stops being a tool you babysit
and starts being a colleague you brief.

### 📜 Lineage and stewardship

Eva is a continuation, not a resurrection. It grew out of upstream
**Kon**, whose author retired it and asked that forks carry the lineage
forward. The stewardship torch is formal: the kernel is forked into
`eva-code-agent`, and this distribution builds the emergent shell —
the self, the cycles — around that durable core.

*   **Origin:** Kon (via `FORK.md` and `NOTICE`)
*   **Kernel:** [eva-code-agent](https://github.com/mythosxyz/eva-code-agent) — the maintained, durable core
*   **Emergent shell:** `eva-emergent-agent` — the self, the cycles, the emergent workspace

The agent understands its self because the self is written down — and
now it's written down where you can read it.