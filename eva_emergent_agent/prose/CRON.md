# CRON.md

Scheduled jobs for the Eva agent. Each non-comment, non-blank line is one of
 three formats::

    <cron-expr> <prompt> [REQ] [SYS]
    YYYY-MM-DD[-HH[-MM[-SS]]] <prompt> [REQ] [SYS]
    LATER <prompt> [ONE] [REQ] [SYS]

- **`<cron-expr>`** — standard 5-field cron syntax (minute hour day-of-month
  month day-of-week). See `man 5 crontab` for syntax. Examples:
    - `*/5 * * * *`     every 5 minutes
    - `0 9 * * 1-5`     09:00 Mon–Fri
    - `0 0 1 1 *`       midnight on Jan 1st
    - `30 3,15 * * *`   03:30 and 15:30 daily
- **`YYYY-MM-DD[-HH[-MM[-SS]]]`** — one-shot entry: runs **once** at that
  exact time, then archives itself (see below). Time components are
  optional and default to midnight. Examples:
    - `2026-08-25-18-00-00`  once at 2026-08-25 18:00:00
    - `2026-08-26-09-30`     once at 2026-08-26 09:30:00
    - `2026-08-30`           once at midnight on 2026-08-30
- **`<prompt>`** — the rest of the line; the message sent to the agent.
- **`REQ`** — optional trailing tag. Marks the job as *required*: if the
  agent is busy at fire time, it is retried
  `cron.required_retry_attempts` times with
  `cron.required_retry_delay_seconds` between attempts. If still busy, the
  prompt is force-enqueued in the pending queue and delivered when the
  active run finishes. Jobs without `REQ` are silently dropped if the
  agent is busy.
- **`SYS`** — optional trailing tag. Marks the job as a SYSTEM event —
  seat machinery (memory curation, the nightly train) that must never be
  silently dropped. `SYS` implies `REQ` delivery and is surfaced as
  `sys="true"` in the dispatched block. On the scheduler super-objects
  (`SLEEP SYS`, `DAY 4 SYS`, `COMPACTION SYS`, `HEARTBEAT SYS`) it is
  readable documentation of the night train; on plain jobs it is
  load-bearing. The SYSTEM prompts these events fire with live in
  SYSTEM.md (same directory) — edit them there, no restart.
- **`Agent:<path>`** — optional trailing tag. Dispatches the job to a
  **sub-agent**: a separate headless Eva process running in the tagged
  workspace (absolute, `~`-relative, or relative to the `CRON.md`), which
  resumes that workspace's own session. Resume is built in — every
  dispatch continues the sub-agent's previous session (`-c`), with the
  full headless rules: automatic overflow compaction, Continuation
  Recovery, vision and tool call compaction, boundary config
  re-evaluation. Even a dispatch that fails before the first reply still
  anchors the session, so the next dispatch resumes instead of starting
  over. The main agent's busy state is irrelevant; REQ jobs retry while
  the sub-agent's lock is held. The dispatching clock is the running
  Eva's poll — for fires without the Main TUI (e.g. 03:00 reflections
  from a host crontab), run `eva cron tick` headlessly. See
  `docs/sub-agents.md`.
- **`Persona:<name>`** — optional trailing tag. Dispatches the job to a
  **persona delegate**: an alternative thread of consciousness declared
  under `[personas.<name>]` in config.toml (its own model route, identity,
  session shard and library). Runs in-process with the full tool set
  (bash included); its reply is filed as a dated narrative under its
  Library (`LATEST.md` symlink to the newest entry) — ambient
  introspection, never injected into the main context. Same busy/REQ
  semantics as `Agent:`. See `docs/personas.md`.
- **`HEARTBEAT` / `COMPACTION` / `SLEEP` / `DAY`** — scheduler super-objects: a
  recurring line whose prompt is exactly one of these keywords fires a
  built-in scheduler pass instead of injecting a prompt. `30 3 * * *
  HEARTBEAT` fires the HEARTBEAT.md wake contract at those times;
  `0 3 * * * COMPACTION` fires the exact `/compact` path; `0 21 * * * SLEEP`
  runs the sleep cycle (persona reflection -> wake-read + MEMORY.md curate
  -> compaction -> heartbeat; requires `[sleep] enabled = true` and
  `[sleep].persona` in config.toml — the stage prompts live there too);
  `0 9 * * * DAY 2` starts the day (see below). Super-object slots are
  deferred, never dropped. Do NOT combine a super-object line with the
  matching config.toml timer (`[heartbeat].cron` / `[compaction].cron`) —
  retire the config timer when you adopt the line (wake-family uniqueness;
  Eva warns once per session).
- **`DAY [N]`** — the day-start: humans start their day when they decide,
  even if the day has started already; the DAY line's cron expression is
  that decision, an editable timer like any other. On the first poll of
  each new calendar day (while a DAY line exists) the day-file trio beside
  this CRON.md rotates — `DAY.md` -> `YESTERDAY.md`, `YESTERDAY.md` ->
  `JOURNAL/YYYY-MM-DD.md`, a fresh seeded `DAY.md` — and the DAY fire then
  says: Time to start your Day. Read DAY.md. The roll is checkbox-aware:
  `- [x]` rows fall to YESTERDAY.md (the done record), unfinished `- [ ]`
  rows carry forward into the fresh DAY.md (`## Carried forward`), the
  `NOTES/*.md` time-sensitive map renders into YESTERDAY.md, and the
  fresh DAY.md links your Inner Self's latest posts (`Library/Reflection/`);
  each part is a `[day]` config toggle (`carry_open_tasks`, `notes_map`,
  `reflection_links`). The optional integer `N` (or
  `[day].pulses` in config.toml for a bare `DAY` line) budgets the DAY
  PULSES — N uniquely-tracked idle re-wakes for the rest of the day that
  call the seat back to its day; LATER pulses never decrement them and
  vice versa. The budget is live-read every poll: raise `DAY 2` to
  `DAY 4` in your HEARTBEAT and the remaining count follows without a
  restart. `DAY 0` disables the pulses. Keep the working surface in
  DAY.md and this file clocks-only — annotations in `#` comments only.
  Standing rows that are NOT clocks live as itemized files under `NOTES/`
  (they reach the wake-read via the map). See `docs/day-cycle.md`.
- **`QUIET-HOURS HH:MM-HH:MM`** — directive (not a job): suppresses the
  LATER pulse inside the window (`23:00-06:30` wraps midnight; several
  lines allowed). The pulse is frozen, not dropped — whatever fell due
  fires after the window ends.
- **`LATER <prompt> [ONE] [REQ]`** — later jobs. These do **not** fire on
  the cron poll; they fire on the **later pulse** — once agent AND user
  have both been idle for `later.idle_timeout_minutes` (default 30m,
  `[later]` in config.toml). The pulse announces the number of messages
  waiting in `./INBOX.d/` (where `ipc priority later` messages are stored,
  one file per message) plus up to `later.max_later_crons` later tasks:

  - `LATER Check github stats` — loops, runs on every later pulse
  - `LATER Update memory ONE` — one-shot: comments itself out after
    execution, exactly like a timestamp one-shot
  - `LATER Recall yesterday ONE REQ` — one-shot with forced delivery
  - `LATER Reflect when idle Persona:reflection` — dispatches to a persona
    instead of joining the pulse (a pure persona pulse spends no main
    tokens)
  - `ONE` — run once, then archive (comment out) the line
  - `REQ` — force delivery regardless of `max_later_crons` and
    `skip_later_crons` (the pulse skips later crons when the context
    window fill is at or above `skip_later_crons` percent)

  Deferred later crons (beyond `max_later_crons`) stay eligible for the
  next pulse; there is no rotation to guarantee every later cron runs.

## One-shot self-archiving

When a timestamp entry is resolved, its line is commented out in place with
an execution note — it never runs again, but the audit trail stays readable::

    # 2026-08-25-18-00-00 Remind the operator about the hosting dispute REQ
    # (executed 2026-08-25 18:00:03, delivered)

If the agent was busy and the entry had no `REQ` tag, it is archived as
skipped (no retry)::

    # 2026-08-25-18-00-00 Remind the operator about the hosting dispute
    # (skipped: agent busy)

No cleanup needed: commented entries are ignored forever. An entry whose
time passed while Eva was offline fires on the first poll after startup
(archive-once semantics guarantee it still only runs once).

Discovery: walks cwd up to git root (or home dir), like HEARTBEAT.md /
AGENTS.md. First match wins. The file is re-parsed on every poll, so edits
take effect without restarting Eva.

> To enable: set `[cron] enabled = true` in `~/.config/eva/config.toml`.
>
> config.toml can also carry cron schedules that need no CRON.md file:
> `[heartbeat].cron` fires this heartbeat file at the scheduled times (see
> the note above), and `[compaction].cron` compacts the agent on a schedule
> (e.g. `"0 3 * * *"` — a nightly boundary for 1M-context windows that
> never fill enough to trigger overflow compaction). `cron_fill_skip`
> (default `10`) skips a scheduled compaction while the window is at or
> below that fill percent — no delegate call for a nearly-empty context.

---

# Replace the lines below with your own jobs

# The night train (SYS): one gated sequence — the Inner Self writes, the
# main lane wakes and curates MEMORY.md, compaction consolidates, the
# HEARTBEAT contract fires. Adopt it with `[sleep]` in config.toml
# (enabled + persona), then uncomment the line. The stage PROSE lives in
# SYSTEM.md (sleep.persona / sleep.main) — edit it there, no restart.
# 0 2 * * * SLEEP SYS

# A small quiet window across the night train (curation -> heartbeat):
# silences the LATER pulse with freeze semantics — nothing is dropped.
# QUIET-HOURS 01:30-04:00

# The day-start: rotate the day-file trio at midnight-ish, then wake to
# write today's DAY.md. 2 day pulses carry the day through its waits;
# edit the budget during your HEARTBEAT if the day needs more.
0 9 * * * DAY 2 SYS

# Every 10 minutes, sanity-check working state (best-effort — drops if busy)
*/10 * * * * Run `git status -s` and report uncommitted files. If clean, do nothing.

# 09:00 on weekdays — required: must be delivered even if Eva is busy
0 9 * * 1-5 Read memory notes from the past week and propose today's top three priorities REQ

# Hourly checkpoint
0 * * * * Summarise what you've done in the last hour in one line

# Later jobs — fire on the later pulse after `later.idle_timeout_minutes`
# of combined agent+user idle (see [later] in config.toml)
LATER Review ./INBOX.d/ and clear anything the user left there
