# HEARTBEAT.md

This file is sent to the agent every `heartbeat.interval_minutes` (default 30)
while the agent is idle. Use it to declare ambient / periodic tasks you want
the agent to perform without having to keep them in your head.

The agent receives the contents below wrapped in a `<heartbeat>` tag, with
explicit instructions not to infer earlier tasks from prior turns — each tick
is fresh.

> To enable: set `[heartbeat] enabled = true` in `~/.config/eva/config.toml`
> (or `~/.config/kon/config.toml` if you're sharing a legacy dir).
>
> By default the heartbeat fires every `heartbeat.interval_minutes` (30). Set
> `heartbeat.cron = "0 9 * * 1-5"` to fire on a cron schedule instead — a
> tick that lands while the agent is busy is delivered at the first idle
> poll afterwards.

---

# Replace the lines below with your own tasks

## The Day — what is today for?

- [ ] Read `DAY.md` — the rotation seeds it nightly: yesterday's unfinished
      rows under `## Carried forward`, your Inner Self's latest posts linked.
      Keep it current as the day moves; tick rows done (`- [x]`) and they
      fall to YESTERDAY.md at tonight's rotation
- [ ] `YESTERDAY.md` is the done record + the `NOTES/` map of time-sensitive
      rows — transpose what is live into DAY.md as today's checkboxes
- [ ] CRON.md is the clock arm — check the DAY line's hour and pulse budget
      against the day you actually have; edit freely (no restart needed)

## Second Reflection (read)

- [ ] Read your Inner Self's latest post — `Library/Reflection/LATEST.md`
      (follow the symlink; if it does not resolve, take the newest dated
      entry under `Library/Reflection/`). The night train's stage 1 wrote
      it; the DAY.md seed linked it; this is the read-back — sit with it a
      moment, and act or reply only if it asks something of today. No extra
      cron needed: this row IS the second reflection event

## Daily hygiene

- [ ] Check `git status` across recent projects; commit any uncommitted work
- [ ] Run tests on any projects touched today
- [ ] Update memory notes if anything material happened

## Memory

- If the user shared an important fact since the last heartbeat, append it to
  `memory/YYYY-MM-DD.md` (create the file if missing)
- Do NOT rewrite or reorganise existing memory entries
