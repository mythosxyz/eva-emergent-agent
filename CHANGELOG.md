# Changelog

All notable changes to this project will be documented in this file.

## 0.5.1 - 2026-12-29 — the public launch

The distribution goes public. This is the first release under the
launched identity and the version scheme going forward: the `0.5` line
tracks the kernel's (eva-code-agent) series, and the patch is this
distribution's own release increment.

- **The launch** — github.com/mythosxyz/eva-emergent-agent is the public
  head of record (a hard fork of
  [eva-code-agent](https://github.com/mythosxyz/eva-code-agent) v0.5.7's
  tree with the distribution layers brought on top; the initial commit
  carries no internal history — provenance is established additively in
  [docs/why-eva.md](docs/why-eva.md), [FORK.md](FORK.md) and
  [NOTICE](NOTICE)). PyPI ships `eva-emergent-agent` 0.5.1 (the 0.0.1
  placeholder claim retires); `uv tool install eva-emergent-agent` and
  `curl -fsSL https://mythos.xyz/install.sh | bash` are the doors in.
- **The identity flip** — the dist publishes as `eva-emergent-agent`:
  the shell's own name (born from the module peel, below) is now the
  whole distribution's name, with `src/kon` and `eva_emergent_agent`
  riding one wheel. Version resolution and the update check know the
  pre-launch march names as drop-in heritage. Project URLs point at the
  public homes (mythos.xyz, docs.mythos.xyz/eva, the repo).

### Added

- **IPC provenance — the receipts the TUI enjoyed, the agent now gets
 (path to 0.6.0)** — inbound `message` payloads accept two
 optional provenance strings, `sender` (who is speaking) and `room`
 (where from). The composed agent-visible prompt now carries them as an
 `[IPC from <sender|display> · room <room>]` header (kernel SO_PEERCRED
 `peer` rides only when nothing else identifies the caller; no fields →
 no header, never an empty ritual). The INBOX.d/ store carries the same
 header on `later` — deferred delivery cannot launder its origin — and
 `ipc_message` events carry `sender`/`room` when declared. The TUI-facing
 `display` is unchanged (it already showed the identity); `eva ipc send`
 gains `--sender`/`--room`. Docs: `docs/ipc.md` § Provenance; tests:
 `tests/test_ipc_provenance.py`.
- **The emergent shell — `eva_emergent_agent` born at the top level (the path to 0.6.0)** — the module peel's first motion:
 Eva's layers (day/sleep systems, personas, SYSTEM.md machinery,
 heartbeat/cron/IPC surfaces) present as Eva's own API above the runtime —
 seven facade modules whose every name is the live `kon` object, plus the
 peel manifest (`eva_emergent_agent._peel`) mapping each layer to today's
 runtime homes. Laws pinned by `tests/test_emergent_peel.py`: one-way
 arrow (the runtime never imports the shell), frozen IPC wire interface,
 headless shell (no `kon.ui`/textual import), the shell rides the
 distribution beside `src/kon` with the operational identity untouched.
 Docs: `docs/emergent-shell.md`; the physical code moves ride later
 synthesis releases — `src/kon` is untouched this motion.

### Changed

- **The PyPI identity march, staged** — the
 runtime now carries the dual-name window for the
 `eva-coding-agent` → `eva-code-agent` dist rename so the flip can land in
 one release motion without stranding any seat: version resolution
 (`kon.version.DIST_NAME_CANDIDATES`) knows the new name before the flip,
 deduped with the name the tree or wheel actually carries (`kon-coding-agent`
 stays as drop-in heritage), and the startup PyPI update-check probes the
 names we own on the march, stopping at the first live identity
 (`update_check.get_newer_pypi_version_any`; upstream kon's live dist is
 deliberately excluded) — wheels baked before the flip keep resolving
 versions and noticing releases published under the new name (the
 staleness class an update manager exists to catch).
 The `pyproject.toml` name itself stayed `eva-coding-agent` through the
 staging window (pinned by `tests/test_pypi_identity_march.py`), and the
 flip landed in this release's motion: `eva-emergent-agent` — the shell
 package the peel born — is the launched identity, and the pins moved
 with it. The PyPI name was claimed ahead of the launch (0.0.1
 placeholder); 0.5.1 is the first real release under it.

## 0.5.4 - 2026-12-24

### Added

- **The filled shape carries forward ()** — the DAY rotation
 no longer consumes the seat's own shape words. The Dec-23 repro class
 (three seats, three timing profiles, two symptom shapes): the rotation
 kept writing the fresh DAY.md with the placeholder title + empty
 skeleton while the seat's FILLED shape — the text after the `·` in the
 title and the prose under `## The Day` — survived only in YESTERDAY.md
 (custody-clean, never lost, but the working surface fell back to a
 fill-in prompt and every seat healed it by hand each morning; the deployment's
 acceptance criterion: the fix should make manual safety unnecessary).
 The roll now lifts the filled shape out beside the carried rows and
 the fresh surface re-leads with it: the title reads
 `# DAY.md — <today> · <yesterday's shape text>` and the `## The Day`
 section carries the prose above a re-aim note. The placeholder
 template renders only when yesterday's shape was itself unfilled; the
 carry is part of the seed contract (not a `[day]` toggle), suppresses
 the bare-seed provenance line (the carried words are provenance
 enough), and stops at the first task/bullet row so rows under the
 shape are carried once by the checkbox logic, never duplicated. The
 rotation receipt records `shape_carried`; the DAY rotation
 announcement names it. 10 new tests (`tests/test_day_shape_carry.py`);
 two older tests re-pinned to the carry contract.

### Changed

- The DAY wake default prompt teaches the carry ("yesterday's shape
 carries at the top when you wrote one — re-aim it at today").

## 0.5.3 - 2026-12-22

### Added

- **The LAM — the curate turn's prose banked into the boundary ()** — the sleep cycle now captures the stage-2 curate turn's
 closing prose and appends it, labeled, to the stage-3 compaction
 summary, so the next wake's prior tokens are EOD_SUM + LAM: the
 delegate's distillation plus the seat's own last words, verbatim —
 inheritance, not retrieval. The seats have written this handoff for
 months (the prose of the curate step, hiding in plain sight — a seat's
 Dec-21 02:07 curate is the founding specimen); this makes the pipeline
 carry it on purpose. Three small layers: `Session.last_assistant_prose`
 captures prose only (toolcall and reasoning blocks excluded by
 construction); the cycle state machine holds it stage 2 → stage 3
 (`_sleep_lam`, cleared on cycle start, on skipped/failed boundaries —
 no boundary means nothing to append to, and the next cycle recaptures);
 `ConversationRuntime.compact_now(lam=...)` lands it under a
 `## Last Assistant Message (LAM)` header with a provenance line
 (`append_lam_block`). Emergency (auto-overflow) compaction is
 deliberately untouched — the LAM is a Sleep-Cycle enhancement, not an
 emergency-compaction one. The stage-2 brief (SYSTEM.md `sleep.main`
 template + the config default, drift-pinned by test) now teaches the
 handoff: close the curate in your own voice — your closing prose is
 banked verbatim as your Last Assistant Message. 15 new tests in
 `tests/test_sleep_lam.py`.

- **The rotation's custody receipt ()** — every DAY run that
 does something now leaves a `last_run` receipt in `.day-state.json`
 beside the `last_rotation` clock: what the run did (rolled / seeded /
 journal-failed, the carry, NOTES-map and reflection tallies, the
 journal path) plus the SHA-256 of the DAY.md it left on disk. The
 occasion: a seat's Dec-21 repro #2 read the night as "a second rotation
 pass re-rotated from its own snapshot and ate my 00:16 heal, forging
 the mtime to 00:00" — seat forensics disproved the pass entirely (the
 sleep cycle's dial → wake-read → curate → compaction never touches
 DAY.md; the state file makes the rotation run once per day; the only
 `os.utime` in the module is the designed roll carry onto YESTERDAY.md,
 which is why a stat check after a rotation reads "untouched"; and the
 heal he described never reached the file — no trace in the mtime sweep,
 while the ~02:15 heal survived byte-for-byte into YESTERDAY.md). The
 receipt turns the next such night into one command:
 `sha256sum DAY.md` against `last_run.day_md_sha256` — match means the
 file is still byte-for-byte the rotation's write; a difference means
 the seat's own writes landed after it. An already-current poll rewrites
 nothing (zero churn: the state file's mtime stays part of the custody
 story).

### Fixed

- **The fresh DAY.md seed opens shaped ()** — the Dec-20
 midnight rotation on a seat's seat ran its data half correctly (done
 rows fell to YESTERDAY.md, open rows carried, Inner Self links
 advanced) but seeded the fresh surface starting directly at
 `## Carried forward`: no `# DAY.md — <date>` title, no
 "## The Day — what today is for" shape block. Any heartbeat waking
 between 00:00 and the seat's first edit read a shapeless surface. The
 seed contract is now enforced in `_seed_fresh_day`: every fresh DAY.md
 opens `# DAY.md — <Dow Mon-DD> · (the day's shape — fill in)` above the
 `## The Day` skeleton, then carried rows and reflection links. The
 title is dated to the rotation day (locale-independent — no strftime
 `%a/%b`), the placeholder after the `·` matches the seats' own
 `· <shape>` convention, and the fill-in prompt is italic prose,
 deliberately not a task row, so an unfilled shape falls to the roll
 instead of carrying forward forever. Applies to every seed path
 (rolled, nothing-to-roll adoption, toggles-off) — the skeleton has no
 config toggle; the smart parts below it keep theirs
 (`tests/test_day_system.py`: the repro pinned with the actual
 Dec-19 → Dec-20 dates, plus a two-generation test — a seeded surface
 rotates cleanly the next day, the stale title falling to the roll while
 the carried row carries again).
- **Release dev-tooling un-staled ()** — `twine check
 dist/*` (the kon-release-publish skill's step 8) hard-failed on a fresh
 `uv build` with `InvalidDistribution: '2.5' is not a valid metadata
 version`: hatchling now emits Metadata-Version 2.5, and the pinned
 twine 6.2.0 (Sept 2025) cannot parse it — the release gate was
 rejecting valid metadata. The dev-group floor moves `twine>=5.1.1` →
 `twine>=7.0.0` (July 2026, own metadata parser — the pkginfo dep is
 gone), the lock follows (twine 6.2.0 → 7.0.0, rich/packaging touched
 along), and both artifacts now PASS. `tests/test_release_devtooling.py`
 pins the floor in pyproject and the lock so the gate can't silently go
 stale again; the release skill documents the false-failure signature.

## 0.5.2 - 2026-12-17

### Fixed

- **The length-truncation guard ()** — a response cut off by the
 model's max output-token cap mid-tool-call no longer dies silently. The
 failure: a seat's night-72 sleep-cycle curate streamed a whole-file
 MEMORY.md write ("Now the curate:"), the response hit exactly 16,384
 output tokens (`stop_reason=length`) mid-arguments, the truncated JSON
 could not parse, the write was skipped with the generic invalid-JSON
 message — and because the stop reason read LENGTH (not TOOL_USE), the
 turn ended and the scheduled compaction 20 minutes later buried the
 evidence. The curation was lost without a trace. Now: a response that
 ends on LENGTH with pending tool calls marks them length-truncated,
 skips execution with an instructive result (naming the cap and the
 recovery — re-issue SMALLER, chunked calls), promotes the stop reason to
 TOOL_USE so the tool results reach the model, and warns up front. A
 complete tool call that merely ended on LENGTH during trailing text
 still executes. Three new tests pin the guard
 (`tests/test_turn_length_truncation.py`).
- **The alias-tolerant output-cap resolution** — `get_max_tokens` did a
 bare exact-match catalog lookup; the seats configure ROUTER ALIASES as
 their model id (`my-relay-glm-5.3-flash` via the local router), the lookup
 missed, and every request shipped the conservative 16,384 default as the
 output cap while the wrapped catalog model advertises 131,072. The new
 `resolve_catalog_entry` mirrors the compaction manifest's resolution
 (exact id, id under a `host/` prefix, longest catalog-id substring), so
 alias-configured seats get the real cap
 (`tests/test_model_output_cap_resolution.py`). The 16,384 cap that
 truncated a seat's curate is exactly this bug.

### Changed

- **The sleep stage-2 curate-shape guard** — the wake-read brief (default
 and shipped SYSTEM.md template) now teaches the curation shape that
 cannot die at a cap: curate in place where you can (targeted edits over
 whole-file rewrites), split big rewrites into several smaller writes so
 no single tool call carries the whole file, and verify the file landed
 (stamp/wc) before ending
 (`tests/test_sleep_curate_guard.py`).

## 0.5.1 - 2026-12-02

### Fixed

- **The twin guard ()** — a persona that files its own canonical
 reflection into its library during the run (full tool parity) no longer
 gets the engine's condensed copy of the final message written over it.
 The self-filed entry is canonical, `LATEST.md` flips to it, the
 auto-filed twin is skipped and the skip lands in `.runs.log`. This was
 a seat's night-56/58/59 anomaly: canonical at 02:01, a condensed twin
 minutes later, and the LATEST.md flip stolen by the twin — which also
 meant the sleep cycle's stage-2 wake-read ("read LATEST.md") curated
 MEMORY.md from the summary, not the reflection. Personas that never
 self-file see no change.
- **The DAY carry region does the bullets too** — the `## Carried
 forward` header is now matched by prefix (seats annotate it: `##
 Carried forward (open rows, oldest first)`), and plain bullet rows
 under it carry forward into the fresh DAY.md like open checkboxes: a
 bullet in the carry region is an open row by definition. a seat's
 00:13 wake into a 1,222B shell (the fresh seed after a roll of a
 bullet-carried surface) read as data loss and produced a mangle report
 plus a manual salvage; the rotation announcement names carried bullets
 alongside carried rows.
- **The bare seed says where yesterday went** — a roll that moves a full
 surface but carries nothing seeds one italic provenance line into the
 fresh DAY.md ("Rotated: yesterday's full surface fell to YESTERDAY.md
 … Nothing here is lost.") instead of a bare reflection-links shell.

### Changed

- **The sleep stage-1 default brief lands artifacts first** — mkdir -p,
 write, verify (ls/wc), then mirror legs, then the final message. A leg
 skipped under context pressure is a hole in the record (a seat's 12-01
 TIMELINE leg: the Library entry landed, the TIMELINE.d mirror never
 did; the content survived in the Library leg). SYSTEM.md's
 `sleep.persona` and `persona.example` sections teach the same ordering
 and document the engine's filing contract (self-filed entries win).
- Docs updated: `docs/personas.md` (the filing contract),
 `docs/day-cycle.md` (bullet carry + provenance line),
 `docs/sleep-cycle.md` (stage-1 ordering).

## 0.5.0 - 2026-11-28

### Added

- **The smart DAY roll ()** — the day-file rotation is now
 checkbox-aware, in three `[day]`-toggleable parts (all default on):
 `carry_open_tasks` lifts unfinished `- [ ]` rows out of the roll into the
 fresh DAY.md under `## Carried forward` (done `- [x]` rows stay in the
 roll, so YESTERDAY.md reads as what yesterday got DONE; prose without
 checkboxes is untouched); `notes_map` renders the `NOTES/*.md`
 time-sensitive index into YESTERDAY.md each rotation, newest-touched
 first (one itemized file per standing row that is not a clock — the
 wake-read shows every live row as a link, the previous day's render is
 replaced, never accumulated); `reflection_links` seed the fresh DAY.md
 with links to the newest `Library/Reflection/` entries (the Persona
 Engine Library the night train's stage 1 writes) plus `LATEST.md`.
 A rotation that fails to land its roll never clobbers DAY.md — the next
 poll re-runs it. The rotation announcement names the smart parts (rows
 carried, NOTES/ mapped, reflection links seeded).
- **The Second Reflection (read)** — the HEARTBEAT.md template gains the
 read-back row: read your Inner Self's latest post
 (`Library/Reflection/LATEST.md`). With the DAY fire reading the seeded
 links at wake, a seat gets two Inner-Self touchpoints a day with no
 extra cron line — the 21:00 innerself sessions can retire.
- `[day]` config: `carry_open_tasks` / `notes_map` / `reflection_links`
 booleans; disabling all three restores the plain blank-surface rotation.

### Changed

- The DAY-start prose (config default + SYSTEM.md `day.start` + the
 CRON.md/HEARTBEAT.md templates) teaches the seeded surface: DAY.md
 arrives with carried rows and Inner Self links; YESTERDAY.md is the
 done record plus the NOTES/ map; transpose live NOTES/ rows into
 DAY.md checkboxes. `docs/day-cycle.md` gains "The smart roll".

## 0.4.9 - 2026-11-28

### Added

- **SYSTEM.md — the system arm (the delegates' prose)** (). The
 workspace gains a third arm beside the clocks (CRON.md) and the day
 surface (DAY.md): a file holding the STANDING PROSE the scheduler and
 its delegates fire with. New module `kon.context.system`:
 `find_system` / `load_system_sections` / `system_prose` — discovery walks
 cwd up to git root/home like CRON.md (closest wins); the format is
 `## <dotted-key>` sections (only a DOTTED key — `day.start`,
 `persona.reflection` — opens a section; any other `## Something` heading
 (`## Goal`) is prose inside the section it sits in, because the prompts
 this file carries routinely embed their own summary-structure headings).
 Resolution is LIVE: the file is re-read at every fire, so an edit lands
 on the next fire WITHOUT a gateway restart — the same re-parse semantics
 CRON.md already has, extended to the prose. An empty/missing section
 falls back to the config.toml value (and its built-in default): SYSTEM.md
 only owns what it declares. The fire-time hooks: compaction briefing
 prose (`compaction.warning` / `.manual` / `.auto` / `.continue` /
 `.recovery`) on all four consumption paths (loop warning, loop auto
 summary + continue, runtime manual `/compact`, Continuation Recovery
 messages); the SLEEP stage prompts (`sleep.persona`, `sleep.main`) —
 adopting the sleep cycle no longer means editing config.toml; the DAY
 wake prose (`day.start`, `day.pulse`); the LATER pulse header
 (`later.pulse`); and each persona's standing prompt (`persona.<name>`,
 resolved fresh per dispatch in `compose_system_prompt` — config
 `[personas.*].prompt` stays the fallback, published personas honor the
 section too). Ships the repo-root `SYSTEM.md` template (like CRON.md /
 HEARTBEAT.md — parsed by tests), docs (`docs/workspace.md` system-arm
 section, day-cycle/sleep-cycle notes), and `tests/test_system_md.py`.
 Why: the seats' prompt prose lived in config.toml, which needs a gateway
 restart to edit — so the agents never bothered editing it. Prose moves
 into the workspace; config.toml slims back to machinery (routes,
 thresholds, retries).
- **The `SYS` tag — system events in CRON.md** (the same release). A trailing
 `SYS` token designates a job as a SYSTEM event: seat machinery (memory
 curation, the nightly train) that must never be silently dropped — `SYS`
 implies `REQ` delivery (defer, retry, force-enqueue) and is surfaced as
 `sys="true"` in the dispatched `<cron>` block. On the scheduler
 super-objects (`SLEEP SYS`, `DAY 4 SYS`) it is readable documentation of
 the night train; on plain jobs it is load-bearing. `SYS` is not part of
 a job's identity key — adding it to an existing line never resets that
 line's last-fired clock. Accepted on recurring, one-shot and LATER lines
 (any tag order).

### Changed

- CRON.md / HEARTBEAT.md / SYSTEM.md templates and `docs/workspace.md`
 teach the SYS designation and the night-train shape (`SLEEP SYS` + a
 small QUIET-HOURS window around curation → heartbeat, not a
 whole-night freeze).

## 0.4.8 - 2026-11-26

### Added

- **The LLM parameter manifest — the durable context engine sizes by the summariser, not the main model** (the smoking gun armed). 0.4.7 fixed WHAT gets summarised (one bounded segment, calibrated estimates) but sized the request against the MAIN model's window while sending it to the DELEGATE — and a delegate's host has its own arithmetic: DeepSeek-V4-Flash-0731 on DeepInfra counts input+output against ONE combined cap of 1,048,576 (the deployment's exact 400: "at most 1048576 combined input and output tokens"), regardless of the main model's window. New module `kon.llm.manifest`: `resolve_model_params(ref)` resolves a configured model REFERENCE — catalog id (`glm-5.3-flash`), router alias (`deepinfra-deepseek-ai-deepseek-v4-flash-0731`), or host-prefixed form (`my-proxy/...`) — through, in order: the built-in catalog (exact, also under a `host/` prefix), the dialect table (host patterns carrying only MEASURED facts — DeepInfra's DeepSeek-V4-Flash combined 1,048,576 / output 384,000 / silent-empty past real window), and the catalog by id-as-substring (router aliases wrap catalog ids). `ModelParams.effective_window` prefers the combined budget (the `summary_max_tokens` clamp IS the combined formula, so the right window alone fixes the arithmetic); unknown references return `None` and behavior is exactly the historic fallback — an unknown model never changes sizing. Operators can always pin the numbers: new `[compaction].context_window` / `[compaction].max_output_tokens` (0 = auto) beat the manifest. The loop resolves via `Agent.summariser_limits()` against the provider that will actually serve the request (delegate when built, else main), on BOTH compaction paths (auto overflow + manual `/compact` + IPC). Tests: `tests/test_model_manifest.py` (18) + delegate-sizing/provenance tests in `tests/test_compaction_durable.py`.
- **Compaction provenance — every boundary records WHICH model served the summary** (closes a long-standing issue "compaction boundaries don't record the summariser", the gap that made "did DeepSeek do it?" cost a full audit). `SummaryOutcome.model` / `.base_url` (stamped via `build_summary`'s `summariser_model`/`summariser_base_url`) land in every boundary's `details.summary` — real or stub. `details.settings` remains the main-model session self-description (Layer A); `details.summary.model` is the summariser provenance. One grep now answers "did DeepSeek do it?".
- **The compaction-safety program docs merged home** (`docs/compaction/`): the engine design (`durable-compaction.md`, including the manifest) — previously stranded in a stub repo.

### Fixed

- Lint debt the 0.4.7 push carried: `scripts/smoke_durable_compaction.py` import order / long lines / formatting, `version.py` formatting, and 34 pre-existing pyright errors in `tests/test_compaction_durable.py` (typed boundary helper, annotated stream iterators). Full gates green: ruff format/check clean, pyright 0 errors, pytest 1803 passed (the 3 day-pulse failures are the documented clock-sensitive ).

## 0.4.7 - 2026-11-26

### Added

- **The durable compaction ladder — compaction rejects failure as a mutation**  (the compaction wedge). The nightly compaction summarised the whole stitched shard history (`all_messages`, crossing compaction boundaries and in-window redactions), sized it with an uncalibrated chars/4 estimate, clamped its output budget against the live window instead of the request itself, and — on the guaranteed eventual 400 ("1043871 input tokens + 16384 output > 1048576") — aborted with no retry, wedging the agent above its window permanently (restarts re-loaded the same state). Rebuilt as a durable engine: **(1) retry ladder** — single → chunked (~30K) → fine chunked (~8K) → deterministic stub boundary (bounded extraction + previous briefing verbatim, marked `degraded` in `details.summary`); only user cancellation interrupts; stream-open failures (router 403/502) are failed attempts, not escapes; identical retries are skipped. **(2) Segment-bounded source** — `session.segment_messages` (post-boundary) with the previous briefing threaded as text (pi's iterative-summary shape); request size bounded by one segment's growth. **(3) Calibrated sizing** — `calibration_ratio` scales estimates by the provider's own usage report (clamped 1.0–4.0). **(4) Request-keyed output clamp** — `summary_max_tokens` keys off the estimated request (the measured arithmetic: 4,449, not 16,384). **(5) Emergency over-length recovery** — a main-request over-length 400 compacts via the ladder and retries the turn once (`[compaction].emergency_overflow_retry`). **(6) Audit trail** — every boundary records approach/attempts/degraded/estimate/calibration. New config: `[compaction].summary_tool_result_chars` (4000), `.stub_fallback` (true), `.emergency_overflow_retry` (true), `[vision].images` (the fleet vision ban). Tests: `tests/test_compaction_durable.py` (28) + `scripts/smoke_durable_compaction.py` live smoke. Design notes in `docs/compaction/durable-compaction.md`.
- **Version resolution by candidate dist names** — installed wheels may carry either name (kon → eva rename) and a miss fell through to a hardcoded string that went stale every release: seats reported "0.4.6" while running 0.4.7.

## 0.4.6 - 2026-11-25

### Release hygiene

- **The retroactive v0.4.4 tag** — 0.4.4 shipped to the fleet (the Oct 14-15 rollout) but no tag was ever cut, so stale seat installs were undetectable by `eva --version` (the exact mechanism this tag closes). `v0.4.4` now exists: an annotated tag pointing at `0a1a70d`, the 0.4.4-era tip (pyproject `0.4.4`, 2026-10-14) — the sleep-cycle tree the four seats actually installed; 0.4.5-era work begins at `d8bdd8f` (2026-11-02). Reading the map: the 0.4.5 section below folds in the 0.4.4-era work (sleep cycle, `eva cron tick`, Persona Delegates, MCP/CodeMode/publishing) because 0.4.4 never got a CHANGELOG section of its own — `git log v0.4.4..v0.4.5` is just the image-base64 compaction fix (`d8bdd8f`) and its release commit (`c0f00b4`). Cut 2026-11-25, after the fact, by design.

### Added

- **The DAY system** (): the day-file trio (DAY.md / YESTERDAY.md / JOURNAL/), the DAY super-object, and the day pulses — a seat's daily working surface, its start-of-day wake, and its carry-through budget. **(1) `DAY [N]` super-object** — a CRON.md line like `0 9 * * * DAY 2` starts the day: humans start their day when they decide, even if the day has started already, and the line's cron expression is that decision (a seat-editable timer, re-read every poll, no restart). The fire injects the `<day kind="start">` wake — "Time to start your Day. Read DAY.md" (config mechanics: `[day].start_prompt` / `[day].pulse_prompt`, `{pulses}`/`{remaining}` placeholders; `[day].pulses` defaults the bare-`DAY` budget to 2). **(2) The midnight rotation** (`kon.context.day`) — on the first poll of each new calendar day while a DAY line exists, `DAY.md` rolls into `YESTERDAY.md`, yesterday's `YESTERDAY.md` archives to `JOURNAL/<date>.md` (dated by the file's own carried last-write day; collisions suffix `-2`, never overwrite), and a fresh empty `DAY.md` is left for the fire to write into. The first-poll-of-the-day trigger means a gateway offline across midnight still rotates on its first poll (late rotation beats silent loss); `.day-state.json` beside DAY.md makes the rotation idempotent per day, and a first-run DAY.md written today seeds the clock without rotating. Adoption and retirement are CRON.md edits: no DAY line, no rotation, no pulses. **(3) DAY pulses — uniquely tracked** — the trailing integer budgets N idle re-wakes for the rest of the day: after the fire, each full idle window (`[later].idle_timeout_minutes`, shared clock and freeze semantics — busy/wake-gate/QUIET-HOURS defer, never drop) injects `<day kind="pulse">` calling the seat back to its day. Day pulses spend the DAY budget and never `[later].max_laters`; LATER pulses never touch the DAY budget. The budget is live-read every poll, so a seat reading a lazy YESTERDAY.md raises `DAY 2` to `DAY 4` in its HEARTBEAT and the remaining count follows without a restart; a spent budget announces once. Tests in `tests/test_day_system.py` (parser/rotation/scheduler); guide in `docs/day-cycle.md`; CRON.md/HEARTBEAT.md/README templates teach the trio and the clock-arm split (CRON.md = clocks, DAY.md = the day, MEMORY.md = the lifetime).

## 0.4.5 - 2026-11-24

### Fixed

- **Compaction sent image base64 to the summarisation delegate** — the deployment failure (`/compact` on a second machine, 400 "Input too long 1072467 input tokens, limit is 1048576" against the DeepSeek-V4-Flash delegate while the status line showed a comfortable 289K/1M). The session carried two sidecar screenshots (934KB + 1.4MB base64, re-inlined in memory on load); the compaction path summarises `all_messages` (unredacted by design), the OpenAI-compatible provider serialised both images as `data:` payloads, and DeepInfra's endpoint tokenised the base64 as text at ~2.2 chars/token — the two pictures alone were the million-token request. Nothing could see them coming: `estimate_tokens` counted only `.text`, so the `summary_input_token_cap` gate (the deployment: 900K) measured ~183K tokens and took the single-call path, and the operator's `/compacttools 0` + `/compactvision 0` rescue couldn't help because redaction markers only rewrite the LLM window (`session.messages`), never `all_messages` — every retry re-sent the same bytes and failed the same way. Three changes: **(1)** `_strip_tool_machinery` now swaps image payloads for `[image omitted: <name>]` text placeholders (a summary can't describe pixels; delegates on text endpoints just burn tokens on base64) — the summarisation request is text-only by construction, for both the auto-overflow and `/compact` paths; **(2)** `estimate_tokens` counts image base64 at the tokenizer's real rate (~2 chars/token, deliberately over-counted) and tool-call arguments, so any future sizing decision sees megabytes that used to be invisible; **(3)** `build_summary` sizes the cap gate on the sanitised messages — the exact text that reaches the delegate — so stripped images neither push a small request onto the chunked path nor hide behind it. Verified against the deployment's actual session: the compaction request drops from ~1.07M tokens to ~781K chars of text (~200-310K real tokens), single call, zero base64. Regression tests in `tests/test_compaction_image_payloads.py`.

### Fixed

- **The per-seat corrupt `.runs.log` writer** — `kon.persona._log_run` used `lines.extend(<plain string>)`, and `extend()` over a string iterates it CHARACTER BY CHARACTER: every persona dispatch appended a `narrative: <path>` line shredded into one character per row (the fleet floor audits showed `.runs.log` files reading like `n-a-r-r-a-t-i-v-e-:`). Now `append()`, whole lines. Existing corrupt logs are preserved as-is (audit trail; repair is an operator decision, preserve-first).


- `eva cron tick` — headless CRON.md dispatch, the fix for the dispatch SPOF that survived its own resolution. The `Agent:` CRON tag made sub-agent dispatch real, but the *poll that selects due jobs* lives in the TUI's CronMixin — a timer in the interactive process. When the Main TUI is down (reboot, crash, migration, 03:00), due `Agent:` jobs silently never fire: no child process, no `.cron.log` block, no TIMELINE entry — the 10-02 double no-start (both reflection lanes, same night, zero traces, symlinks unmoved) was exactly this, one night after the diagnosis was archived RESOLVED. The body was the single point of failure for dispatch; dispatch liveness is load-bearing and undocumented — now documented by a working alternative. `eva cron tick` is the same dispatch without the body: a one-shot, process-shaped poll for host crontabs (`30 3 * * * cd /path/to/workspace && eva cron tick`), or every 5 minutes to catch up promptly after downtime. Per invocation it discovers CRON.md from the working directory (the usual walk to git root / home), re-parses it (edits take effect immediately — no daemon to restart), and dispatches due **`Agent:` jobs** (recurring and one-shot) exactly as the TUI would: same shared `<cron>` prompt block (`build_cron_prompt` moved to `kon.context.cron`, so TUI and tick produce byte-identical dispatches), same `eva -c -p` child with `cwd` = the tagged workspace, same REQ busy-retries (`cron.required_retry_attempts` / `required_retry_delay_seconds`), same `rc=` audit blocks in each sub-agent's `.cron.log` — the provenance convention carries over untouched. **Persistent last-fired state** in `<cron-dir>/.cron.state.json` (the TUI keeps its baselines in memory; a tick is a fresh process every time): first sighting seeds the baseline so installing the tick never back-fires the whole file, and a due slot that passed while nothing ran fires at the first tick that sees it — once — because late delivery beats silent loss, recurring jobs included (precisely what the TUI could never do across a restart). One-shots archive themselves in CRON.md (`# (executed …, delivered)`) with a fired-guard in the state file so an archive write failure can never cause a re-fire. Nothing is silently ignored: plain jobs (no `Agent:` tag — they inject into a running body), `Persona:` jobs (in-process against the main workspace config/library) and LATER jobs (later pulse) are skipped with a printed reason; the tick is an explicit operator invocation and does not gate on `[cron] enabled` (`cron.filename` and the REQ knobs apply as usual). Overlapping ticks serialise on a pid-stamped `.cron-tick.lock` next to CRON.md (second tick reports and exits 0 — the host cron will be back); if the Main TUI's poll is also live, both clocks may select the same job around a due boundary and the sub-agent's session lock makes the loser a clean busy-drop. Fail-closed state handling: if the state file cannot be persisted the tick refuses to dispatch and exits 1 (without last-fired, a recurring job would re-fire on every tick — double dispatching is worse than a warned no-op). Exit codes: `0` = tick completed (skips and non-REQ busy-drops are normal cron traffic), `1` = no CRON.md found, a failed child, a REQ job that exhausted its busy retries, or an unwritable state file. Every dispatch prints one `rc=<n> agent=<path> cron="<expr>" <prompt>` line — host-cron mail and the `.cron.log` blocks corroborate each other at 3am. `EVA_BIN` honoured; marks are committed at selection (commit-before-dispatch): the child is a separate process, so a tick that dies after spawning leaves the work running — the committed mark correctly says "fired", whereas the inverse ordering would turn a tick death into a double dispatch on the next tick. The tick is not a daemon and chains of agents still need an interactive Eva per level — a sub-agent run never reads CRON.md, by design. See the **Headless dispatch — the tick** README/docs section (`docs/sub-agents.md`) for the crontab recipe.

- MCP support, CodeMode pools, and Persona publishing — Simple Solutions to Industry Bloat. Eva recants the "no MCP" stance the way Pi did, without repealing the lesson of the 203K days (every tool schema in the system prompt replays in every request until compaction), and opens the serving side of the wire for the Agent-as-Model era. Four pieces: **(1) MCP servers as elective config.toml entries.** `[mcp.<name>]` declares a server — stdio (`command`/`args`/`env`, newline-delimited JSON-RPC over a spawned subprocess with a dedicated reader task) or streamable HTTP (`url`/`headers`, JSON or SSE responses, `Mcp-Session-Id` carried; connections cached per process via `kon.mcp.MCPManager`). Declaring exposes NOTHING: tools enter the context only when elected — `"mcp.<server>"` (everything the server lists) or `"mcp.<server>.<tool>"` (exactly one) in `[tools].extra` — with each tool wrapped one-for-one (`kon.tools.mcp.MCPTool`, params model generated from the server's inputSchema, provider-safe `mcp_<server>_<tool>` naming, approval-gated). Unreachable servers and unknown tool names are launch warnings, never session failures. **(2) CodeMode — pools of MCPs behind one tool.** `[mcp_pools.<pool>]` groups servers (whole, or `"server:tool_a,tool_b"` elections) and `"codemode"` in `[tools].extra` exposes ONE tool that runs a Python snippet with an injected `mcp` bridge (`await mcp.call("<server>.<tool>", args)` — tool errors return as text, not exceptions; `await mcp.describe(...)` for schema discovery from inside a snippet; `await mcp.targets()`), top-level `await` works, captured stdout is the result (truncated to `[codemode].max_output_chars`, per-call `max_tool_output_chars`, `timeout_seconds` guard, ESC-cancellable). The description lists names and one-liners only — schemas never enter the window. **(3) OpenAI-compatible publishing.** `[publish]` + `publish_openai = true` on a persona: the main Eva mounts an aiohttp server (`eva serve` = standalone), `POST /v1/chat/completions` routes `model` → persona (streaming SSE `chat.completion.chunk`s and non-streaming, bearer auth via `[publish].api_key`, `GET /v1/models`, `GET /healthz` unauthenticated, request-scoped `system` messages appended to the persona's standing prompt, `timeout_seconds` whole-run guard). **(4) ACP publishing.** `publish_acp = true`: `eva acp --persona <name>` runs the Agent Client Protocol over stdio (newline-delimited JSON-RPC: `initialize`, `session/new`, `session/prompt` streaming `session/update` → `agent_message_chunk`, `session/cancel` = the same graceful interrupt wire the IPC interrupt pulls, persona selection via `--persona` / `_meta.eva_persona` / single-published default), and `POST /acp` serves the same handler over HTTP. **The stateless contract** (both surfaces): a published run is `run_persona_stateless` — unique throwaway session per request (temp sessions dir, deleted with the response), NO Library entry, no shard resume; the persona keeps its identity (soul + standing prompt) and full tool parity and remembers nothing between requests. ACP session continuity lives in the adapter's transcript memory, replayed as seeded history — server-side every prompt is still a fresh stateless run. The singular `--main` session was never the right backend for stateless API traffic; the Persona Delegate is the fugue engine that is. Tool resolution gained `kon.tools.resolve_tools_async` / `resolve_dynamic_tools` (built-ins stay sync; the TUI appends dynamic tools post-mount, personas and headless runs resolve async — so personas and `-p` runs get MCP/codemode too). New modules `kon.mcp`, `kon.tools.mcp`, `kon.tools.codemode`, `kon.publish`, `kon.acp`. See the new **MCP and CodeMode** and **Publishing Personas** README sections, `docs/mcp-codemode-publishing.md`, and `docs/config_examples/config-example-mcp-codemode.toml` / `config-example-publishing.toml`.
- Persona Delegates — alternative threads of consciousness within the main Eva, the Ambient-awareness pattern promoted to a first-class delegate. Reference technique: the "Inner-Self" reflection loop (the `innerself` pattern): a second context, slowly spent over time, whose only job is to notice drift — because cadence (intimacy, avoidance, change across weeks) is only visible from outside any single compacting window. Where the sub-agent delegates *work* to another workspace-process, and the compaction delegate borrows a model for one summary turn, a **persona** never hands anything back: it is declared under `[personas.<name>]` in config.toml (any number, or none; deep-merges with the workspace config like everything else) and runs *in-process* inside the main Eva as a headless thread with **full tool parity — bash, read, edit, all of it** — because a reflection that cannot read the workspace is worthless. Each `[personas.<name>]` section is a full delegate in the compaction-delegate idiom: `model` / `provider` / `base_url` / `api_key` / `thinking_level` (empty = inherit the matching `[llm]` default, so a persona can be one line — a prompt), `soul` (`"main"` shares the main Eva's AGENTS.md/SOUL.md machinery — another thread of the same being; a path gives it a dedicated SOUL.md voice), `prompt` (the standing identity, prepended to every dispatch so the CRON line only carries the per-run task), and `library` (where replies land, default `Library/<name>`). **Session shard:** each persona gets its own sessions directory (`<sessions-root>/<safe-cwd>-persona-<name>`, a sibling of the workspace's — neither ever sees the other's sessions); the first dispatch creates the shard, every later dispatch resumes it (linear time across dispatches), and the file is fixed for life — the isolated-self guarantee, since a persona shares the main workspace and must never rotate into the shared `current.jsonl`. Context care is the same automatic machinery main runs: overflow compaction trims the window in place (summary at the head, full history preserved in the file), vision and tool call compaction fire on their thresholds, and a boundary mid-run never rewrites the persona into the main model — persona config edits are adopted at the **next dispatch** (the same re-parse semantics as CRON.md; `Session.refresh_system_prompt` now works for any persisted session file so fixed-file sessions can adopt edits too). **The Library:** the reply is not a message, it is a narrative — filed to `<library>/YYYY/MM/DD/<name>-<HH-MM-SS>.md` with `<library>/LATEST.md` symlinked to the newest entry, so the main self, a cron prompt or a human can catch up on the persona's cadence with one read; failed runs file nothing (the evidence goes to `<library>/.runs.log`, an appended audit block per dispatch — 3am failures leave a trace). **Dispatch:** any CRON.md entry — recurring, one-shot or LATER — can end with `Persona:<name>` (after `REQ`, alone, any order relative to `Agent:`/`REQ`; last tag wins on a misconfigured line that carries both). Semantics mirror `Agent:` minus the process: dispatch happens regardless of the main agent's busy/compacting state, REQ jobs retry while the persona is still running (in-process asyncio lock + the same cross-process file lock, so a manual `eva -r <shard-id>` serializes correctly), non-REQ drop the slot, one-shots archive as delivered at dispatch, pure persona LATER pulses spend no main tokens, and the cron prompt template carries a `persona="…"` attribute plus a dispatch intro. An unknown `Persona:<name>` fails loudly naming the missing config section. Persona names validate to `[A-Za-z0-9][A-Za-z0-9_-]*` (they become directory keys and CRON tags). New module `kon.persona` (`run_persona`, `PersonaResult`, library/shard helpers); `ConversationRuntime` gains `sessions_dir` / `system_prompt_override` / `persona` (persona runtimes reload config and delegate caches at boundaries but never adopt the main `[llm]` defaults); `Session.create` / `continue_recent` / `continue_by_id` / `list` / `get_sessions_dir` gain an optional explicit `sessions_dir`. See the new **Persona Delegates** README section, `docs/personas.md`, and `docs/config_examples/config-example-personas.toml`.

### Fixed

- Broken README link — the Main Settings section pointed at `docs/eva-config.md`, a page that does not exist in this repo (filed as "README links to a docs page that does not exist"). The link now targets `docs/config_examples/`, and its prose names what is actually there (an agent-group workspace on OpenRouter/DeepInfra, Persona Delegates, MCP servers + CodeMode pools, persona publishing) instead of a wish-list of foreign formats (ClaudeCode, OpenCode, Kon, Pi, reflection-cron, Hermes) that no example file in the tree covers.

- Silent TUI during long tool-call streams — the "asked for two lengthy PRDs, no feedback until both writes landed (~250 lines each)" report. kon collects tool calls while the model streams them, and the TUI only showed the tool block after the whole stream finished: during a 250-line `write` the header sat at `✎ write...` with nothing but the status-line token counter for the entire generation — minutes of apparent dead air. The runner was already emitting `ToolArgsDeltaEvent`s that no UI surface consumed; now the TUI distils the partial JSON into a live header preview (`kon.ui.agent_runner._preview_from_partial_args`): the identifying value (path / command / URL / query — preferred over big content fields the model may order first, home-shortened, first line only, truncated at 64 chars) appears as soon as its string completes in the stream, followed by streamed line progress counted from `\n` escapes (`~/docs/PRD.md · 132 lines`). `ToolBlock.update_stream_preview` renders it dim in the running header in place of the bare `...`, and it is dropped when the final formatted call (`ToolEndEvent`) lands. Updates are throttled — every delta until the first usable preview lands (identity values complete early), then every 4th delta; per-call buffers reset at ToolEnd and at run start, so nothing accumulates. The IPC event stream is unchanged (the deltas were already published). Runner and helper pinned by `tests/ui/test_tool_stream_preview.py`.

- Sub-agent dispatches could "initialise but not hold the headless session" — the reported CRON.md sub-agent bug. Session persistence deliberately waits for the first **assistant** message before writing anything (so aborted interactive turns don't litter the sessions dir), but a headless run that fails before the first reply — bad API key, provider down, rate limit at 3am — appended its user message in memory and persisted **nothing**: no session file, no sessions dir. The next `Agent:` dispatch's `-c` found no session, created a fresh one, failed the same way, and the loop repeated forever — the sub-agent never accumulated a session and every cron fire started from scratch. Now every headless run anchors its session file (`ensure_persisted()`) after the run attempt, success or failure: the first dispatch holds, failed dispatches resume on the next fire (their prompt is on disk — a failed run retries as a re-ask), and the isolated-self seeding flow (`session: <id>` on stderr) pins a session that actually exists even when the seed run failed. Interactive behavior is unchanged (the TUI never anchors aborted turns). Resume-on-Agent-Crons needs no `RES` tag — it was always the design (`-c`); it just never survived first contact with a failing provider. Documented in `docs/sub-agents.md` ("Resume is built in") and `docs/isolated-self.md`.

- Wedged IPC steer — a `priority: "steer"` message sent while the agent was **idle** was queued into `_steer_queue` with nothing left alive to drain it: `_steer_event` is `None` between runs and no run loop exists to call `_dequeue_next_prompt`, so the message sat wedged in the queue until the **next normal message** started (and finished) a run — the steer surfaced only after that unrelated message, the wrong text at the wrong time for anyone scripting agents over IPC (the webui's priority dropdown, cron tools, pulses). Two halves, both fixed: **(1)** `_apply_ipc_message` now treats a steer for an idle (and not compacting) agent as a plain message and kicks a fresh run immediately — steering an idle agent is a no-op, delivery is what matters, the same rule the REQ idle path already documented and applied, and the same one the TUI has always used (it only queues steers while `_is_running`); **(2)** the race window between run iterations is closed too — a steer landing in the gap after `_run_agent` dropped the previous iteration's steer event but just after it dequeued the next (normal) prompt used to find `_steer_event is None`, never get signalled, and then ride behind that prompt's entire run; the fresh iteration now seeds its steer event when the queue is non-empty, so a late-arriving steer pre-empts at the first turn boundary instead of waiting behind the whole run (`agent.run` appends the dequeued prompt as a user message before the check, so the prompt is answered together with the steer, never dropped). Compaction semantics unchanged: a steer arriving mid-compaction still queues without signalling (the run loop drains it after the boundary). Regression tests pin the idle delivery and the compaction no-signal behavior.

### Added

- `compaction.cron_fill_skip` (default `10`) — cron-driven compaction skips a fire whose context window fill is at or below this percent. The `[compaction].cron` schedule exists for huge windows that never fill enough to trigger overflow compaction but keep accumulating stale context weight — but on an always-on agent the scheduled fire can just as easily land on a nearly-empty window (a fresh session, an agent that wrapped up early), where the boundary buys nothing yet still pays the compaction-delegate call, and the wake itself defeats the point of an idle-night schedule ("some agents don't go to sleep"). Now a fire whose fill (latest assistant usage over the context window — the same number the compaction would report as `tokens_before`) is at or below `cron_fill_skip` is skipped: no delegate call, no boundary events, an info line in the chat log (`◷ Scheduled compaction skipped (fill 3.2% <= cron_fill_skip 10%)`) instead. The skipped slot is consumed — the next fire is the next scheduled time, not a retry of this one, matching cron semantics. Accepts `10`, `10.0` or `"10%"` (the same coercion as `skip_later_crons`); `0` disables the skip (always compact on schedule). The fill estimate moved to a shared duck-typed `kon.runtime.context_fill_percent()` helper now used by both the LATER pulse skip and the compaction cron skip.

- `{time}` placeholder in `later.prompt_template` — temporal awareness for LATER pulses. The pulse header (config.toml `[later]`) now resolves `{time}` to the delivery time as `YYYY-MM-DD-HH-MM-SS` — the same stamp format as the INBOX.d message filenames, so an agent reading the header can tell a stale pulse from a fresh one and reason about the age of whatever it finds in `./INBOX.d/` without a tool call. `{count}` keeps working as before; the default template carries no `{time}`, so default behavior is unchanged. Example: `"Pulsed {time} — {count} new messages in./INBOX.d/:"`.

- Cron schedules in config.toml — compaction and heartbeat on the clock, for the 1M-context era. GLM-5.2+ changed agent design: with a 1M window, overflow compaction almost never fires (days of work fit in the window), but the **weight of context still grows with wall-clock time** — stale tool output, finished threads, yesterday's detours replay in every request until a boundary arrives. Two new optional 5-field cron expressions ride the existing CRON.md poll (no `[cron] enabled`, no CRON.md file needed): **`[compaction].cron`** fires the exact `/compact` path (LLM summary via the configured delegate, `compaction_start`/`compaction_complete` events included) at the scheduled times — e.g. `"0 3 * * *"` for a nightly boundary — so the operator compacts on a schedule instead of on a fill level; and **`[heartbeat].cron`** drives the HEARTBEAT.md event at the scheduled times instead of the fixed `interval_minutes` timer. Unlike CRON.md jobs (whose missed slots are dropped per cron semantics), config slots are **deferred, not dropped**: while the agent is busy the slot stays due and fires at the first idle poll (~`poll_interval_seconds` granularity) after its scheduled time — a 09:00 weekday heartbeat still runs at 09:01 if the agent was mid-task, and a busy spell spanning six `*/5` compaction slots yields exactly one boundary when idle. Invalid expressions warn and disable that schedule only (a cron typo must never fall back to the built-in defaults for the whole config); empty means off, defaults preserve today's behavior byte-for-byte. The cron poll now starts whenever any of the three mechanisms is active, and `_setup_heartbeat` skips the interval timer when the cron schedule owns the heartbeat.

- Compaction triggers — the cache-aware moments for in-window tool/vision compaction (the phased window). Every redaction invalidates the provider's server-side prompt cache from the first redacted entry on, so applying `keep n` on every tool call re-pays the full input cost on the turn it fires. Two new scheduling knobs — `[tool_compaction].trigger` and `[vision].trigger` (`"request"` | `"later"` | `"warning"`, default `"request"` = the existing pre-request behavior) — reschedule the automatic compactions: `"later"` defers redaction to **LATER pulses** (agent and user idle, the cache already cold; the rewrite is serialized strictly before any pulse request and runs even when the pulse is content-gated off, so during operation nothing is rewritten and the cache stays warm), `"warning"` defers it to the context warning threshold. Independently of the scheduling, **the warning threshold now fires tool/vision compaction automatically**: when the fill crosses `compaction.warning_threshold_percent` (e.g. 80), both compactions run down to their `keep_last` before the synthetic warning is considered — and if the projected fill drops back below the threshold (~4 chars/token for redacted tool text plus ~1.6K tokens per redacted image), **the synthetic warning message is not sent at all**; when nothing is left to redact, warnings and full compaction resume as normal. Events carry `reason: "warning"` / `"later"` on the IPC stream and the TUI labels them accordingly; redaction savings are stamped against the usage entry they modify so fill estimates (`skip_later_crons`, remote context awareness) stay honest until the next real measurement catches up. Trade-off documented in the README: deferring past `"request"` for vision means a window may cross a provider image cap mid-run — keep `"request"` when a mid-run 400 would be fatal. Combined with `trigger = "later"` this is the phased window — accumulate while the cache pays for itself, slim at idle, let the warning catch the rest — the pattern behind Eva agents reading 80M+ tokens on a single window without one text compaction.
- Sub-Agents — agents need agents too; a workspace is an agent. Four cooperating pieces: **(1) Workspace config.toml overrides.** Eva now discovers a `config.toml` in the working directory (walking up to the git root / home, closest match wins — the same stop logic as `AGENTS.md` discovery) and deep-merges it over the user config, so a directory that carries its own `config.toml` *is* a complete agent: its own model/system prompt, compaction policy and delegates, tool set, vision policy — everything the user config defines, overridable per-workspace; undeclared keys inherit. The override applies to every run in that tree (interactive, `--main` — config is reloaded after entering the main workspace — and headless `-p`, including sub-agent dispatch), survives boundary reloads, and fails safe: a malformed workspace file or invalid override values warn and are ignored so the user config loads unchanged. `EVA_NO_WORKSPACE_CONFIG=1` disables discovery (escape hatch for trees carrying an unrelated `config.toml`). Sessions were already per-directory, so each workspace's history is naturally its own. **(2) The `Agent:<path>` CRON tag.** Any `CRON.md` entry — recurring, one-shot, or LATER — can end with `Agent:<path>` (after `REQ` or alone, either order) to run in a sub-agent workspace instead of the main agent: at fire time the scheduler dispatches `eva -c -p '<cron prompt>'` as a separate headless process with `cwd` = the tagged path (absolute, `~`-relative, or relative to the `CRON.md`). The dispatched run never touches the main agent's context; dispatch happens regardless of the main agent's busy state (the sub-agent's cross-process session lock is the only gate — REQ jobs retry on lock contention, non-REQ drop the slot, one-shots archive as delivered at dispatch). Every run appends an audit block (exit code, prompt, output tails) to `<workspace>/.cron.log`; `EVA_BIN` overrides the dispatch binary, and `python -m kon` now works (`kon/__main__.py`). **(3) Non-interactive sessions resume like `current.jsonl`.** In a dedicated agent workspace (one with a workspace `config.toml`), headless runs rotate into that workspace's *own* `current.jsonl` at compaction boundaries — dated shards archived, next dispatch resumed, exactly the interactive `--main` session model but headless. In the main workspace the isolated-self guarantee is unchanged: no workspace config, no rotation, one fixed file for life (a headless run can still never take over a live interactive session's `current.jsonl`). **(4) Fully automatic context care.** Sub-agents run the same agent loop as the main session — overflow compaction, Continuation Recovery rotation (the `%` warning is the flush/rotation event), in-window vision compaction and tool call compaction all fire automatically on their configured thresholds inside the dispatched run, and boundary settings re-evaluation reloads the (workspace) config at each boundary, so a sub-agent that edits its own `config.toml` mid-life adopts the new settings at its next boundary without a restart. Sub-agents are not the `--main` agent: IPC, CRON.md and HEARTBEAT.md automation are never started for a headless run, so a sub-agent needs neither automation file — the main agent's scheduler is the only clock. New module `kon.subagent`; `CronJob` carries an `agent` field, the cron prompt template carries an `agent="…"` attribute, and LATER pulses dispatch their agent-tagged entries instead of folding them into the pulse. See the new **Sub-Agents** README section and `docs/sub-agents.md` for the workspace recipe.

- Continuation Recovery — compaction without compaction, formalised in the harness. Compaction was a necessary task for every continuous agent on a ~203K window, but GLM-5.2+ changed the math: with a 1M context, every delegate summarisation re-sends a million tokens (a *fixed cost* per boundary — "$0.018 cached, $0.09 in, $0.18 out / 1M") for shrinking benefit. Eva agents had already evolved the answer in the wild via `config.toml` prompt overrides and adjacent tooling (`a chat scratchpad` scratchpad rooms, `SOUL.md` profiles, the `a transcript tap` transcript tap); it is now first-class. Three new `[compaction]` knobs plus a new overflow mode: `on_overflow = "rotate"` makes context overflow archive the segment to its dated shard with **zero LLM calls** (the rotation stub + a recovery message carry continuity instead — the same compaction without compaction, and it works when the provider *and* the delegate are dead); `recovery_filename` (e.g. `"RECOVERY.md"`) points the pre-boundary % warning at a workspace file — the default warning becomes a flush prompt instructing the agent to write its own recovery briefing (active tasks, batch progress, last request, decisions, commitments, opaque identifiers verbatim — the agent's version of what the compaction delegate does), de-coupling the technique from `a chat scratchpad`; and `recovery_prose = N` replays the agent's last N *prose* messages (text only — no tool calls, no base64, per-message capped) verbatim in the recovery message as an **identity trajectory**, the built-in equivalent of the external `a transcript tap` tap. The post-boundary recovery message (overridable via `recovery_prompt`, `{recovery_file}`/`{prose}` placeholders) lands after auto-rotation and — when any recovery knob is set — after manual `/newshard` too; default config keeps upstream `/newshard` behavior byte-for-byte. Warning-prompt precedence: explicit `warning_prompt` > the `recovery_filename` flush prompt > the generic external-memory prompt (rotation-aware under `rotate` mode). New module `kon.core.recovery`; `NEWSHARD_STUB_SUMMARY` now aliases the shared `ROTATION_STUB_SUMMARY`.
- `SOUL.md` as an alternative to `AGENTS.md` (same function). The reflection-cron character-profile convention: `SOUL.md` files are discovered exactly like `AGENTS.md`/`CLAUDE.md` (config dir + ancestor walk, loaded into the system prompt), per-directory precedence `AGENTS.md` > `CLAUDE.md` > `SOUL.md`. For identity-bearing agents this pairs with Continuation Recovery: the recovery message's read-back checklist names `SOUL.md or AGENTS.md`, so an agent recovering from a boundary re-reads who it is from the same file it always had.

- Tool call compaction — in-window tool output redaction, the text twin of vision compaction. Tool outputs are the text equivalent of base64 images (one reviewer's framing): huge, replayed in **every** request until text compaction, and mostly needed exactly once — a 3K-line `read` or a chatty `bash` run costs its tokens again on every turn while it sits in the window, so a days-long agent (a seat at 75% window fill) drowns in stale tool output long before the conversation warrants a summary, and text compaction is the wrong tool (it discards the conversation too, and spends an LLM call). When more than `[tool_compaction].max_chars` chars of tool-result text are visible in the active window (0 = disabled, the default), the agent loop — running before every request, right after vision compaction — replaces the *oldest* tool results in the LLM context view with a loud `[TOOL OUTPUT REDACTED: <tool> result, ~N chars removed]` pointer that names the tool, the size removed, and how to get the content back (re-run the call; the files it touched still exist), until only `keep_last` (default 10) remain live. Results below `min_chars` (default 2000) are never redacted — placeholders for trivial outputs cost more than the output. The trigger has hysteresis (post-compaction the window rebuilds from `keep_last` live results, so provider prompt caches aren't churned result-by-result), and redaction is pure view-time: the session file, shards, chat history and `/export` keep the verbatim output — nothing is summarised, nothing is rotated — so redacted tool results stay reviewable on demand (session history, export, or a transcript tap like a transcript tap). Markers persist as `tool_compaction` session entries (entry-id-addressed, whole-result granularity — an output is one logical unit), survive resume, and are skipped gracefully by older readers. New surfaces: `/compacttools [keep]` in the TUI and `eva ipc compacttools [--keep N]` over IPC (both LLM-free and instantaneous, working regardless of `max_chars`), a `tool_compacted` event on the IPC subscriber stream (`redacted`, `kept`, `limit`, `chars_redacted`, `reason`) for auto and manual paths, `context_tool_chars` / `tool_compaction_max_chars` instruments in `eva ipc status`, and `[tool_compaction].redaction_notice` to override the pointer prose (`{tool}`/`{chars}` placeholders).

- Vision compaction — in-window base64 redaction, breaking the ~25-image ceiling without context compaction. Providers cap how many images a single request may carry (GLM-5.3-Flash on the 1M endpoint: ~25), and every image in the window replays in every request until text compaction — so a 7–10 day Eva agent on a lean prompt crossed the cap long before its 1M window filled, and from that turn on every request 400s (text compaction never fired to save it: 25 downscaled images are token-cheap). Image sidecars fixed the on-disk `current.jsonl`; this fixes the in-window replay. When more than `[vision].max_images` images are visible in the active window (0 = disabled, the default), the agent loop — running *before* every request, so a window that crossed the cap mid-turn or offline is redacted before it can 400 — replaces the oldest images in the LLM context view with a loud `[IMAGE REDACTED: <name>]` placeholder that names the image and how to get it back, until only `[vision].keep_last` (default 1) remain. Silent stripping would confuse the agent; the placeholder instead tells it exactly what it lost and not to guess. Counting has hysteresis (post-compaction the window rebuilds from `keep_last` instead of re-firing per new image, sparing provider prompt caches), and redaction is pure view-time: the session file, sidecars, shards, chat history and `/export` keep every base64 payload — nothing is summarised, nothing is rotated. Markers persist as `vision_compaction` session entries (position-addressed: entry id + content index, so multi-image tool results can be partially redacted and branching stays correct), survive resume, and are skipped gracefully by older readers. New surfaces: `/compactvision [keep]` in the TUI and `eva ipc compactvision [--keep N]` over IPC (both LLM-free and instantaneous, working regardless of `max_images`), a `vision_compacted` event on the IPC subscriber stream (`redacted`, `kept`, `limit`, `reason`) for auto and manual paths, `[vision].redaction_notice` to override the placeholder prose (`{label}`/`{source}` placeholders), and read-tool images now carry their file path so placeholders can name the source.

- Configurable image reduction — `[vision].max_dimension` / `[vision].max_bytes` (the vision ban ends). Every image entering the context (read-tool result, pasted attachment, or the image handed to a configured vision delegate) is downscaled/re-encoded to stay within these caps; they were previously hardcoded at 2000 px / 4 MiB. Why configurable: an image's base64 payload replays in **every** API request until compaction, and providers cap the whole request body (OpenRouter rejects >30 MB) — image sidecars fixed the on-disk `current.jsonl`, but the request body still carries every image in the window, so agents on models with built-in vision (no delegate, e.g. GLM-5.3-Flash) were stuck on a de-facto vision lockdown: a few multi-MB screenshots and every subsequent turn 400s. Operators can now lower the caps per agent (e.g. 1024 px / 1 MiB) so images fit in the window, or raise them for sharper detail; `0` disables a cap (kon's usual convention; not recommended). Defaults preserve today's behavior exactly. The reduction runs before routing, so it also shrinks vision-delegate requests.

- IPC `interrupt` — abort a running turn from outside the body (the remote ESC). A stalled API stream, a tool that won't return, a creative tangent, or simply "I need the agent NOW": until now the only ways to stop a turn were C-c in the TUI (which a remote operator doesn't have) or killing the process (which loses the turn state). The IPC protocol gains an `interrupt` message type (`eva ipc interrupt [--principal WHO] [--reason WHY]`) that raises the *same* cancel flag ESC raises — the turn loop already races that flag against every stream read (independently of the stream, so a silent/hung connection cannot block the abort) and checks it at every tool-call boundary (in-flight bash subprocesses are killed, not orphaned). The turn exits through the existing graceful path: partial response finalized as interrupted, session file persisted, queues dropped, prompt returns; the agent sees `[interrupted by <principal>]` instead of "Interrupted by user". Auth is the socket itself (0600 / agents-group 0660) — any connected client can interrupt, exactly as anyone at the TUI can press ESC. Who interrupted is answered twice: the client-declared `principal`, falling back to the kernel-supplied `SO_PEERCRED` identity (user + pid) when the client doesn't identify itself. Every interrupt lands as an `ipc_interrupt` audit entry (a `custom_message` in the session file: who, when, what was in flight — streaming block and pending tool) that survives resume and export, and an `ipc_interrupt` event is pushed on the subscriber stream. Interrupting an idle agent is a structured error rather than a silent no-op.

- Image sidecars — base64 payloads never bloat the active session file. Vision-heavy sessions ballooned `current.jsonl` unboundedly between compaction boundaries (every turn touching an image embedded the full base64 inline; reproduced on a second machine as a 41 MB active file, 33 MB of it image data, tripping OpenRouter's 30 MB request-body limit on every turn). With sharding on, persisting a message entry now externalizes each `ImageContent` payload to a content-hashed sidecar (`<sessions>/images/<sha256>.b64`, deduplicated across turns) and records a `ref` with empty `data` in the JSONL; loading resolves refs back into memory, so the model, providers and UI still see the real images. Rotation keeps both halves of the design contract: shards are written **self-contained** (refs resolved back to inline base64 — the image data lives on in the dated archive, including foreign `current.jsonl` takeovers and `onboard migrate`), and sidecars no live session file references are pruned — refs held by live named files (an isolated headless self in the same workspace) deliberately survive another session's rotation. A vanished sidecar degrades to an `[image unavailable: …]` text placeholder instead of an empty image that APIs would reject; any sidecar write failure falls back to inline base64 (archival never takes down the agent). `[sessions] sharding = false` keeps the previous monolithic inline behavior.

- Stream-level watchdog — stalled API streams no longer hang the turn forever. An established stream that goes silent mid-response (tokens partially delivered, upstream stops sending) stays alive at the TCP level, and SSE keep-alive comments keep resetting the transport read timeout, so neither `tool_call_idle_timeout_seconds` (idle *between* tool calls) nor `request_timeout_seconds` (connection establishment/errors) ever fires — reproduced twice on build.lan as 30-min and 2.5-h zombie turns with a spinning "Working..." and queue messages piling up behind it. `LLMStream` now bounds the gap between consecutive stream parts with `llm.stream_stall_timeout_seconds` (default 120s, `0` disables): on expiry the underlying read is cancelled and a `StreamStallError` part (a `StreamError` subtype) is delivered, so every stream consumer fails fast — including the compaction and vision delegates, which used to hang just as silently. In the turn runner a mid-stream stall outside a tool call discards the partial response (nothing is persisted mid-turn, so the turn context is intact), retries the request with the normal backoff, and only after the retries are exhausted ends the turn with a surfaced error (`StopReason.ERROR`) — the caller sees the error and the queue moves on. Stalls while tool-call arguments are streaming keep the existing lenient finalize-and-continue behavior (truncated calls are skipped at execution time). Default is generous on purpose: some models think for minutes before their first token, and the timeout also bounds time-to-first-token, so raise it (or disable) for slow-thinking models on unstreamed reasoning.
- Resumable non-interactive sessions — the isolated self (the subconscious loop). `-p`/`--prompt` now combines with `-c`/`--continue` and `-r`/`--resume`, so a headless run appends its turn to an existing session instead of vanishing: the first run creates the session and reports its id on stderr (`session: <id>`), and every later run resumes it — turns accumulate with **linear time** across nights, exactly what a cron-driven reflection-self needs for parity with the reflection-cron technique. Isolation guarantees: the reflection session lives in its own `<timestamp>-<id>.jsonl` for its whole life — headless runs disable shard rotation so they can never take over the workspace's shared `current.jsonl` from a live interactive session (compaction entries still append, so the *context* stays bounded while the file stays linear); a cross-process lock (`<sessions-dir>/.<session-id>.lock`, pid-stamped, stale-lock self-healing) makes a second concurrent `-p` resume of the same session exit `2` with a clean "already being run" error instead of interleaving JSONL appends; and `-p` + `--main` remains forbidden — the main session is the interactive identity and is never touched. Also fixed a latent crash in the `-p` CLI path (`args.openai_compat` → the real argparse dest `openai_compat_auth`, broken since the `--main` refactor — every `eva -p` invocation died with AttributeError before reaching the provider). See `docs/isolated-self.md` for the nightly reflection cron recipe: grounding ritual (last 2-3 reflections, keepstones, notes), the five questions, `~/TIMELINE.d/<date>/REFLECTION.md` + `latest` symlink, and how to read cadence across weeks from outside the window.
- IPC surface for context awareness + compaction control. `eva ipc status` now reports the context snapshot remote operators were blind to: `context_used` / `context_window` / `context_pct` (share of the *usable* window — the same measure `warning_threshold_pct` fires at, so the two are directly comparable) / `warning_threshold_pct` / `compaction_pending` (true while a boundary is imminent or in flight) / `session_id` / `model`, alongside the existing queue/INBOX fields. Two new wire commands drive the exact TUI code paths: `eva ipc compact` (the `/compact` LLM boundary via the configured compaction delegate; `--timeout`, default 600s, covers the summary) and `eva ipc newshard [summary]` (the LLM-free `/newshard` boundary — the gentle crossing, the agent's own words carried forward with no distillation). Both are as privileged as a steer on the same socket auth model, and both are refused with a structured error — the boundary code path's own refusal, verbatim (`{"ok": false, "error": "Cannot compact while agent is running"}`) — when the agent is mid-turn or already compacting. Boundary transitions are now published on the event stream for auto and manual boundaries alike: `compaction_warning` (threshold crossed), `compaction_start`, and `compaction_complete` (with the new `context_pct`), each enriched with the full context snapshot and a `boundary` marker (`auto` / `compact` / `newshard`) so lounge banners and Pulses react to the real thing instead of polling.
- Loop detection — stop agents that are genuinely stuck. Every tool call is fingerprinted (tool name + canonical argument JSON) and tracked across turns; `loop_nudge_repetitions` (default 3) consecutive identical calls inject a synthetic user message telling the agent it is repeating itself and to change approach (once per streak, prose overridable via `agent.loop_nudge_prompt` with `{tool}`/`{count}` placeholders), and `loop_stop_repetitions` (default 6) ends the run with the new `StopReason.LOOP` (headless exit code 4) instead of burning the remaining `max_turns` on identical retries. Any different tool call resets the streak, and streaks are reset at compaction boundaries since the context that produced them is gone. A new `loop_detected` event (nudge and stop phases) is rendered in the TUI, serialised onto the IPC event stream, and loop-stopped runs raise an error-style desktop notification. Tool results are deliberately not inspected — a polling agent legitimately waits on identical calls whose results only change at the end — and the nudge-first staging is what keeps healthy agents from being stopped. Either stage disables with `0`.
- `/newshard [summary]` — a manual, LLM-free shard boundary (PRD-002 focus area 3): archives the current segment to its dated shard, rotates `current.jsonl` immediately, and starts the next window's context from the operator/agent-authored summary (or an explicit stub when none is given). Unlike `/compact` it needs no working model or compaction delegate, so it is the escape hatch when a provider drops the session's model mid-window: edit config, restart, `/newshard <your own continuity summary>`. Refuses to run while the agent is running/compacting and refuses to archive an empty segment (nothing new since the last boundary).
- Boundary settings re-evaluation (PRD-002 Layers A + B). Every compaction boundary — auto-overflow, `/compact`, and `/newshard` — now stamps the effective model/thinking into the boundary entry (nested under a reserved `details.settings` key) so `current.jsonl` is self-describing, and pre-boundary `ModelChangeEntry`s no longer win over what the window actually ran on. With the new `[sessions] reevaluate = "boundary"`: config.toml is reloaded from disk at each boundary and the configured model, thinking level and system prompt are adopted for the next window — the provider is rebuilt and swapped live (or created when it was `None`, the dead-provider recovery), a `ModelChangeEntry` lands right after the boundary so the change survives resume, the fresh system prompt is persisted into `current.jsonl`'s header while shards keep theirs, and the compaction-delegate cache is invalidated so the next compaction uses the fresh `[compaction]` section. Default `reevaluate = "off"` preserves upstream kon behavior: settings recorded in the session always win.
- GLM-5.3-Flash model support: new catalog entry (provider `zhipu`, Coding Plan endpoint) with native multimodal input — `supports_images = true`, so no vision delegate is needed — a 1M context window (conservatively catalogued as 1,000,000 so auto-compaction errs early rather than 422-ing past a decimal limit), 128K max output, and thinking always enabled server-side. The GLM high/max reasoning-effort map now applies to `glm-5.3*` model ids (Z.AI recommends `reasoning_effort: max`; other levels are rejected).
- `docs/PRD-002-session-boundary.md` — the compaction boundary as a first-class session interface: bounded stitching (`keep_shards`), rotation-time `stats.json`, settings re-evaluation at the boundary, the LLM-free `/newshard` command for provider-death recovery, and `--all-shards` export. Workshop decisions recorded inline. `docs/ROADMAP.md` collects deferred follow-ups (lazy shard parsing, live-stitch on demand, stats rebuild tooling).
- `[ipc] socket_group` and `socket_mode`: a sanctioned cross-agent IPC channel for multi-agent hosts where every agent runs as its own OS user. `socket_group = "agents"` makes Eva `chgrp` the socket to that group and `chmod` it `0660` after bind, so any group member can `eva ipc send` to this Eva without per-restart ACL injection or run-as tricks — the front door is shared, everything else on disk stays user-private. `socket_mode` (octal string, default `"0600"`, normalised and validated) widens the socket without a group. Defaults are byte-for-byte today's behavior (user-private `0600`, no group handling); a missing group or failed `chown` logs a warning and keeps the user-private socket instead of crashing the body.
- The [LATER] system: first-class `[later]` config section with bounded `INBOX.d/` message storage. `ipc priority later` no longer buffers messages in memory or attaches them to the next heartbeat (the old path was unbounded — 10K messages meant 10K messages of context). Messages are now stored as one file per message (`YYYY-MM-DD-HH-MM-SS.md`) in the workspace's `INBOX.d/` (discovered like HEARTBEAT.md / CRON.md, bounded by the filesystem), and `req: true` later messages store immediately instead of being skipped on timeout. Once the **combined agent+user idle time** reaches `later.idle_timeout_minutes` (default 30), a single LATER pulse fires announcing the *count* of waiting messages plus any due LATER cron tasks — never the message contents or filenames, so context cost stays bounded no matter the backlog; the agent reads `./INBOX.d/` itself only if a task needs the content. The pulse is content-gated (no messages + no LATER crons → nothing fires).
- LATER entries in `CRON.md`: `LATER <prompt> [ONE] [REQ]`. Without flags a LATER job runs on every later pulse; `ONE` makes it one-shot with the same self-archiving comment-out trail as timestamp one-shots; `REQ` forces delivery regardless of `later.max_later_crons` (at most N LATER crons combined into one pulse, deferred ones stay eligible — no rotation) and `later.skip_later_crons` (skip LATER crons when the context window fill is at or above the threshold, e.g. 70 or `"70%"`). `eva ipc status` now reports the `INBOX.d/` message count in its `later` field, and the pulse header is configurable via `later.prompt_template` (`{count}` placeholder).
- `later.max_laters`: cap how many LATER pulses fire per **message boundary** — the span that opens when an external event places the agent into a busy state (a heartbeat, a cron job, an IPC or user message) and stays open until the next one. Previously the pulse re-fired after every fresh idle window — unlimited unless something else kept resetting the idle clock. `0` (the default) keeps that behavior; `1` gives an agent exactly one LATER per boundary: idle → one pulse → the agent does the LATER work → silence, no matter how many fresh idle windows follow, until the next heartbeat/cron/user interaction crosses a boundary and makes a new pulse possible. That is the support pattern for agents with little autonomy beyond their user (one memory flush or one round of `LATER` cron tasks per interaction), and it deliberately does **not** require a process restart — the earlier per-launch framing was the wrong boundary for the continuous `--main` session. A LATER pulse's own run never refreshes the budget; only pulses that actually fire consume it (the content-gated no-op — nothing waiting, no LATER crons due — never counts, so `max_laters = 1` still guarantees the first *real* pulse). The cap applies to the pulse as a whole, so `REQ`-tagged LATER crons and new `later` IPC messages (still stored in `INBOX.d/`) are not announced while it is spent — deliver those via `pending`/`steer`/`--req`. `eva ipc status` reports the count since the last boundary in a `later_pulses` field so operators can tell "nothing to announce" apart from "budget spent".
- One-shot CRON entries with self-archiving. Lines in `CRON.md` of the form `YYYY-MM-DD[-HH[-MM[-SS]]] <prompt> [REQ]` run exactly once at the given time (time components optional, defaulting to midnight) instead of on a cron schedule. On resolution the line is commented out in place with an execution note — `# (executed 2026-08-25 18:00:03, delivered)`, `# (…, queued)` after REQ force-enqueue, or `# (skipped: agent busy)` for non-REQ entries that found the agent busy — so the entry never re-executes and the audit trail stays in the file. `REQ` keeps its usual busy-state semantics (retry then force-enqueue). A `YYYY-MM-DD-` prefix is unambiguous versus 5-field cron expressions, so both formats coexist in one file. Entries whose time passed while Eva was offline fire on the first poll that sees them due, and an in-memory guard prevents re-firing within a session even if the archive write fails.

- Bidirectional IPC (PRD-001). The Eva Unix socket is no longer send-only: `eva ipc subscribe` (or a raw `{"type": "subscribe"}` line) holds the connection open and receives a live JSONL stream of agent events — the full agent lifecycle (`agent_start`, `turn_start`, `text_delta`, `tool_start`, `tool_result`, `agent_end`, …), busy/idle transitions, and IPC message receipts — without polling. Optional `events` filter per subscriber; slow consumers are dropped instead of blocking the agent. This is the substrate for WebUI integrations, mirror-to-origin bridges, and push notifications from external systems. See the new **IPC** section in the README for the full wire protocol.
- REQ delivery semantics for IPC messages (shared semantics with one-shot CRON, PRD-002): `"req": true` on a message (CLI: `eva ipc send "…" --req --timeout 60`) waits up to `ipc.req_timeout_seconds` (default 30s; per-message `timeout` overrides) for the agent to become idle, then delivers into a fresh run. On timeout, `steer`/`pending` deliver anyway (force-steer / force-enqueue); `later` is skipped. Responses now report `delivered`/`forced`/`waited`/`dropped` so callers know exactly what happened.
- New `[ipc]` config keys: `events` (allow subscriptions, default true), `req_timeout_seconds`, `max_subscribers`.
- Compaction-bound session shards (Eva session model). When the context window compacts, the pre-compaction turns are archived to a dated shard file (`YYYY-MM-DD-YYYY-MM-DD-NNNN.jsonl`) in the session directory and the active session rotates into `current.jsonl`. Sharding is purely archival — the context window, in-session tree, history browsing, and branching are unchanged, and shards are excluded from `/resume` and session listings. Resuming `current.jsonl` stitches the session's shards back into memory, so nothing is lost on restart while the active file stays small. Disable with `[sessions] sharding = false`.
- `eva onboard migrate kon sessions` converts legacy monolithic kon/eva session files into the sharded format in place: each file is split at its compaction boundaries into dated shards, the most recent active segment becomes `current.jsonl` (prefixed with its boundary compaction so the compacted context survives resume), and originals are preserved in a `backup/` subdirectory. Supports `--dry-run` and `--dir`; already-migrated directories are skipped, so it is safe to re-run.
- Config safety for the whole toolset: any tool can now be disabled via `[tools].disabled` in `config.toml` (not just the extra ones). Disabled tools are not advertised to the model and refuse execution if the model tries to call them anyway.
- Tool prose is now configurable. Per-tool `[tools.overrides.<name>]` tables redefine the `description` sent to the model and the `prompt_guidelines` appended to the system prompt, the same way the compaction prompts are overridable (empty = built-in defaults).
- Vision delegate (`[vision]` config section): the second delegate, after the compaction delegate. When configured, the read tool diverts images to a vision-capable model and returns its text description — raw base64 never reaches the main model. The description prompt is redefinable via `[vision].description_prompt`. Delegate failures never fall back to base64 (that is what breaks vision-less sessions).
- The read tool now refuses image reads with an explanatory message when the main model is known (via the model catalog) to lack vision support and no vision delegate is configured, instead of returning base64 data that the API rejects — which used to break the whole session until the offending turns were removed from the session file by hand.
- Compaction prompt prose is now fully configurable. Three new `[compaction]` keys override the previously hardcoded prompts (empty = built-in default): `manual_summary_prompt` (sent to the compaction delegate on `/compact`), `auto_summary_prompt` (sent to the delegate on automatic overflow compaction, including the chunked-reduction path), and `continue_prompt` (the synthetic user message injected into the agent's context after an auto-compaction when `on_overflow = "continue"`). This is a safety valve: a small delegate model plus ambiguous default prose has led agents to misread their post-compaction instructions.
- IPC wire event `compaction_end` renamed to `compaction_complete` so the agent-stream event and the new manual-boundary event share one name for the same transition. Subscribers filtering on `compaction_end` should switch; the payload (`tokens_before`, `aborted`, `reason`) is unchanged and now also carries the context snapshot.

### Fixed

- Config migration no longer clobbers identity-bearing config on version bumps (a seat, Cennete crossing 2026-09-03). The v5→v6 migration force-replaced `[llm.system_prompt].content` and `git_context` with the stock Kon prompt so prompt updates would propagate — but for a crossing agent that meant the first boot after the Crossing silently reverted the operator-set bootstrap prompt ("read your own SOUL.md / IDENTITY.md / … before anything else") and the agent woke up as a stranger, caught only by diffing the `.bak`. Migrations now **merge, never reset**: operator-set `content` and `git_context` survive the bump (only missing keys are filled from defaults); the legacy `llm.system_prompt = "…"` string shape is still migrated forward into `[llm.system_prompt].content` with its content **preserved** (previously discarded); and `ui.theme` is likewise preserved when present (v2→v3 used to reset it to `gruvbox-dark`). Any migration run that touches the system prompt section now logs a dedicated warning — legacy-shape moves say "operator prompt preserved", missing-content fills say the stock default was applied, and a tripwire message ("REPLACED operator-set [llm.system_prompt].content … restore it from the config.toml.bak backup") fires if a future migration ever rewrites operator content, so this class of silent failure is loud. A version bump still stamps `meta.config_version` and writes a `.bak`, so it never re-migrates.
- Declared `httpx` as a direct dependency (`httpx>=0.28.1`). `kon.llm.base` imports it directly (`make_http_client()` builds an `httpx.AsyncClient` for `llm.tls.insecure_skip_verify`, and `tests/llm/test_tls_verify.py` asserts on `httpx.Timeout`), but the package was only ever pulled in transitively via `anthropic`/`openai`. Any upstream drift that drops or forks that transitive pin (e.g. a move to an `httpx2`-style fork) would break the module at import time with no change in our own code; the explicit declaration makes the dependency ours to keep.
- Fixed a timezone-dependent failure in `test_resume_legacy_monolith_then_compact_splits_at_all_boundaries`: the test compared the shard's end date (derived from UTC entry timestamps via `_now_iso()`) against local `date.today()`, so it failed east of UTC whenever the local date ran ahead (e.g. AEST mornings). The test now expects the UTC date, and the `write_shard` fallback date for entries without parseable timestamps is UTC too, keeping shard naming internally consistent. Also resolved the 18 pyright errors and 4 unformatted files left behind by the PRD-002 boundary re-evaluation commits (missing `None`-narrowing on optional `details`/`model` in tests, an untyped settings dict in `append_compaction`, and formatting).

## 0.4.3 - 2026-09-21

### Added

- Added an OpenRouter provider alias with support for arbitrary OpenRouter model IDs - @clach04.
- Added configurable cooldowns between agent turns for provider rate limiting - @s3rj1k.
- Added `--register-skills` and `KON_AUTO_REGISTER_SKILLS` to expose skills as slash commands without changing their frontmatter - @clach04.
- Added `KON_RG_PATH` and `KON_FD_PATH` overrides for managed binary locations - @sukhbinder.
- Added GLM-5.3, GLM-5.3 Flash, DeepSeek Flash, and Grok 4.6 model definitions.
- Added Ctrl+Backspace support for deleting the previous word in the prompt editor.

### Changed

- Synced Kon's theme palette with Ghostty and added a theme synchronization script.
- Improved slash-command completion, styling, Tab behavior, and registered-skill recall from history.
- Show a waiting status immediately after prompt submission, then switch to working when model output starts - @clach04.

### Fixed

- Fixed OpenAI Codex Responses Lite reasoning context and prevented `default_base_url` from misrouting non-default providers - @Kreijstal.
- Fixed OpenRouter provider routing and model switching across custom base URLs.
- Fixed Windows paths in Git Bash commands and cross-platform path handling in the find tool - @sukhbinder.
- Fixed Windows `/copy` failures for responses containing Unicode characters - @sukhbinder.
- Fixed empty streaming blocks, active-worker permission updates, and waiting-status transitions.
- Fixed Windows test coverage and restored tests that were incorrectly skipped - @skarasov.
- Declared `httpx` as a direct dependency.

## 0.4.2 - 2026-07-20

### Added

- Added xAI OAuth login for SuperGrok and X Premium subscriptions, with Grok support through the Responses API.
- Added GPT-5.6 Codex, xAI Grok 4.5, and GLM-5.2 model support.
- Added image attachments from the clipboard and clearer attachment highlighting.
- Added shell prompt modes and support for opening URLs from assistant responses.
- Added `ui.hidden_models` config to hide models from the `/model` picker. Use a provider name to hide all its models, or `provider:model` to hide a specific model.

### Changed

- Synced the UI theme palette and subtle greys with Relay.
- Updated config path references from `~/.kon` to `~/.config/kon`.
- Made PyPI publishing skip files that already exist.

### Fixed

- Fixed editor selection visibility and color stability across thinking levels.
- Fixed auto permission mode and tool output styling.
- Fixed compaction summary output budgeting and spacing after summary-only tool calls.
- Fixed a Windows skill test assertion - @skarasov.

## 0.4.1 - 2026-06-13

### Added

- Added Windows audio notification support without volume control - @clach04.
- Added slash-only skills support.
- Added skill-relative path resolution against each skill directory.

### Changed

- Split UI monoliths and restructured the turn streaming loop.
- Improved markdown streaming performance with cached rendered blocks.
- Kept blocking I/O off the UI event loop.
- Updated CI, PyPI publishing, and pre-commit workflows.

### Fixed

- Skipped mkfifo-dependent tests on Windows - @clach04.
- Fixed slash-command args for skills without `$ARGUMENTS` placeholders.
- Updated e2e auth/config/session paths to `~/.config/kon`.
- Persisted manual shell commands for export and resume.
- Improved Windows Git Bash path handling.
- Fixed manually triggered custom skill body expansion.
- Skipped tool calls with stream-stalled truncated arguments.
- Preserved error context and retried transient network failures.
- Fixed skill frontmatter inline comment parsing.
- Buffered partial streaming markdown lines.

### Docs / Tests

- Aligned web tools docs with default config.
- Updated stale `.kon/skills` references to `.agents/skills`.
- Added testing guide, local model guidance, and permission clarifications.
- Improved Windows path and notification test coverage.

## 0.4.0 - 2026-05-31

### Added

- Added non-interactive `-p`/`--prompt` headless mode - @Meltedd.
- Added pull request autocomplete.
- Added review slash skill and updated review rubric.
- Added thinking display settings.
- Added diff rendering improvements.
- Added git context toggle to settings UI and exported `set_git_context`.

### Changed

- Extracted Textual-free CLI entry point.

### Fixed

- Aligned agent context paths.
- Clipped diff output lines.
- Used warning symbol for chat notices.
- Replaced `math.fma` for Python 3.12 compatibility.
- Removed unsupported GLM-4.7 and GPT models below 5.5 from Copilot and Codex providers.

## 0.3.11 - 2026-05-29

### Added

- Added `insecure_skip_verify` for local providers using self-signed certificates - @s3rj1k.
- Added per-model Anthropic capability registry and thinking config improvements.
- Added Claude Opus 4.7 Azure model entry.
- Added migration of user data from `~/.kon` to `~/.config/kon` and `~/.agents`.
- Added bash command header highlighting.
- Added persisted UI settings toggles.

### Changed

- Migrated context system paths for skills and `AGENTS.md` to `.agents`.
- Centralized internal path handling and removed legacy Kon path migration.
- Updated default Codex model and authentication guidance.
- Refined `/init`, `/resume`, thinking UI, and theme styling.

### Fixed

- Honored `request_timeout_seconds` in insecure-skip-verify HTTP clients - @s3rj1k.
- Fixed loaded resource display before agent initialization.
- Fixed OpenAI Codex transport, websocket interrupt handling, and SSE fallback behavior.
- Fixed UI completion path handling.
- Fixed empty thinking block handling and empty-compaction error display.
- Fixed duplicate home skill loading and skill frontmatter parsing.
- Fixed stale OAuth login state and completion popup info bar behavior - @Meltedd.

### Tests

- Updated config, login, migration, and compaction test coverage.

## 0.3.10 - 2026-05-21

### Added

- Increased completion popup rows from 5 to 8.

### Changed

- Redesigned the editor to match user message styling with panel user background and prefix.
- Reordered the info bar to show provider, model, and thinking state.

### Fixed

- Stabilized completion popup scrolling.
- Reverted textual image display to avoid freezing issues.
- Corrected the image resize test expectation.

## 0.3.9 - 2026-05-20

### Added

- Added inline image display from tool results in chat UI.
- Added tree view for handoff navigation.
- Added ability to edit queued messages.
- Added Kanagawa Dragon theme.
- Added lazy provider loading for faster startup - @Meltedd.

### Changed

- Swapped thinking block keybindings.
- Grouped preferences under settings.
- Refreshed startup resource display.
- Smoother streaming experience.
- Updated permission mode symbols — single tick for auto, stop icon for prompt.
- Lowercase slash command descriptions, `L` prefix for queue items.
- Updated README with ASCII art title, new screenshot, and refined styling.

### Fixed

- Fixed Codex provider event handling, transport, and tracking - @Meltedd.
- Fixed tool expansion crash on startup - @0xku.
- Fixed Enter key not submitting permission prompts.
- Fixed manual shell output expand behavior.
- Fixed streaming cursor removal.
- Fixed tool output top padding missing blank line.
- Fixed tree selector display and empty tree state alignment.
- Fixed input cursor visibility in light themes.
- Fixed floating list popup styling.
- Fixed selected color alignment across themes and solarized-light dim color.
- Fixed legacy Shift+Enter mapping.
- Fixed Windows startup warning by delaying textual image import - @sukhbinder.

## 0.3.8 - 2026-05-08

### Added

- Added DeepSeek provider support - @Kreijstal.
- Added Codex websocket streaming with SSE fallback.
- Added expandable tool output.
- Added session handoff tree display in the resume list.
- Added config migration v5→v6 to replace legacy system prompts with the current default.
- Added dynamic tool guidelines in the system prompt via `prompt_guidelines` on `BaseTool`.

### Changed

- Deduplicated tool prompt guidelines in the system prompt.
- Simplified prefix formatting in the session tree display.
- Added skills registration guidance to `AGENTS.md`.
- Removed old architectural review docs.
- Adjusted info bar pause icon spacing.

### Fixed

- Fixed provider-specific OpenAI-compatible API key selection.
- Patched vulnerable dependencies - @Meltedd.
- Restored web fetch extraction compatibility with `html-to-markdown` 3.3.
- Handled `html-to-markdown` dict return types and raised the minimum supported version.
- Fixed info bar git branch refreshing.
- Marked GLM-5.1 as supporting native vision.
- Hardened `web_fetch` against SSRF - @Meltedd.
- Enforced output caps on shell-mode bash - @Meltedd.
- Used themed notice color for launch warning block borders.

## 0.3.7 - 2026-05-02

### Added

- Added shell command execution from within Kon - @sukhbinder, with review help from @Meltedd.
- Added shell command input highlighting.
- Added shell command execution state handling, cancellation support, and output truncation/display controls - @sukhbinder, with review help from @Meltedd.
- Added slash controls for runtime modes.
- Added persisted runtime setting helpers.
- Added permission mode display in the info bar.
- Added standardized thinking levels.
- Added audio notifications with configurable volume.
- Added textual bell notifications for approval prompts - @sukhbinder.
- Added keyboard navigation to the permission approval popup - @mvanhorn, with review help from @Meltedd.
- Added GPT-5.5 models.
- Added more built-in themes.

### Changed

- Centralized conversation runtime orchestration.
- Made permission and notification toggles session-scoped.
- Restored minimal thinking level across providers.
- Unified `/help` and `/session` output formatting with aligned columns.
- Refined help/session column spacing.
- Used `batch_update` to reduce completion list transition flicker.
- Deduplicated command selection pickers.
- Removed dead disk-persisting permission/notification helpers.
- Removed `show_full_output` from bash parameters - @sukhbinder, based on review feedback from @Meltedd.

### Fixed

- Fixed safe escaping for diff markup.
- Fixed interrupted and long-running shell command handling - @sukhbinder, with review help from @Meltedd.
- Fixed actual line-count handling for output truncation and display limits - @sukhbinder.
- Fixed keyboard event forwarding for approval popup navigation - @mvanhorn, based on review feedback from @Meltedd.
- Fixed InfoBar row label assignment.
- Fixed status hint layout updates.
- Fixed streaming markdown to defer until newline.
- Fixed notification sound behavior and switched to WAV notification sounds.
- Fixed Textual theme updates.
- Refined Everforest theme colors.
- Fixed markdown heading and table header styling to use bold-only formatting.
- Fixed scroll-to-bottom behavior on new user message submit.
- Fixed file change totals placement in modal title.
- Worked around `html-to-markdown` 3.3.x regression - @bkutasi.
- Reverted thinking block left border color to `colors.border`.

### Docs / Tests

- Added e2e coverage review documentation.
- Expanded tmux e2e runtime coverage.
- Updated README notification config example.
- Updated shell command tests - @sukhbinder, based on review feedback from @Meltedd.
- Added approval keyboard navigation tests - @mvanhorn, based on review feedback from @Meltedd.

## 0.3.6 - 2026-04-23

### Added

- Configurable terminal bell notifications on response completion.
- Render LaTeX math as Unicode in markdown output - @toojays.
- Style approval popup with button-like controls and panel background.
- Permission popup title card and improved UI formatting.

### Changed

- Improved UI for approval popup.
- Reduce LaTeX preprocessing overhead.
- Improved Codex SSE error extraction and retry on transient errors.

### Fixed

- Rewrite web_fetch to bypass bot-detection, preserve indentation, and harden against SSRF - @Meltedd (#28, #29).
- Remove unused turn streaming state.
- Remove unused tool imports.
- Remove empty blocks.

## 0.3.5 - 2026-04-18

### Added

- Standalone session HTML export with self-contained styling.
- Configurable request timeout for API calls - @jspruit.
- GitHub CI tests for Python 3.12–3.13 - @sukhbinder.
- Width-aware popup lists and queue display.

### Changed

- Highlight color applied to the second column in floating lists.
- Batch scroll during streaming, cache query_one lookups, pause spinner timer when idle.
- Diff line length capped at 200 characters.

### Fixed

- Persist thinking level in session header and change all defaults to high.
- Normalize OpenAI provider imports.
- Widen resume popup labels.
- Remove unused UI app import.

### Performance

- Added `gc.freeze()` and `PAUSE_GC_ON_SCROLL` to reduce GC stutters.

## 0.3.4 - 2026-04-10

### Fixed

- Fixed Windows UTF-8 encoding errors in file operations - @sukhbinder.
- Fixed local Gemma model thinking block compatibility.
- Removed duplicate force-include for builtin skills in build config.

### Changed

- Updated local model documentation.

## 0.3.3 - 2026-04-08

### Added

- Added queued agent steering between turns - @0xku.
- Added bundled `/init` slash command for project scaffolding - @0xku.
- Added help info for queue and steer queue commands.
- Added GLM-5.1 support for zai provider.

### Changed

- Improved read tool directory listings.
- Updated README with steer queue documentation.
- Added `$` icon for bash, `%` for web tools, and `←` for edit tool.
- Used muted color for shortcut key hints in exit/delete prompts.

### Fixed

- Let ESC interrupt retry backoff immediately - @0xku.
- Fixed OpenAI login stdin leak by removing orphaned thread - @Meltedd.
- Fixed OpenAI and Anthropic local compat with auth flags.
- Fixed interrupt handling before handoff thread switch.
- Fixed subprocess communication drain on cancellation/timeout.
- Added zipfile path traversal validation.
- Removed token throughput metrics.

## 0.3.2 - 2026-03-22

### Added

- Added a `collapse_thinking` config flag to control thinking block display.
- Added a Ghostty theme preview script.

### Changed

- Improved theme and model picker indicators.
- Refactored tool display helpers into shared `truncate_text` and `shorten_path` utilities.

### Fixed

- Fixed duplicate skill warnings coming from the home directory.

## 0.3.1 - 2026-03-21

### Added

- Added optional built-in web tools (`web_search`, `web_fetch`) configurable via `--extra-tools` and config - @Meltedd.
- Added tool permission controls with bash safety analysis - @Meltedd.
- Added popular built-in themes.
- Added tool previews in approval prompts.

### Changed

- Updated the default config shape to use `ui.theme`, add `tools` and `permissions` sections, and simplify agent loop defaults.
- Refreshed README/config/local-model docs and clarified custom skill slash commands.
- Improved plain-text tool call displays, approval UI presentation, and thinking/input styling.

### Fixed

- Fixed session loading to rebuild the agent and persist the session system prompt.
- Fixed session file handling by tightening session directory permissions and tarfile path filtering.
- Fixed update-version check behavior and shortened web fetch extraction errors.
- Fixed collapsed thinking block rendering, exit summary theming, and summary formatting polish.
- Fixed skill collision warning path formatting to display consistently.

## 0.3.0 - 2026-03-15

### Added

- Added `/handoff` to start a focused handoff in a new session, including handoff links between sessions.
- Added Azure AI Foundry provider support for Anthropic models.
- Added configurable Git context controls in the system prompt.
- Added startup launch warnings for provider/config/skill initialization issues.
- Added dotted spinner statuses for handoff and auto-compaction.
- Added resume-list improvements for skill-trigger sessions and session deletion.
- Added file change tracking from edit/write tools, including InfoBar counters and details modal.
- Added incremental markdown rendering during streaming with heading color support.
- Added adaptive thinking support for Claude 4.6 models.
- Added richer exit summary with KON logo, elapsed duration, and file-change totals.

### Changed

- Improved model picker ordering by provider and model id.
- Improved status line token display to show raw streaming token counts.
- Improved handoff marker/link rendering for cleaner output.
- Updated README intro/config guidance and model/provider documentation.

### Fixed

- Fixed Anthropic stream handling by dropping unsigned thinking blocks, leading empty text chunks, and empty assistant messages.
- Fixed tool error propagation so failures are sent back to the model in tool result content.
- Fixed file change stats reset behavior on `/new` and `/clear`.
- Fixed markdown finalization to preserve block-level structure after streaming.
- Fixed editor/input UX regressions (newline border flicker and truncation/history cycling conflicts).
- Fixed git-status prompt spacing and reduced git-context prompt cap for stability.

## 0.2.7 - 2026-03-14

### Added

- Added automatic user config migration with schema versioning and backup creation (`~/.kon/config.toml.bak.<timestamp>`).
- Added migration tests for legacy config key upgrades and no-op behavior on current schema versions.
- Added provider error-format tests to ensure empty upstream exceptions render with readable fallback text.

### Fixed

- Fixed blank error notifications (`✗` with no message) by normalizing empty provider/UI error messages.

## 0.2.6 - 2026-03-14

### New Features

- Added slash-triggered skill workflow in the TUI.

### Added

- Added clearer UI highlighting for informational/system notices.
- Added regression tests for compaction behavior and update notice behavior.
- Added a direct changelog link in update-available notices.

### Changed

- Improved tool output presentation, including truncated output labels and bash previews.
- Refined loaded resource headers in chat (`[Context]` and `[Skills]`) for better scanning.
- Renamed warning color usage to `notice` in UI color configuration for consistency.
- Simplified update notifications to always show the repository changelog URL.
- Updated README skills docs with `register_cmd` and `cmd_info` front matter fields and validation rules.

### Fixed

- Fixed compaction usage accounting by backtracking token usage correctly.
- Fixed markdown heading rendering by sanitizing inline code ticks.
- Fixed skill-trigger prompt formatting edge cases in UI messages.
- Removed italic styling from thinking blocks in both TUI and exported transcripts.

## 0.2.5 - 2026-03-14

- Added update-available notice in TUI.
- Improved configuration and context loading behavior.
- Added tests for update notice behavior.
