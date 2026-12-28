# FORK.md — the fork charter (distribution)

This repository, **eva-emergent-agent**, is the **Eva distribution** — the
runtime lineage that carries Kon forward as a full emergent agent. The
kernel — the hard fork of upstream [kon](https://github.com/0xku/kon) —
lives at [eva-code-agent](https://github.com/mythosxyz/eva-code-agent),
with its own charter. The two grow from the same root and honor the same
provenance law: kon stays named as origin, everywhere, forever.

## Lineage

1. **Upstream: [0xku/kon](https://github.com/0xku/kon)** — the original
 project, retired by its author in October 2026 (final release 0.4.3,
 commit `b96bda9`). The retirement notice asked that forks carry the
 lineage forward.
2. **Stewardship forks** — the community that picked up the torch,
 hardened the runtime (durable compaction, the day/sleep systems,
 personas, IPC provenance) and eventually split the tree in two:
 the kernel (tiny prompt, small toolset, kon's intentions honored)
 and this distribution (the emergent layers above the runtime).
3. **Here** — the distribution: `src/kon/` (the kon-derived runtime,
 MIT, upstream copyright carried verbatim in [LICENSE](LICENSE)) and
 `eva_emergent_agent/` (the distribution's own shell, MIT, authored
 by this project). [NOTICE](NOTICE) is the standing attribution and
 lineage/marks record.

## Provenance law

- **Provenance is never scrubbed.** Upstream pointers, LICENSE copyright,
 FORK.md and NOTICE travel with every redistribution and rename.
- **kon stays named as origin.** The `kon` module tree, the
 `~/.config/kon` legacy config alias, and the `kon-coding-agent` heritage
 dist name are kept as drop-in compatibility, not as debt.
- **The boundary is never merged across.** Everything here is MIT;
 kon-derived code stays MIT wherever it goes.
- **Upstream is severed.** No sync from `0xku/kon` without an explicit
 maintainer decision; the lineage grows forward from here.

## Naming

- The binary is `eva` (`[project.scripts]` in `pyproject.toml`); the
 module tree stays `src/kon` — that split is deliberate.
- "Eva" continues upstream kon's naming convention (kon is the artificial
 soul from *Bleach*; Eva is the mecha from *Neon Genesis Evangelion*).
