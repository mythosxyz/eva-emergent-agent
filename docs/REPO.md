# This repository

`eva-emergent-agent` is the Eva distribution: the runtime lineage forked
from [kon](https://github.com/0xku/kon) and carried forward as a full
emergent agent. [FORK.md](../FORK.md) is the fork charter;
[NOTICE](../NOTICE) is the attribution and lineage record. The kernel twin
lives at [eva-code-agent](https://github.com/mythosxyz/eva-code-agent).

This directory is deliberately small. It holds the repository's own
documents — provenance and repo orientation — not the product manual.

## What lives here

| file | what it is |
|---|---|
| `why-eva.md` | Why Eva exists — the argument for the Context System. Kept for provenance. |
| `REPO.md` | This file. |

## Where the manual lives

The product documentation — planning, security, installation, initial
setup, ongoing management, monitoring, the Persona Engine, the Emergent,
inference — is published at **[docs.mythos.xyz/eva](https://docs.mythos.xyz/eva/)**.
Its source repository is `mythosxyz/eva-emergent-agent-docs`; this repo
ships no copies of it.

## Repository layout

```
eva-emergent-agent/
├── src/kon/               the kon-derived runtime (the kernel interface)
├── eva_emergent_agent/    the distribution shell: day cycle, sleep cycle,
│                          heartbeat, cron, IPC, personas
├── docs/                  repo documents (this directory)
├── tests/                 pytest suite
├── scripts/               development helpers
├── FORK.md                the fork charter
├── NOTICE                 attribution / lineage / marks
└── pyproject.toml         package definition (uv)
```

## Working on the code

- `uv sync --dev` — set up the environment.
- `uv run python -m pytest` — run the tests.
- `uv run ruff format .` and `uv run ruff check .` — format and lint.
- Provenance law: kon stays named as origin; `LICENSE`, `FORK.md` and
  `NOTICE` are never scrubbed.
