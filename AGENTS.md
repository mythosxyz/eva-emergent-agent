# Agent Guidelines

## The project

This repository is **eva-emergent-agent**, the Eva distribution — the
agentic-runtime lineage forked from [kon](https://github.com/0xku/kon) and
carried forward (see [FORK.md](FORK.md) for the charter and
[NOTICE](NOTICE) for the attribution/lineage table). The kernel twin lives
at [eva-code-agent](https://github.com/mythosxyz/eva-code-agent) and is
the agentic-runtime this distribution ships on. **This repo is the
public head** (github.com/mythosxyz/eva-emergent-agent) since the
0.5.1 launch — the staging org served its purpose and is retired. The
surfaces kon users depend on stay drop-in compatible: the `kon` module
tree, `~/.config/kon` as a legacy config alias, session files and skills.
The going-forward identity is the `eva` binary, the `eva-emergent-agent`
dist, and the `eva_emergent_agent` shell (`eva_emergent_agent/` consumes
`kon` like a library, never the reverse — pinned by
`tests/test_emergent_peel.py`).

## Code Style

- Don't add trivial docstrings. Only add docstrings when explaining complex functionality.
- This project uses `uv`. Run `uv run ruff format.` after editing or creating any files.
- If generating and running a Python script, use `uv run python` instead of `python`.

## Testing

- Use `uv run python -m pytest` for testing in general; after edits/writes
- If the user asks for e2e tests then run the e2e tmux test if available

## Committing code

- If the user tells you to commit code, look at all the changes and create multiple commits if needed based on logical groupings
- Follow commit message conventions: `docs:`, `feat:`, `fix:`, `build:`, etc. for the commit prefix

## Pushing

- If the user asks you to push code, run these first before doing so: `uv run ruff format.`, `uv run ruff check.`, `uv run python -m pyright.` and `uv run python -m pytest` in parallel (same tool call)
- Only if these all pass without issues should you push otherwise report the warnings/errors back to user and ask for next steps

## Releases

- Releases are strict `X.Y.Z` versions (the update check requires it) tagged `v<version>`.
- The version scheme: the `0.5` line tracks the kernel's (eva-code-agent)
 series; the patch is this distribution's release increment.
- Bump all three version homes in the same motion (`pyproject.toml`,
 `src/kon/version.py`, `uv.lock`) with a CHANGELOG section.
- PyPI publishes as `eva-emergent-agent`. The tag-push workflow's OIDC
 lane activates when the project's trusted publisher is registered;
 until then releases upload with the token (twine, `--skip-existing`).
- Provenance law: kon stays named as origin; LICENSE/NOTICE/FORK.md are
 never scrubbed. Everything in this repo is public prose — keep it free
 of private infrastructure detail.
