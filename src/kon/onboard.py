"""``eva onboard`` — agent onboarding entry points.

Currently hosts ``eva onboard migrate kon sessions``: converts legacy
monolithic kon/eva session files into the sharded format (compaction-bound
JSONL shards — see ``kon/sharding.py``). This is the onboarding step for
legacy agents (a seat, the agent, ...) and the foundation of the first-time
user experience: after migration a workspace's session directory holds
``current.jsonl`` (the active session) plus dated, read-only shards.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .sharding import CURRENT_FILENAME, DirMigration, migrate_sessions_dir, migrate_sessions_root

# Accepted (no-op) qualifiers for the migrate target; the actual target is
# "sessions". Accepts `kon sessions`, `eva sessions`, or bare `sessions`.
_ALLOWED_QUALIFIERS = {"kon", "eva"}
_MIGRATE_TARGET = "sessions"


def _resolve_target_dirs(target: Path) -> list[Path]:
    """Treat ``target`` as a single sessions dir when it holds session files.

    Otherwise treat it as the sessions root containing one directory per
    workspace.
    """
    has_jsonl = any(p.suffix == ".jsonl" for p in target.iterdir())
    if has_jsonl or (target / CURRENT_FILENAME).exists():
        return [target]
    return sorted(d for d in target.iterdir() if d.is_dir())


def run_onboard(args: argparse.Namespace) -> int:
    if args.onboard_action != "migrate":
        print(f"error: unknown onboard action: {args.onboard_action}", file=sys.stderr)
        return 2

    targets = args.targets or []
    unknown = [t for t in targets if t not in _ALLOWED_QUALIFIERS | {_MIGRATE_TARGET}]
    if unknown:
        print(
            f"error: unknown migrate target(s): {', '.join(unknown)}\n"
            f"expected: eva onboard migrate {_MIGRATE_TARGET}",
            file=sys.stderr,
        )
        return 2

    if args.dir:
        target = Path(args.dir).expanduser()
        if not target.is_dir():
            print(f"error: no such directory: {target}", file=sys.stderr)
            return 2
        dirs = _resolve_target_dirs(target)
    else:
        dirs = []

    dry_run = bool(args.dry_run)
    if args.dir:
        results = [migrate_sessions_dir(d, dry_run=dry_run) for d in dirs]
    else:
        from kon import get_config_dir

        results = migrate_sessions_root(get_config_dir() / "sessions", dry_run=dry_run)

    if not results:
        print("No session directories found — nothing to migrate.")
        return 0

    _print_report(results, dry_run=dry_run)
    return 0


def _print_report(results: list[DirMigration], *, dry_run: bool) -> None:
    verb = "would migrate" if dry_run else "migrated"
    total_shards = 0
    for result in results:
        if result.skipped_reason:
            print(f"{result.sessions_dir}: skipped ({result.skipped_reason})")
            continue
        if not result.files:
            print(f"{result.sessions_dir}: no migratable session files")
            continue
        print(f"{result.sessions_dir}:")
        for fm in result.files:
            total_shards += len(fm.shards)
            details = []
            if fm.shards:
                details.append(f"{len(fm.shards)} shard(s)")
            if fm.current:
                details.append(str(fm.current.name))
            details.append(f"backup: {fm.backup}")
            print(f"  {verb} {fm.source.name} -> {', '.join(details)}")
            for shard in fm.shards:
                print(f"    shard {shard.name}")
    if total_shards:
        action = "planned" if dry_run else "written"
        print(f"\n{len(results)} directory(ies) processed, {total_shards} shard(s) {action}.")
    else:
        print(f"\n{len(results)} directory(ies) processed.")
