"""Persona delegates — alternative threads of consciousness within the main Eva.

A **persona** is a headless full delegate declared in ``config.toml`` under
``[personas.<name>]`` (any number, or none). Like a sub-agent it declares an
identity (a SOUL.md/AGENTS.md — or ``soul = "main"`` to share the main Eva's)
and a system prompt; unlike a sub-agent it is not a separate process in its
own workspace but an in-process thread of the main Eva:

- **Its own route.** ``model`` / ``provider`` / ``base_url`` / ``api_key`` /
  ``thinking_level`` follow the compaction-delegate pattern: empty = inherit
  the matching ``[llm]`` default, so a persona can be one line — a prompt.
- **Its own session shard.** Every dispatch appends to the persona's own
  JSONL session (a sibling of the workspace's sessions dir, never the
  shared ``current.jsonl``). The session is a fixed file for life (the
  isolated-self guarantee): compaction trims the *window* in place —
  summary at the head — while the linear file keeps the full history.
  Context care (overflow compaction, vision/tool compaction) is the same
  automatic machinery the main session runs. No babysitting.
- **Full tool parity.** Personas run the same agent loop as main, with the
  same tool set — bash, read, edit, all of it — because a reflection that
  cannot read the workspace or check the repo is worthless.
- **Replies via Libraries.** The run's final narrative is filed to
  ``<library>/YYYY/MM/DD/<name>-<HH-MM-SS>.md`` with
  ``<library>/LATEST.md`` symlinked to the newest entry — ambient
  introspection that accumulates as dated prose, not messages injected
  into anyone's context. When the persona already filed into its own
  library during the run (full tool parity — a reflection ritual that
  writes its own canonical artifact before ending), the engine does not
  file a condensed twin over it: the self-filed entry is canonical,
  ``LATEST.md`` is flipped to it, and the auto-filed copy is skipped
  (the twin anomaly). Personas that never self-file see no change.
- **No clock, no IPC.** A persona is dispatched by the main scheduler via
  the ``Persona:<name>`` CRON.md tag (recurring, one-shot or LATER — same
  as ``Agent:``). It never starts IPC, never reads CRON.md itself, and is
  never a background worker: it runs when called, writes its narrative,
  and goes quiet.

Dispatch is a scheduler-level decision: the main session never sees a
token of a persona run (only a one-line dispatch/result notice in the TUI).
"""

from __future__ import annotations

import asyncio
import contextlib
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .config import PersonaConfig, get_config, get_config_dir
from .session_lock import SessionBusyError, headless_session_lock

# Exit codes mirror the sub-agent/headless conventions:
# 0 completed, 1 run error, 2 busy (lock contention), 127 unknown persona.
BUSY_EXIT_CODE = 2
NOT_FOUND_EXIT_CODE = 127

# Accepted ``soul`` values that share the main Eva's identity machinery.
MAIN_SOUL_VALUES = ("main", "use main")

# In-process serialization per persona: a cron fire and a later pulse can
# both select the same persona in the same event loop; the second sees the
# lock held and reports busy (the file lock below covers cross-process).
_persona_locks: dict[str, asyncio.Lock] = {}


@dataclass(frozen=True)
class PersonaResult:
    """Outcome of one persona dispatch."""

    name: str
    returncode: int
    narrative: str = ""
    library_entry: str | None = None
    session_id: str | None = None
    notes: list[str] = field(default_factory=list)
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    @property
    def busy(self) -> bool:
        return self.returncode == BUSY_EXIT_CODE


def resolve_persona(name: str) -> PersonaConfig:
    """Return the configured persona, or raise KeyError."""
    personas = get_config().personas
    if name not in personas:
        raise KeyError(name)
    return personas[name]


def persona_sessions_dir(cwd: str, name: str) -> Path:
    """The persona's session shard directory for a workspace.

    A sibling of the workspace's own sessions dir (``<safe-cwd>-persona-<name>``),
    so workspace session discovery (``-c``, the TUI session list) never sees
    persona shards and personas never see workspace sessions. Persona time
    is its own linear timeline.
    """
    from .session import Session

    safe_cwd = cwd.replace("/", "-").replace("\\", "-").strip("-")
    sessions_root = get_config_dir() / "sessions"
    return Session.get_sessions_dir(cwd, sessions_root / f"{safe_cwd}-persona-{name}")


def library_dir(cwd: str, spec_name: str, spec: PersonaConfig) -> Path:
    """Resolve the persona's library root (workspace-relative by default)."""
    raw = spec.library.strip()
    if not raw:
        raw = f"Library/{spec_name}"
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = Path(cwd) / path
    return path


def compose_system_prompt(
    spec: PersonaConfig, cwd: str, base_prompt: str, *, name: str = ""
) -> str:
    """Compose the persona's system prompt: soul (if any) + standing prompt.

    ``base_prompt`` is the main-style system prompt (config content, tool
    guidelines, AGENTS.md/SOUL.md context) when the persona shares the main
    identity; empty when it carries its own soul file. When ``name`` is
    given, a SYSTEM.md ``persona.<name>`` section overrides the config
    ``prompt`` — resolved fresh at every dispatch (live prose, no restart;
    the config value is the fallback).
    """
    prompt = spec.prompt
    if name:
        from .context.system import persona_system_prompt

        prompt = persona_system_prompt(name, spec.prompt, cwd)
    parts: list[str] = []
    soul = spec.soul.strip()
    if base_prompt:
        parts.append(base_prompt)
    if soul and soul.lower() not in MAIN_SOUL_VALUES:
        soul_path = Path(soul).expanduser()
        if not soul_path.is_absolute():
            soul_path = Path(cwd) / soul_path
        parts.append(soul_path.read_text(encoding="utf-8"))
    if prompt.strip():
        parts.append(prompt.strip())
    return "\n\n".join(parts)


def _shares_main_soul(spec: PersonaConfig) -> bool:
    soul = spec.soul.strip()
    return not soul or soul.lower() in MAIN_SOUL_VALUES


def write_library_entry(
    cwd: str, spec_name: str, spec: PersonaConfig, narrative: str, *, when: datetime | None = None
) -> Path:
    """File one reflective narrative into the persona's library.

    Layout: ``<library>/YYYY/MM/DD/<name>-<HH-MM-SS>.md``, with
    ``<library>/LATEST.md`` a symlink to the newest entry — the read path
    for anyone (main self included) catching up on the persona's cadence.
    """
    when = when or datetime.now()
    root = library_dir(cwd, spec_name, spec)
    day_dir = root / f"{when.year:04d}" / f"{when.month:02d}" / f"{when.day:02d}"
    day_dir.mkdir(parents=True, exist_ok=True)
    stamp = when.strftime("%H-%M-%S")
    entry_path = day_dir / f"{spec_name}-{stamp}.md"
    # Same-second dispatches must not overwrite each other's narrative.
    seq = 1
    while entry_path.exists():
        entry_path = day_dir / f"{spec_name}-{stamp}-{seq}.md"
        seq += 1
    header = f"---\npersona: {spec_name}\nwritten: {when.strftime('%Y-%m-%d %H:%M:%S')}\n---\n\n"
    entry_path.write_text(header + narrative.strip() + "\n", encoding="utf-8")

    latest = root / "LATEST.md"
    relative = Path(*entry_path.relative_to(root).parts)
    _replace_symlink(latest, relative)
    return entry_path


def _replace_symlink(link: Path, target: Path) -> None:
    """Point ``link`` at ``target`` (relative), atomically enough for cron use."""
    tmp = link.with_name(link.name + ".tmp")
    with contextlib.suppress(FileNotFoundError):
        tmp.unlink()
    os.symlink(target, tmp)
    os.replace(tmp, link)


def _library_entries(library_root: Path) -> set[Path]:
    """The library's dated entry files (best-effort empty on I/O trouble).

    ``LATEST.md`` and dotfiles (``.runs.log``) never count — only the
    ``*.md`` narratives a run can file or a persona can self-file.
    """
    try:
        return {
            p for p in library_root.rglob("*.md") if p.is_file() and not p.name.startswith(".")
        }
    except OSError:
        return set()


def _flip_latest(library_root: Path, entry: Path) -> bool:
    """Point ``LATEST.md`` at ``entry``; False when the flip cannot land."""
    try:
        relative = Path(*entry.relative_to(library_root).parts)
        _replace_symlink(library_root / "LATEST.md", relative)
        return True
    except (OSError, ValueError):
        return False


def _append_runs_log(library_root: Path, lines: list[str]) -> None:
    """Best-effort audit block — 3am persona failures leave a trace."""
    try:
        library_root.mkdir(parents=True, exist_ok=True)
        with open(library_root / ".runs.log", "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    except OSError:
        pass


async def run_persona(name: str, prompt: str, *, cwd: str | None = None) -> PersonaResult:
    """Run one persona turn in-process and file the narrative into its library.

    Never raises: every failure mode (unknown persona, lock contention,
    provider errors, exceptions) is reported through the returned result so
    a broken persona can never take the dispatching agent down.
    """
    name = name.strip()
    if not prompt or not prompt.strip():
        return PersonaResult(name=name, returncode=1, error="empty prompt")

    try:
        spec = resolve_persona(name)
    except KeyError:
        return PersonaResult(
            name=name,
            returncode=NOT_FOUND_EXIT_CODE,
            error=f"no [personas.{name}] section in config.toml",
        )

    workdir = Path(cwd) if cwd else Path.cwd()
    lock_key = f"{workdir}:{name}"
    lock = _persona_locks.setdefault(lock_key, asyncio.Lock())
    if lock.locked():
        return PersonaResult(name=name, returncode=BUSY_EXIT_CODE, error="persona is running")
    async with lock:
        return await _run_persona_locked(name, spec, prompt.strip(), workdir)


async def _run_persona_locked(
    name: str, spec: PersonaConfig, prompt: str, workdir: Path
) -> PersonaResult:
    from .runtime import ConversationRuntime
    from .tools import resolve_tools_async

    cfg = get_config()
    previous_permission_mode = cfg.permissions.mode
    # In-process runs can't show approval prompts; force auto for this run.
    cfg.permissions.mode = "auto"

    pdir = persona_sessions_dir(str(workdir), name)
    library_root = library_dir(str(workdir), name, spec)
    # The twin guard's baseline: entries on disk before the run.
    # A persona with full tool parity may file its own canonical artifact
    # into this library mid-run; anything new after the run is self-filed.
    library_before = _library_entries(library_root)

    notes: list[str] = []
    try:
        tools, tool_warnings = await resolve_tools_async()
        notes.extend(f"warning: {w}" for w in tool_warnings)

        model = spec.model.strip() or cfg.llm.default_model
        if spec.model.strip():
            model_provider = spec.provider.strip() or None
        else:
            model_provider = spec.provider.strip() or cfg.llm.default_provider
        api_key = spec.api_key.strip() or None
        base_url = spec.base_url.strip() or None
        thinking = spec.thinking_level.strip() or cfg.llm.default_thinking_level

        runtime = ConversationRuntime(
            cwd=str(workdir),
            model=model,
            model_provider=model_provider,
            api_key=api_key,
            base_url=base_url,
            thinking_level=thinking,
            tools=tools,
            openai_compat_auth_mode=cfg.llm.auth.openai_compat,
            anthropic_compat_auth_mode=cfg.llm.auth.anthropic_compat,
            sessions_dir=str(pdir),
            persona=name,
        )

        try:
            init = runtime.initialize(continue_recent=True)
            if init.provider_error:
                return _fail(name, library_root, notes, init.provider_error)
        except (FileNotFoundError, ValueError) as e:
            return _fail(name, library_root, notes, str(e))

        session = runtime.session
        if session is None:
            return _fail(name, library_root, notes, "persona initialization failed")

        # Isolated-self rules: the persona shares the main workspace, so its
        # shard never rotates into the shared current.jsonl. One fixed file
        # for life; compaction trims the window in place.
        session.shard_on_compaction = False

        # Identity: compose fresh every dispatch so config edits (prompt,
        # soul) land at the next dispatch — the same re-parse semantics as
        # CRON.md. Persist to the header so the file reads back truthfully.
        context = runtime.context
        base_prompt = (
            runtime.resolve_system_prompt(None, context=context) if _shares_main_soul(spec) else ""
        )
        system_prompt = compose_system_prompt(spec, str(workdir), base_prompt, name=name)
        if not system_prompt:
            return _fail(
                name, library_root, notes, f"persona {name!r} defines neither soul nor prompt"
            )
        if session.system_prompt != system_prompt:
            session.refresh_system_prompt(system_prompt)
        if runtime.agent is not None:
            runtime.agent._system_prompt = system_prompt

        created_new = len(session.all_entries) == 0
        if created_new:
            notes.append(f"session: {session.id}")

        code = 1
        narrative = ""
        try:
            assert session.session_file is not None  # persist=True guarantees it
            with headless_session_lock(session.session_file.parent, session.id):
                agent = runtime.prepare_for_run()
                if agent is None:
                    return _fail(name, library_root, notes, "persona initialization failed")
                code, narrative, run_notes = await _drain_persona_run(agent, prompt)
                notes.extend(run_notes)
                # Anchor the shard even on failure (the same guarantee
                # headless runs give sub-agents): the next dispatch must
                # resume this session, not re-initialise.
                session.ensure_persisted()
        except SessionBusyError as e:
            return PersonaResult(
                name=name, returncode=BUSY_EXIT_CODE, session_id=session.id, error=str(e)
            )

        library_entry: str | None = None
        if code == 0 and narrative.strip():
            self_filed = _library_entries(library_root) - library_before
            if self_filed:
                # Canonical wins: the persona filed its own
                # reflection during the run — filing the final message
                # again would create a condensed twin minutes later and
                # steal the LATEST.md flip (the night-56/58/59 anomaly).
                # The newest self-filed entry is canonical; LATEST.md goes
                # to it; the auto-filed copy is skipped.
                try:
                    canonical = max(self_filed, key=lambda p: (p.stat().st_mtime, p.name))
                except OSError:
                    canonical = max(self_filed, key=lambda p: p.name)
                if _flip_latest(library_root, canonical):
                    library_entry = str(canonical)
                    notes.append(
                        f"persona self-filed {len(self_filed)} library entry(ies) "
                        f"during the run; canonical wins: {canonical.name} "
                        "(final message not duplicated)"
                    )
                else:
                    # The flip failed — file the narrative as usual so the
                    # run still leaves its artifact (old behaviour).
                    entry_path = write_library_entry(str(workdir), name, spec, narrative)
                    library_entry = str(entry_path)
            else:
                entry_path = write_library_entry(str(workdir), name, spec, narrative)
                library_entry = str(entry_path)
        elif code != 0:
            notes.append(f"run failed (exit {code}); no narrative filed")

        _log_run(library_root, name, code, notes, library_entry)
        return PersonaResult(
            name=name,
            returncode=code,
            narrative=narrative,
            library_entry=library_entry,
            session_id=session.id,
            notes=notes,
        )
    except Exception as e:  # never take the dispatcher down
        return _fail(name, library_root, notes, f"{type(e).__name__}: {e}")
    finally:
        cfg.permissions.mode = previous_permission_mode


async def _drain_persona_run(agent, prompt: str) -> tuple[int, str, list[str]]:
    """Run the persona loop, capturing the final narrative and stderr notes.

    Mirrors the headless renderer: compaction/vision/tool boundaries are
    noted (they prove the persona's context care is live), tool approvals
    are denied (non-interactive), errors surface as notes + exit 1.
    """
    from .core.types import StopReason, TextContent
    from .events import (
        AgentEndEvent,
        CompactionEndEvent,
        CompactionWarningEvent,
        ErrorEvent,
        LoopDetectedEvent,
        ToolApprovalEvent,
        TurnEndEvent,
    )
    from .permissions import ApprovalResponse

    exit_codes = {
        StopReason.STOP: 0,
        StopReason.ERROR: 1,
        StopReason.LENGTH: 3,
        StopReason.LOOP: 4,
    }
    notes: list[str] = []
    final_text = ""
    stop = StopReason.ERROR
    async for event in agent.run(prompt):
        match event:
            case TurnEndEvent(assistant_message=msg) if msg is not None:
                text = "".join(p.text for p in msg.content if isinstance(p, TextContent)).strip()
                if text:
                    final_text = text
            case AgentEndEvent(stop_reason=stop_reason):
                stop = stop_reason
            case ErrorEvent(error=error):
                notes.append(f"error: {error}")
            case CompactionWarningEvent(usage_percent=percent):
                notes.append(f"context: {percent}% of window — pre-compaction warning")
            case CompactionEndEvent(tokens_before=tokens, aborted=aborted, reason=reason):
                if aborted:
                    notes.append(f"compaction aborted ({reason})")
                else:
                    notes.append(f"compaction boundary (~{tokens} tokens archived)")
            case LoopDetectedEvent(stopped=True, tool_name=name_, repetitions=reps):
                notes.append(f"error: loop detected — '{name_}' called {reps}x; agent stopped")
            case ToolApprovalEvent(tool_name=tool_name, future=future) if future is not None:
                future.set_result(ApprovalResponse.DENY)
                notes.append(f"error: {tool_name!r} requires approval, denied")
            case _:
                pass
    return exit_codes.get(stop, 1), final_text, notes


def _fail(name: str, library_root: Path, notes: list[str], error: str) -> PersonaResult:
    merged = [*notes, f"error: {error}"] if error else list(notes)
    _log_run(library_root, name, 1, merged, None)
    return PersonaResult(name=name, returncode=1, notes=merged, error=error)


def _log_run(
    library_root: Path, name: str, code: int, notes: list[str], library_entry: str | None
) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [f"--- {now} rc={code} persona={name}"]
    # append, NOT extend: extend() over a plain string iterates it character
    # by character and shred the line into one char per row (the per-seat
    # corrupt .runs.log writer, first surfaced in the fleet floor reads).
    lines.append(f"narrative: {library_entry}" if library_entry else "narrative: (none)")
    lines.extend(notes)
    _append_runs_log(library_root, lines)
