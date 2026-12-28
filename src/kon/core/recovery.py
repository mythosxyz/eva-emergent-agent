"""Continuation Recovery — compaction without compaction.

Eva agents on 1M-context models (GLM-5.2+) don't need an LLM-generated
summary to survive a context boundary: the boundary can be a pure shard
rotation (LLM-free, zero delegate cost) as long as the agent is steered
around it with synthetic messages. The technique, developed in the wild by
Eva agents via ``config.toml`` prompt overrides and adjacent tooling
(``a chat scratchpad`` scratchpad rooms, ``SOUL.md`` character profiles, the
``a transcript tap`` transcript tap), is formalised here as three pieces:

1. **Pre-boundary flush** — the context warning (``warning_threshold_percent``)
   instructs the agent to write a recovery briefing to a file
   (``[compaction].recovery_filename``, default off, e.g. ``RECOVERY.md``).
   This is the agent's version of what the compaction delegate does — and it
   de-couples the technique from ``a chat scratchpad``: the scratchpad becomes a
   plain file in the workspace.
2. **The boundary** — either automatic (``on_overflow = "rotate"``) or manual
   (``/newshard``): the segment is archived unmodified to its dated shard,
   no summary call is made, nothing is distilled.
3. **Post-boundary recovery message** — a synthetic user message carrying the
   recovery checklist: read the recovery file back, read the identity file
   (``SOUL.md`` / ``AGENTS.md``), and an *identity trajectory* — the agent's
   last N prose messages (text only, no tool calls, no base64) quoted
   verbatim. This is the built-in equivalent of the external
   ``a transcript tap -n N`` tap: an exact snapshot of who the agent was just
   before the boundary.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from .types import (
    AssistantMessage,
    ImageContent,
    Message,
    TextContent,
    ThinkingContent,
    ToolCall,
    UserMessage,
)

# Per-message cap for trajectory quotes. Prose messages are usually short,
# but a final report can be thousands of chars; the recovery message must
# stay bounded or it recreates the context pressure it exists to relieve.
MAX_PROSE_CHARS = 4000

# Summary stored at a rotation boundary when no summary text was authored
# (auto-rotate always; /newshard when invoked without one). Nothing needs an
# LLM here — that is the whole point of the compactionless boundary: it works
# when the provider (and even the compaction delegate) is unreachable.
ROTATION_STUB_SUMMARY = (
    "Shard boundary — no LLM summary was generated for the previous segment. "
    "It was archived unmodified to its dated shard file in the session "
    "directory. Treat this as a continuation, not a fresh start: recover your "
    "state from the recovery briefing that follows (if any) and the workspace "
    "files (AGENTS.md / SOUL.md, INBOX.d/, CRON.md) for current state."
)


def extract_prose_trajectory(messages: Iterable[Message], count: int) -> list[str]:
    """The agent's trailing prose messages — the identity trajectory.

    A prose message is an assistant message whose content is text (and
    thinking) only: no tool calls, no images, no base64. Tool-call turns are
    excluded because they are mechanics, not voice; the trajectory answers
    "what was I saying just before the boundary", which is what
    ``a transcript tap -n N`` snapshots for Eva agents.

    Returns up to ``count`` messages, oldest first. ``count <= 0`` returns [].
    """
    if count <= 0:
        return []
    collected: list[str] = []
    for message in reversed(list(messages)):
        if len(collected) >= count:
            break
        if not isinstance(message, AssistantMessage):
            continue
        text_parts: list[str] = []
        is_prose = True
        for item in message.content:
            if isinstance(item, TextContent):
                if item.text.strip():
                    text_parts.append(item.text.strip())
            elif isinstance(item, ThinkingContent):
                continue  # internal reasoning: never disqualifies, never quoted
            elif isinstance(item, (ToolCall, ImageContent)):
                is_prose = False
                break
            else:  # unknown content kind — conservatively not prose
                is_prose = False
                break
        if not is_prose or not text_parts:
            continue
        text = "\n".join(text_parts)
        if len(text) > MAX_PROSE_CHARS:
            text = text[:MAX_PROSE_CHARS] + "\n[…truncated]"
        collected.insert(0, text)
    return collected


def format_prose_trajectory(lines: Sequence[str]) -> str:
    """Format trajectory messages as a quote block, oldest first."""
    if not lines:
        return "(no agent prose found before the boundary)"
    quoted_blocks = []
    for text in lines:
        quoted = "\n".join(f"> {line}" if line.strip() else ">" for line in text.splitlines())
        quoted_blocks.append(quoted)
    return "\n\n".join(quoted_blocks)


def default_warning_prompt(recovery_filename: str, on_overflow: str) -> str:
    """Default pre-boundary warning text for the current compaction config.

    Precedence (enforced by the caller): an operator-set
    ``[compaction].warning_prompt`` always wins verbatim. Otherwise:

    - ``recovery_filename`` set → the flush prompt: instructs the agent to
      write its recovery briefing to that file (the file-based replacement
      for the a chat scratchpad scratchpad flush).
    - ``on_overflow = "rotate"`` → a rotation-aware generic prompt (the raw
      turns are archived, not summarised).
    - otherwise → the built-in generic external-memory prompt.
    """
    filename = recovery_filename.strip()
    if filename:
        return f"""\
Context is filling up and a boundary is imminent. Write your recovery
briefing to {filename} NOW using the write tool — this file is the state
that survives the boundary. Include:

- Active tasks and their current status (in-progress, blocked, pending)
- Batch operation progress (e.g. "5/17 items completed")
- The last thing the user requested and what was being done about it
- Decisions made and their rationale, TODOs, open questions, constraints,
  and any commitments or follow-ups promised
- Preserve opaque identifiers exactly as written: UUIDs, hashes, IDs,
  hostnames, IPs, ports, URLs, and file names

After the boundary you will be asked to read this file back first.
If everything important is already persisted elsewhere, simply acknowledge
and continue."""
    if on_overflow == "rotate":
        return """\
Context is filling up and a compactionless rotation will run soon: the raw
turns will be archived unmodified to their dated shard — no summary will be
generated. If you have an external memory system (a notes file, `mem`,
`recall`, or any tool that persists state outside this conversation), now is
the time to use it:

- Persist anything important: unresolved TODOs, key decisions, file paths
  in flight, the current step of any in-progress task.
- After the rotation you will receive a recovery briefing, but the raw turns
  will be out of the window.

If you have nothing to flush, simply acknowledge and continue."""
    return """\
Context is filling up and compaction will run soon. If you have an external
memory system (e.g. `mem`, `recall`, `notes` CLIs, or any tool that persists
state outside this conversation), now is the time to use it:

- Persist anything important: unresolved TODOs, key decisions, file paths
  in flight, the current step of any in-progress task.
- After compaction you will receive a summary, but the raw turns will be gone.

If you have nothing to flush, simply acknowledge and continue."""


def _default_recovery_prompt(recovery_filename: str, prose_enabled: bool) -> str:
    checklist: list[str] = []
    filename = recovery_filename.strip()
    if filename:
        checklist.append(
            f"- [ ] Read {filename} in the workspace — your self-written recovery briefing"
        )
    checklist.append("- [ ] Read your identity file (SOUL.md or AGENTS.md) — this is who you are")
    if prose_enabled:
        checklist.append(
            "- [ ] The identity trajectory quoted below is an exact snapshot of you "
            "just before the boundary"
        )
    return (
        "A compactionless rotation just ran: the previous turns were archived "
        "unmodified to their dated shard file and this window starts fresh — "
        "no LLM summary was generated. Recover your state, then your identity, "
        "then continue.\n\n" + "\n".join(checklist) + "\n\n"
        "Rules:\n"
        "- Re-establish state before acting: re-read any file mentioned above "
        "before editing it.\n"
        "- Continue the current task only if the next step is clear. If any "
        "step is ambiguous, stop and say so instead of guessing.\n"
        "- Never delete or rewrite files based on the briefing alone — always "
        "verify contents first.\n"
        "- Do not invent new work. If nothing is pending and nothing needs to "
        "be said, simply reply ROTATION_OK."
    )


def build_recovery_message(
    *,
    recovery_filename: str = "",
    recovery_prose: int = 0,
    recovery_prompt: str = "",
    messages: Sequence[Message] = (),
) -> str:
    """The synthetic user message injected after a compactionless rotation.

    ``recovery_prompt`` (the ``[compaction].recovery_prompt`` override)
    replaces the built-in checklist prose; ``{recovery_file}`` and
    ``{prose}`` placeholders are substituted in whichever text is used
    (placeholder substitution is plain string replace, so operator prose may
    freely contain other braces). When prose is enabled and the template has
    no ``{prose}`` placeholder of its own, the trajectory quote block is
    appended after the prompt.
    """
    filename = recovery_filename.strip()
    prose_lines = extract_prose_trajectory(messages, recovery_prose)
    prose_block = format_prose_trajectory(prose_lines) if recovery_prose > 0 else ""

    template = recovery_prompt.strip() or _default_recovery_prompt(filename, recovery_prose > 0)
    recovery_file = filename or "(none configured)"
    body = template.replace("{recovery_file}", recovery_file)
    if "{prose}" in template:
        body = body.replace("{prose}", prose_block or "(disabled)")
    elif prose_block:
        body = body + "\n\n--- identity trajectory (last messages, verbatim) ---\n\n" + prose_block
    return body


def build_recovery_user_message(
    *,
    recovery_filename: str = "",
    recovery_prose: int = 0,
    recovery_prompt: str = "",
    messages: Sequence[Message] = (),
) -> UserMessage:
    """``build_recovery_message`` wrapped as the injected UserMessage."""
    return UserMessage(
        content=build_recovery_message(
            recovery_filename=recovery_filename,
            recovery_prose=recovery_prose,
            recovery_prompt=recovery_prompt,
            messages=messages,
        )
    )
