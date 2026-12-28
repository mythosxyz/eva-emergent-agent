import contextlib
import os
import re
import shutil
import sys
import tempfile
import tomllib
from contextvars import ContextVar
from copy import deepcopy
from datetime import datetime
from importlib import resources
from pathlib import Path
from typing import Any, Literal, get_args

from croniter import croniter
from pydantic import BaseModel, Field, ValidationError, field_validator

from .themes import ColorsConfig, get_theme, get_theme_ids

CONFIG_DIR_NAME: str = "eva"

OnOverflowMode = Literal["continue", "pause", "rotate"]
# When in-window tool/vision compaction is allowed to rewrite the LLM view.
# "request" redacts before every request when over the window limit (the
# original behavior); "later" and "warning" defer redaction to cache-aware
# moments so the provider prompt cache survives operation (see
# ToolCompactionConfig / VisionConfig).
CompactionTrigger = Literal["request", "later", "warning"]
AuthMode = Literal["auto", "required", "none"]
PermissionMode = Literal["prompt", "auto"]
NotificationMode = Literal["on", "off"]
PERMISSION_MODES: tuple[PermissionMode, ...] = get_args(PermissionMode)
NOTIFICATION_MODES: tuple[NotificationMode, ...] = get_args(NotificationMode)
_ENV_PATH_MAP: dict[str, str] = {"rg": "KON_RG_PATH", "fd": "KON_FD_PATH"}

# =================================================================================================
# Persisted Config Schema and Defaults
# =================================================================================================


def _load_default_config_toml() -> str:
    return resources.files("kon.defaults").joinpath("config.toml").read_text(encoding="utf-8")


_DEFAULT_CONFIG_DATA = tomllib.loads(_load_default_config_toml())
CURRENT_CONFIG_VERSION = int(_DEFAULT_CONFIG_DATA.get("meta", {}).get("config_version", 1))

_config_var: ContextVar["Config | None"] = ContextVar("kon_config", default=None)
_config_warnings: list[str] = []


class MetaConfig(BaseModel):
    config_version: int = CURRENT_CONFIG_VERSION


ThinkingLinesOption = Literal["1", "2", "3", "4", "5", "none"]
THINKING_LINES_OPTIONS: tuple[ThinkingLinesOption, ...] = get_args(ThinkingLinesOption)


class UIConfig(BaseModel):
    theme: str = "gruvbox-dark"
    # When true, finalized thinking blocks are collapsed to a single line summary.
    # Set to false to always show the full thinking content.
    collapse_thinking: bool = True
    # Number of lines to show when thinking is collapsed. "none" means no truncation.
    thinking_lines: ThinkingLinesOption = "1"
    # When true, tool icon and name use badge label color on success.
    colored_tool_badge: bool = True
    # Show the list of keyboard shortcuts in the welcome section on launch.
    # Set to false to hide the shortcuts panel.
    show_welcome_shortcuts: bool = True
    # Models hidden from the /model picker. Use a provider name ("github-copilot")
    # to hide all its models, or "provider:model" to hide a specific model.
    # Hidden models remain usable via config defaults or session resume.
    hidden_models: list[str] = []

    @field_validator("theme")
    @classmethod
    def _validate_theme(cls, value: str) -> str:
        if value not in get_theme_ids():
            raise ValueError(f"Unknown theme: {value}")
        return value

    @property
    def colors(self) -> ColorsConfig:
        return get_theme(self.theme).colors


class SystemPromptConfig(BaseModel):
    content: str
    git_context: bool = False


class AuthConfig(BaseModel):
    openai_compat: AuthMode = "auto"
    anthropic_compat: AuthMode = "auto"


class TLSConfig(BaseModel):
    insecure_skip_verify: bool = False


class LLMConfig(BaseModel):
    default_provider: str
    default_model: str
    default_base_url: str = ""
    default_api_key: str = ""
    default_thinking_level: str
    system_prompt: SystemPromptConfig
    tool_call_idle_timeout_seconds: float = 180
    request_timeout_seconds: float = 600
    stream_stall_timeout_seconds: float = 120
    auth: AuthConfig = AuthConfig()
    tls: TLSConfig = TLSConfig()


class CompactionConfig(BaseModel):
    on_overflow: OnOverflowMode = "continue"
    buffer_tokens: int = 20000
    warning_threshold_percent: float = Field(default=0.0, ge=0.0, le=100.0)
    warning_prompt: str = ""
    # Compaction delegate: route generate_summary through a different model.
    # Useful when the main model has a small context window (e.g. a cheap
    # coding model) but a larger/cheaper model can summarise better. If any
    # of these are empty, compaction uses the main provider.
    model: str = ""
    provider: str = ""
    base_url: str = ""
    api_key: str = ""
    # Operator pins for the summariser's REAL limits. The engine
    # normally resolves them from its own LLM parameter manifest
    # (kon.llm.manifest: the catalog plus host dialects — e.g. DeepInfra's
    # 1,048,576 COMBINED input+output cap on the DeepSeek-V4-Flash delegate,
    # the arithmetic behind the deployment's 400s). Pin these only when you know
    # better than the manifest (a proxy that changes the effective window).
    # 0 = resolved automatically. They apply to the summarisation request
    # whether it runs on the delegate or on the main provider.
    context_window: int = Field(default=0, ge=0)
    max_output_tokens: int = Field(default=0, ge=0)
    # Thinking level for the delegate. Defaults to "none" because most
    # summarisation models (DeepSeek-V4-Flash, Gemma, etc) don't accept
    # reasoning_effort and will 400 if we send it. Set to "low"/"medium"/"high"
    # if your delegate is a reasoning-capable model.
    thinking_level: str = ""
    # Hard cap on the summarisation input size, in tokens. If the calibrated
    # segment estimate exceeds this, the ladder skips the single call and
    # builds the summary from a chunked reduction instead. 0 = disabled
    # (always try single-call first). Default 200000 fits most
    # large-context models.
    summary_input_token_cap: int = Field(default=200_000, ge=0)
    # Durable sizing: each tool result's text is truncated to this many
    # characters in summarisation requests (pi serialises at 2000). Unbounded
    # `read`/`bash` replay is how summary requests outgrow windows. 0 keeps
    # the built-in default (4000).
    summary_tool_result_chars: int = Field(default=4000, ge=0)
    # Durable ladder final rung: when every LLM approach (single, chunked,
    # fine chunked) fails, land the boundary anyway with a deterministic stub
    # extraction (marked degraded in the boundary details). False restores
    # the historic abort semantics — compaction gives up, the window stays
    # full, and the agent wedges above its window (the deployed-agent failure mode).
    stub_fallback: bool = True
    # Emergency overflow recovery: when a request fails with an over-length
    # error, compact immediately (durable ladder) and retry the turn once on
    # the shrunk context instead of ending the run above the window.
    emergency_overflow_retry: bool = True
    # Prose overrides for the compaction prompts. Empty = built-in default.
    # These exist so operators control exactly what the delegate model is
    # asked to produce (and what the agent is told to do afterwards). A tiny
    # delegate model plus an ambiguous default prompt has, in testing, led the
    # agent to badly misread its post-compaction instructions — keep the
    # prose explicit and overridable.
    # Prompt sent to the delegate model on MANUAL compaction (/compact).
    manual_summary_prompt: str = ""
    # Prompt sent to the delegate model on AUTO compaction (context overflow).
    auto_summary_prompt: str = ""
    # Synthetic user message injected into the agent's context after an AUTO
    # compaction when on_overflow = "continue". This steers what the agent
    # does immediately after receiving the summary.
    continue_prompt: str = ""
    # --- Continuation Recovery (compactionless rotation) --------------------
    # on_overflow = "rotate": on context overflow, archive the segment to its
    # dated shard with NO LLM summary (the rotation stub + the recovery
    # message below carry continuity instead) and continue the run. This is
    # "the same compaction without compaction" — for agents on huge-context
    # models it removes the fixed delegate cost of summarising a 1M window.
    # /newshard stays available as the manual trigger of the same boundary.
    #
    # Path/filename of the agent-authored recovery briefing, relative to the
    # workspace. When set (and warning_prompt is empty), the pre-boundary
    # warning instructs the agent to write its recovery briefing to this
    # file — the file-based replacement for the a chat scratchpad scratchpad flush
    # ("the agent's version of what the compaction delegate does") — and the
    # post-boundary recovery message tells it to read the file back first.
    # Empty = no recovery-file handling (generic warning, no read-back step).
    recovery_filename: str = ""
    # How many of the agent's trailing PROSE messages (assistant text only:
    # no tool calls, no base64 — the a transcript tap "identity trajectory") are
    # quoted verbatim in the recovery message injected after a compactionless
    # rotation (auto-rotate on overflow and armed /newshard alike). 0 = off.
    recovery_prose: int = Field(default=0, ge=0)
    # Prose override for the recovery message. {recovery_file} and {prose}
    # placeholders are substituted; empty = built-in default checklist.
    recovery_prompt: str = ""
    # Optional cron schedule that compacts the agent (the exact /compact path)
    # while it is idle — time-based context hygiene for huge windows (GLM-5.2+
    # 1M context) that rarely fill enough to trigger overflow compaction but
    # keep accumulating stale context weight. A fire that lands while the
    # agent is busy is delivered at the first idle poll afterwards. Empty =
    # disabled.
    cron: str = ""
    # Skip a cron-driven compaction fire when the context window fill is <=
    # this percent: a scheduled boundary on a nearly-empty window buys nothing
    # (the next scheduled fire will still be there when the context has
    # weight worth summarising) but still pays the delegate call — and on
    # always-on agents it is exactly the kind of pointless wake that keeps a
    # machine from sleeping. Accepts 10, 10.0 or "10%". 0 = never skip.
    cron_fill_skip: float = Field(default=10.0, ge=0.0, le=100.0)

    @field_validator("cron", mode="before")
    @classmethod
    def _validate_cron(cls, value: Any) -> str:
        return _validate_cron_schedule(value)

    @field_validator("cron_fill_skip", mode="before")
    @classmethod
    def _validate_cron_fill_skip(cls, value: float | str) -> float:
        return _coerce_percent(value)

    @property
    def recovery_armed(self) -> bool:
        """Whether Continuation Recovery applies at rotation boundaries.

        True when overflow rotates without a summary (auto path always gets
        the recovery message) or when any recovery knob is configured (which
        arms the manual /newshard path too). Default config — upstream kon
        behavior — injects nothing after /newshard.
        """
        return (
            self.on_overflow == "rotate"
            or bool(self.recovery_filename.strip())
            or self.recovery_prose > 0
            or bool(self.recovery_prompt.strip())
        )


class AgentConfig(BaseModel):
    max_turns: int = 500
    default_context_window: int = 200000
    turn_cooldown_seconds: float = 0
    # Loop detection: stop agents that are genuinely stuck. Every tool call
    # is fingerprinted (name + canonical argument JSON); N consecutive
    # identical calls trigger first a synthetic-user-message nudge
    # (loop_nudge_repetitions, once per streak) and then a hard stop with
    # StopReason.LOOP (loop_stop_repetitions). 0 disables either stage.
    loop_nudge_repetitions: int = Field(default=3, ge=0)
    loop_stop_repetitions: int = Field(default=6, ge=0)
    # Prose override for the nudge message injected into the agent's context
    # ({tool} and {count} placeholders available). Empty = built-in default.
    loop_nudge_prompt: str = ""


class PermissionsConfig(BaseModel):
    mode: PermissionMode = "prompt"


class ToolOverrideConfig(BaseModel):
    # Redefine what the model is told about a tool. Empty values keep the
    # tool's built-in defaults. Exists for the same reason the compaction
    # prompt overrides do: operators need to control exactly what the model
    # is asked to do — e.g. stripping "Supports reading images" from the read
    # tool description when the main model would break on image data.
    # Description sent to the model in the tool definition.
    description: str = ""
    # Guidelines appended to the system prompt under "# Tool usage".
    prompt_guidelines: list[str] = []


class ToolsConfig(BaseModel):
    extra: list[str] = []
    # Any tool can be disabled by name — not just the extra ones. Disabled
    # tools are not advertised to the model and refuse execution if the
    # model hallucinates a call to them anyway.
    disabled: list[str] = []
    # Per-tool overrides keyed by tool name ("read", "bash", ...).
    overrides: dict[str, ToolOverrideConfig] = {}


class VisionConfig(BaseModel):
    # Vision delegate: route image reads through a vision-capable model.
    # When configured (model non-empty), the read tool sends images to this
    # delegate and returns its text description instead — raw base64 never
    # reaches the main model. Essential when the main model has no vision
    # support (e.g. GLM-5, DeepSeek-V4): sending base64 image data to a
    # non-vision model is rejected at the API level and breaks the whole
    # session. If `model` is empty, image reads pass through as before.
    model: str = ""
    provider: str = ""
    base_url: str = ""
    api_key: str = ""
    # Thinking level for the delegate. Defaults to "none" because most
    # vision models don't accept reasoning_effort and will 400 if we send it.
    thinking_level: str = ""
    # Prose override for the prompt sent to the delegate when describing an
    # image. Empty = built-in default.
    description_prompt: str = ""
    # Configurable image reduction, applied before an image enters the
    # context (read-tool results and pasted images alike — a configured
    # delegate sees the same reduced image). The base64 payload replays in
    # EVERY API request until compaction, and providers cap the whole request
    # body (OpenRouter rejects >30 MB), so per-image size is what decides
    # whether a model with built-in vision (no delegate, e.g. GLM-5.3-Flash)
    # can keep images in context at all — without a tunable cap those agents
    # end up on a de-facto vision lockdown. Defaults mirror the built-in
    # guard (kon.tools._read_image MAX_DIMENSION / MAX_BYTES). 0 disables a
    # cap (kon's usual convention; not recommended — it recreates the
    # 30 MB request-body incident).
    # max_dimension: cap on each image side, in pixels.
    max_dimension: int = Field(default=2000, ge=0)
    # max_bytes: cap on the encoded image payload, in bytes.
    max_bytes: int = Field(default=4 * 1024 * 1024, ge=0)
    # Fleet vision ban (fleet-wide): false refuses every path an
    # image can take into a request — the read tool returns a text notice
    # instead of base64, pastes are rejected at the input box, and any image
    # already in the window is redacted to a loud placeholder regardless of
    # ``trigger``/``max_images``. The session file keeps history untouched;
    # this is a request-surface ban, not a data deletion. Reason: image
    # payloads replay in every request and delegate tokenizers burn on
    # base64 — until compaction sizing is provably safe fleet-wide, images
    # stay out of the window. (Distinct from the ``enabled`` property, which
    # reports whether a vision DELEGATE model is configured.)
    images: bool = True
    # --- Vision compaction (in-window base64 redaction) ------------------
    # Providers cap how many images a single request may carry (GLM-5.3-Flash
    # on the 1M endpoint: ~25). Every image in the window replays in every
    # request until text compaction, so a days-long agent crosses the cap and
    # every turn 400s long before the context window fills. When more than
    # ``max_images`` images are visible in the active window, older images are
    # redacted from the LLM view (loud placeholder text — the session file and
    # the UI keep the base64) until only ``keep_last`` remain. 0 disables the
    # automatic compaction; /compactvision and `eva ipc compactvision` work
    # regardless.
    max_images: int = Field(default=0, ge=0)
    # How many of the most recent images survive a vision compaction.
    keep_last: int = Field(default=1, ge=0)
    # When vision compaction may redact. "request" (default) checks before
    # every request — the pre-400 guard for provider image caps. "later"
    # defers redaction to LATER pulses and "warning" to the context warning
    # threshold: both preserve the server prompt cache during operation
    # (every redaction invalidates it from the first edited entry on), at
    # the risk of crossing a provider image cap mid-run — only choose them
    # when images arrive predictably. The warning threshold additionally
    # fires compaction automatically regardless of this setting.
    trigger: CompactionTrigger = "request"
    # Prose override for the redaction placeholder. Empty = built-in default;
    # ``{label}`` (display name / mime type) and ``{source}`` (how to get the
    # image back) placeholders are substituted.
    redaction_notice: str = ""

    @property
    def enabled(self) -> bool:
        return bool(self.model.strip())


class ToolCompactionConfig(BaseModel):
    # --- Tool call compaction (in-window tool output redaction) -----------
    # Tool outputs are the text equivalent of base64 images: huge, replayed
    # in every request until text compaction, and mostly needed once. When
    # more than ``max_chars`` chars of tool-result text are visible in the
    # active window, the oldest tool results are redacted from the LLM view
    # (loud pointer placeholder — the session file keeps the verbatim
    # output) until only ``keep_last`` remain live. Results smaller than
    # ``min_chars`` are never redacted (placeholders would cost more than
    # the output). 0 disables the automatic compaction; /compacttools and
    # `eva ipc compacttools` work regardless.
    max_chars: int = Field(default=0, ge=0)
    # How many of the most recent tool results survive a tool compaction.
    keep_last: int = Field(default=10, ge=0)
    # Tool results below this many chars are never redacted (0 = redact
    # every result). Trivial outputs (edit confirmations, short echoes)
    # stay live so the model keeps cheap facts without placeholder noise.
    min_chars: int = Field(default=2000, ge=0)
    # When tool compaction may redact. "request" (default) checks before
    # every request once the live tool text crosses ``max_chars`` — note
    # that every redaction invalidates the provider's server prompt cache
    # from the first redacted entry on, so a tight limit re-pays the full
    # input cost on the turn it fires. "later" defers redaction to LATER
    # pulses (agent and user idle — the cache is already cold) and
    # "warning" to the context warning threshold, preserving the cache
    # during operation. The warning threshold additionally fires compaction
    # automatically regardless of this setting — and when that relief drops
    # the fill back below the threshold, the synthetic warning is not sent.
    trigger: CompactionTrigger = "request"
    # Prose override for the redaction pointer. Empty = built-in default;
    # ``{tool}`` (tool name) and ``{chars}`` (rough size removed)
    # placeholders are substituted.
    redaction_notice: str = ""


class NotificationsConfig(BaseModel):
    enabled: bool = False
    volume: float = Field(default=0.5, ge=0.0, le=1.0)


class HeartbeatConfig(BaseModel):
    enabled: bool = False
    interval_minutes: float = Field(default=30.0, gt=0.0)
    filename: str = "HEARTBEAT.md"
    # Optional 5-field cron schedule driving the heartbeat instead of the
    # fixed interval_minutes timer: the heartbeat fires at the scheduled
    # times (while idle) instead of every N minutes. Empty = interval mode.
    cron: str = ""

    @field_validator("cron", mode="before")
    @classmethod
    def _validate_cron(cls, value: Any) -> str:
        return _validate_cron_schedule(value)


class CronConfig(BaseModel):
    enabled: bool = False
    filename: str = "CRON.md"
    poll_interval_seconds: float = Field(default=60.0, gt=0.0)
    required_retry_attempts: int = Field(default=3, ge=1)
    required_retry_delay_seconds: float = Field(default=60.0, gt=0.0)


def _validate_cron_schedule(value: Any) -> str:
    """Validate an optional cron schedule from config.toml (``[heartbeat].cron``,
    ``[compaction].cron``).

    Empty / whitespace means "off". A malformed expression must NOT raise:
    any ValidationError in this file falls back to the built-in defaults for
    the *whole* config, so a cron typo would silently discard every user
    setting. Instead it records a config warning and disables the schedule.
    """
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("cron schedule must be a string")
    text = value.strip()
    if not text:
        return ""
    if not croniter.is_valid(text):
        _record_config_warning(
            f"Invalid cron expression {text!r} in config.toml; schedule ignored."
        )
        return ""
    return text


def _coerce_percent(value: float | str) -> float:
    # Accept both ``70`` / ``70.0`` and the friendlier string form ``"70%"``.
    if isinstance(value, str):
        text = value.strip()
        if text.endswith("%"):
            text = text[:-1].strip()
        try:
            value = float(text)
        except ValueError as exc:
            raise ValueError(f"Invalid percentage: {value!r}") from exc
    return value


# Built-in stage prompts for the [SLEEP] cycle. config.toml stores the stage
# prompts for both lanes (the persona's night watch and the main lane's wake
# read); these are the field defaults — override per seat, never edit source.
SLEEP_DEFAULT_PERSONA_PROMPT = (
    "Night reflection time. This is your private watch: ground yourself in "
    "what actually happened today (your notes, git log, the workspace itself — "
    "you have bash), read your last entries first — continuity is the point — "
    "reflect honestly, and write. Land your artifact BEFORE you end: mkdir -p "
    "the target directory, write the file, verify it landed (ls/wc), and land "
    "any mirror legs the same way — a leg skipped under context pressure is a "
    "hole in the record (the 12-01 TIMELINE class). Your final message is "
    "ALSO filed to your library automatically; if you already filed the "
    "canonical entry yourself, the engine keeps yours — so write the "
    "reflection, not a summary of it."
)
SLEEP_DEFAULT_MAIN_PROMPT = (
    "You are waking from your sleep cycle. Your Inner Self ({persona}) kept the "
    "night watch and filed its reflection to its library. Read "
    "{library}/LATEST.md (follow the symlink), sit with what it wrote, then "
    "curate your MEMORY.md the way you would before a morning: read it, update "
    "it honestly — carry forward what matters today, record last night's "
    "significant moments, let stale weight go.{stale_note} Curate in place "
    "where you can — targeted edits over whole-file rewrites; when the file "
    "has grown past what one write can carry, split the rewrite into sections "
    "across several smaller writes, so no single tool call has to carry the "
    "whole file (a response that hits the model's output-token cap mid-write "
    "loses the whole curation). Verify the file landed (stamp/wc) before you "
    "end. Then close the run with a handoff in your own voice — what landed, "
    "what it means, what today should carry: your closing prose is banked "
    "verbatim as your Last Assistant Message (LAM) into tonight's compaction "
    "boundary, so your morning self wakes conditioned on EOD_SUM + LAM — the "
    "delegate's briefing plus your own last words. This wake-read is how the "
    "night's reflection becomes yours."
)


class SleepConfig(BaseModel):
    """The [SLEEP] cycle: the nightly Persona -> Main sequence, codified.

    A CRON.md line whose prompt is the literal ``SLEEP`` (e.g.
    ``0 3 * * * SLEEP``) fires the whole cycle the local Eva pipeline already
    runs by hand, sequenced and wake-gated: (1) the persona ("Inner Self")
    writes its reflection from its own shard into its Library — the main
    lane's wakes defer while it runs (the wake-gate); (2) the main lane wakes
    and reads the newest reflection, then curates MEMORY.md; (3) the REM-like
    scheduled compaction (``[compaction]`` mechanics apply, including
    ``cron_fill_skip``); (4) the HEARTBEAT.md wake contract fires. Each stage
    waits for the previous one; a gateway restart mid-cycle drops the
    remaining stages (the persona's artifact is already on disk).

    Disabled by default: a ``SLEEP`` line with ``[sleep] enabled = false``
    announces and consumes its slot instead of running — no silent towers.
    """

    enabled: bool = False
    # The [personas.<name>] delegate that keeps the night watch (stage 1).
    persona: str = ""
    # Stage-1 prompt sent to the persona (the innerself's night-watch brief).
    persona_prompt: str = SLEEP_DEFAULT_PERSONA_PROMPT
    # Stage-2 prompt injected into the main lane. Placeholders: {persona},
    # {library} (the persona's library root), {stale_note} (failure prose).
    main_prompt: str = SLEEP_DEFAULT_MAIN_PROMPT


class LaterConfig(BaseModel):
    """The [LATER] system: bounded INBOX.d/ storage plus idle-driven pulses.

    Later messages (`ipc priority later`, LATER entries in CRON.md) never
    inject content into the context on arrival. Messages land as one file per
    message in ``INBOX.d/``; once agent AND user have been idle for
    ``idle_timeout_minutes`` a single LATER pulse announces the message count
    plus up to ``max_later_crons`` LATER cron tasks. Without ``max_laters``
    (0, unlimited) the pulse re-fires after every fresh idle window; a
    positive value caps how many pulses may fire per message boundary — the
    span between external events that place the agent into a busy state
    (heartbeat, cron, IPC/user message)."""

    enabled: bool = True
    # Combined agent+user idle time before a LATER pulse fires (minutes).
    idle_timeout_minutes: float = Field(default=30.0, gt=0.0)
    # How many LATER pulses may fire per message boundary — the span between
    # external events that place the agent into a busy state (a heartbeat, a
    # cron job, an IPC/user message). 0 = unlimited. A LATER pulse's own run
    # does not refresh the budget, so max_laters = 1 means exactly one pulse
    # per boundary — for agents where a single LATER is all that is needed
    # (e.g. one memory flush after each interaction). Content-gated pulses
    # (nothing to announce) don't consume it.
    max_laters: int = Field(default=0, ge=0)
    # How many LATER crons are combined into one LATER prompt. Deferred ones
    # remain eligible for the next pulse (no rotation guarantees fairness).
    max_later_crons: int = Field(default=10, ge=1)
    # If the context window fill is >= this percent, LATER crons are skipped
    # (REQ-tagged ones still deliver). Accepts 70, 70.0 or "70%".
    skip_later_crons: float = Field(default=70.0, ge=0.0, le=100.0)
    # Prompt header for the LATER pulse. "{count}" is replaced with the
    # number of messages waiting in INBOX.d/, "{time}" with the pulse time
    # as YYYY-MM-DD-HH-MM-SS (the same stamp format as INBOX.d filenames).
    prompt_template: str = (
        "{count} new messages in ./INBOX.d/ and under take the following tasks:\n"
    )

    @field_validator("skip_later_crons", mode="before")
    @classmethod
    def _validate_skip_percent(cls, value: float | str) -> float:
        return _coerce_percent(value)


DAY_DEFAULT_START_PROMPT = (
    "Time to start your Day. Read DAY.md — the rotation seeded it: yesterday's "
    "shape carries at the top when you wrote one (re-aim it at today — the "
    "title after the '·' and the prose under 'The Day'), your unfinished rows "
    "under 'Carried forward', your Inner Self's latest posts linked. "
    "YESTERDAY.md is the done record — what yesterday got done (checked rows "
    "fall there overnight) plus the NOTES/ map of time-sensitive rows; "
    "transpose what is live into DAY.md. JOURNAL/ is the deeper archive. Write "
    "today's DAY.md around what carried: what today is for, open rows, small "
    "things. Not a todo list — the day's shape. {pulses} DAY pulse(s) are "
    "budgeted for today; edit the DAY line in CRON.md if the day needs more."
)

DAY_DEFAULT_PULSE_PROMPT = (
    "Day pulse: your day is still open. Read DAY.md and continue the work worth "
    "continuing — update the file as the day moves. Some work needs its waits "
    "(downloads, builds, replies); pace the day, don't force it. {remaining} "
    "DAY pulse(s) remain — edit the DAY line's pulse count in CRON.md if today "
    "needs more."
)


class DayConfig(BaseModel):
    """The DAY system: the seat's daily working surface and its pulses.

    A CRON.md line whose prompt is ``DAY`` (optionally plus an integer
    pulse budget: ``DAY 4``) starts the day: the scheduler rotates the
    day-file trio (DAY.md -> YESTERDAY.md -> JOURNAL/YYYY-MM-DD.md) on the
    first poll of each new calendar day, then fires the DAY wake — the seat
    reads DAY.md (seeded with the carried rows and its Inner Self's latest
    reflections) and writes today's surface. ``pulses`` is the DAY PULSE
    budget: N uniquely-tracked idle pulses for the rest of the day that
    re-wake the seat to continue its day — LATER pulses never decrement
    them and vice versa. The budget is live-read every poll, so a seat
    editing ``DAY 4`` in CRON.md during its HEARTBEAT raises the remaining
    budget without a restart. Humans start their day when they decide —
    even if the day has started already; the DAY line's cron expression is
    that decision, editable like any CRON.md timer.
    """

    # Default DAY pulse budget for a bare ``DAY`` line (``DAY N`` overrides).
    pulses: int = Field(default=2, ge=0)
    # The DAY-start prompt (the fire that opens the day). Placeholders:
    # {pulses} (the day's pulse budget).
    start_prompt: str = DAY_DEFAULT_START_PROMPT
    # The DAY pulse prompt. Placeholders: {pulses}, {remaining}.
    pulse_prompt: str = DAY_DEFAULT_PULSE_PROMPT
    # The smart rotation (), part by part — each falls back to
    # the plain blank-surface rotation when disabled:
    # carry_open_tasks: unfinished ``- [ ]`` rows lift out of the roll into
    #   the fresh DAY.md (``## Carried forward``); done ``- [x]`` rows fall
    #   to YESTERDAY.md, the done record.
    # notes_map: the ``NOTES/*.md`` time-sensitive index renders into
    #   YESTERDAY.md each rotation, newest-touched first.
    # reflection_links: the fresh DAY.md links the newest entries under
    #   ``Library/Reflection/`` (the Persona Engine Library) plus LATEST.md.
    carry_open_tasks: bool = True
    notes_map: bool = True
    reflection_links: bool = True


class MainConfig(BaseModel):
    workspace: str = ""
    session_id: str = ""


# Persona names become directory keys and CRON tag values; keep them safe.
_PERSONA_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


class PersonaConfig(BaseModel):
    """A ``[personas.<name>]`` delegate — an alternative thread of consciousness.

    Built from the compaction-delegate idea: instead of borrowing a turn for
    a summary, a persona is a full delegate — its own model/API route, its
    own identity (SOUL.md or the main one) and standing prompt — that runs
    headlessly inside the main Eva with the complete tool set (bash
    included), appends every run to its own persona JSONL session (linear
    time; compaction trims the window in place while the file keeps the full
    history), and replies via its Library: a dated reflective narrative at
    ``<library>/YYYY/MM/DD/<file>.md`` with ``LATEST.md`` symlinked to the
    newest entry. Declared purely in config.toml (any number, or none);
    dispatched from CRON.md via the ``Persona:<name>`` tag. Ambient
    introspection, not a background worker: it never injects into the main
    session, never starts IPC, and has no clock of its own.
    """

    # Route override (the compaction-delegate pattern): empty = inherit the
    # matching [llm] default, so a persona can be one line — a prompt.
    model: str = ""
    provider: str = ""
    base_url: str = ""
    api_key: str = ""
    # Thinking level for the persona's model. Empty = [llm] default.
    thinking_level: str = ""
    # Identity. "main" (default) shares the main Eva's context machinery
    # (AGENTS.md / SOUL.md discovery + config system prompt) — the persona
    # is another thread of the SAME being. A path (~/ or workspace-relative)
    # points at a dedicated SOUL.md / AGENTS.md whose content is prepended
    # to the persona's prompt instead.
    soul: str = "main"
    # The persona's standing prompt: who it is in this thread and what its
    # runs do. Prepended to every dispatch (as the system prompt alongside
    # the soul), so the CRON.md line only carries the per-run task.
    prompt: str = ""
    # Where replies are filed, relative to the workspace:
    # <library>/YYYY/MM/DD/<name>-<HH-MM-SS>.md plus a LATEST.md symlink.
    library: str = ""
    # --- Publishing (the Agent-as-Model era) ---------------------------------
    # Published personas serve the OpenAI-compatible chat-completions surface
    # and/or the ACP surface ([publish] hosts the server). A published run is
    # STATELESS: unique throwaway session per request, no Library entry, no
    # shard resume — the request's own message list is the thread.
    publish_openai: bool = False
    publish_acp: bool = False


class SessionsConfig(BaseModel):
    # Compaction-bound session shards (Eva session model). When the context
    # window compacts, the pre-compaction turns are archived to a dated shard
    # file (YYYY-MM-DD-YYYY-MM-DD-NNNN.jsonl) next to current.jsonl in the
    # session directory, and the active session rotates into current.jsonl.
    # Purely archival: never changes what the model sees. Set false to keep
    # monolithic session files.
    sharding: bool = True
    # PRD-002 Layer A: bounded stitching. 0 = stitch all shards on load
    # (legacy behavior); N > 0 = stitch only the newest N shards, so startup
    # and RAM become O(N + current.jsonl). Older shards remain on disk,
    # excluded from the live chain; raise N and restart to scroll back.
    keep_shards: int = 0
    # PRD-002 Layer B: re-read model / thinking level / system prompt from
    # config.toml at every compaction boundary — "every window starts from
    # config.toml". config.toml is reloaded from disk at each boundary, so
    # mid-process edits (the Eva self-migration runbook) apply at the next
    # boundary without a restart. In-window /model choices hold until the
    # boundary. "off" (default) preserves upstream kon behavior: settings
    # recorded in the session always win.
    reevaluate: Literal["off", "boundary"] = "off"


class MCPServerConfig(BaseModel):
    """An ``[mcp.<name>]`` server — an elective Model Context Protocol source.

    Two transports: a stdio server (``command`` + ``args`` + ``env`` — the
    process is spawned and spoken to over stdin/stdout) or an HTTP server
    (``url`` — streamable HTTP, JSON-RPC POST). Elective by design: declaring
    a server exposes nothing by itself. Its tools enter the model's context
    only when elected — ``"mcp.<name>"`` (every tool the server lists) or
    ``"mcp.<name>.<tool>"`` (one tool) in ``[tools].extra`` — or when the
    server joins a ``[mcp_pools.<pool>]`` reachable through the single
    ``codemode`` tool (the context-cheap path).
    """

    # stdio transport: spawn this and speak MCP/JSON-RPC over stdin/stdout.
    command: str = ""
    args: list[str] = []
    env: dict[str, str] = {}
    # streamable-HTTP transport: POST JSON-RPC to this endpoint.
    url: str = ""
    headers: dict[str, str] = {}
    # Kill a stdio server / drop an HTTP server after this long without a
    # response to any request (per-request, not overall).
    timeout_seconds: float = Field(default=60.0, gt=0.0)
    # Set false to keep the declaration but never connect.
    enabled: bool = True

    @property
    def transport(self) -> Literal["stdio", "http"]:
        return "http" if self.url.strip() else "stdio"


class CodeModePoolConfig(BaseModel):
    """A ``[mcp_pools.<name>]`` pool — a named group of MCP servers reachable
    through the one ``codemode`` tool.

    This is the CodeMode answer to context bloat: instead of injecting every
    MCP tool's JSON schema into the system prompt, the model gets ONE tool
    and writes Python against a ``mcp.call("<server>.<tool>", {...})`` bridge.
    Schemas stay out of the window; the tool's description lists only names
    and one-line summaries.
    """

    # MCP server names (keys of [mcp.*]).
    servers: list[str] = []
    # One line shown in the codemode tool description.
    description: str = ""


class CodeModeConfig(BaseModel):
    """``[codemode]`` — options for the ``codemode`` tool (elected via
    ``[tools].extra += ["codemode"]``).

    The tool runs a Python snippet in-process with an injected ``mcp`` bridge
    (``await mcp.call("<server>.<tool>", args)``) and returns captured stdout
    as the tool result. Top-level ``await`` works: the snippet is compiled
    into an async function.
    """

    # Pools visible to the tool. Empty = every declared pool.
    pools: list[str] = []
    # Per-snippet execution timeout.
    timeout_seconds: float = Field(default=120.0, gt=0.0)
    # Tool results are truncated to this many chars (the 203K-days lesson:
    # a tool result replays in every request until compaction).
    max_output_chars: int = Field(default=20_000, ge=0)
    # Max chars of MCP tool output folded into one call's result.
    max_tool_output_chars: int = Field(default=100_000, ge=0)


class PublishConfig(BaseModel):
    """``[publish]`` — the Persona Delegate publishing surfaces.

    When enabled, the main Eva (or ``eva serve``) runs an HTTP server that
    exposes published personas as OpenAI-compatible chat-completions models
    and as an ACP (Agent Client Protocol) JSON-RPC endpoint. Published runs
    are STATELESS: each request spawns a unique, throwaway session — no
    Library entry is filed, no persona shard is resumed — the persona is the
    fugue engine, not a continuous thread.
    """

    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = Field(default=8642, ge=1, le=65535)
    # Bearer token required on every request. Empty = open (fine for a
    # loopback-only server; do not bind 0.0.0.0 without a key).
    api_key: str = ""
    # Whole-request guard for a persona run (an agent loop with tools can
    # legitimately take minutes; a wedged provider should not pin the
    # client forever). 0 disables.
    timeout_seconds: float = Field(default=600.0, ge=0)

    @property
    def auth_configured(self) -> bool:
        return bool(self.api_key.strip())


class IPCConfig(BaseModel):
    enabled: bool = False
    socket_dir: str = ""
    # Unix group name to hand the socket to (cross-agent IPC on multi-agent
    # hosts where every agent is its own OS user, e.g. an "agents" group).
    # Empty = user-private socket. When set, the socket is chgrp'd to the
    # group and chmod'd 0660 after bind; if the group is missing or the
    # chown fails, Eva warns and keeps the user-private socket.
    socket_group: str = ""
    # Socket file permissions as an octal string. "0600" (the default) keeps
    # the socket user-private; "0660" etc. widens it. Normalised to a
    # canonical zero-padded form ("660" and 0o660 both become "0660").
    socket_mode: str = "0600"
    # Bidirectional IPC (PRD-001): allow `subscribe` connections that receive
    # pushed agent events as JSONL lines.
    events: bool = True
    # Default seconds a `req: true` message waits for an idle agent before
    # the timeout policy applies (deliver anyway for steer/pending, skip for
    # later). Per-message `timeout` overrides this.
    req_timeout_seconds: float = 30.0
    # Maximum concurrent event subscribers.
    max_subscribers: int = 16

    @field_validator("socket_mode", mode="before")
    @classmethod
    def _validate_socket_mode(cls, value: str | int) -> str:
        if isinstance(value, int):
            # TOML octal literals (socket_mode = 0o660) arrive as ints whose
            # value already *is* the permission bits.
            bits = value
        else:
            try:
                bits = int(str(value).strip(), 8)
            except ValueError as exc:
                raise ValueError(
                    f'socket_mode must be an octal string like "0600", got {value!r}'
                ) from exc
        if not 0 <= bits <= 0o777:
            raise ValueError(f"socket_mode out of range (0..0777): {value!r}")
        return f"{bits:04o}"

    @property
    def socket_mode_bits(self) -> int:
        return int(self.socket_mode, 8)


class ConfigSchema(BaseModel):
    meta: MetaConfig
    llm: LLMConfig
    ui: UIConfig
    compaction: CompactionConfig
    agent: AgentConfig
    tools: ToolsConfig = ToolsConfig()
    vision: VisionConfig = VisionConfig()
    tool_compaction: ToolCompactionConfig = ToolCompactionConfig()
    permissions: PermissionsConfig
    notifications: NotificationsConfig = NotificationsConfig()
    heartbeat: HeartbeatConfig = HeartbeatConfig()
    cron: CronConfig = CronConfig()
    later: LaterConfig = LaterConfig()
    sleep: SleepConfig = SleepConfig()
    day: DayConfig = DayConfig()
    main: MainConfig = MainConfig()
    sessions: SessionsConfig = SessionsConfig()
    ipc: IPCConfig = IPCConfig()
    mcp: dict[str, MCPServerConfig] = {}
    mcp_pools: dict[str, CodeModePoolConfig] = {}
    codemode: CodeModeConfig = CodeModeConfig()
    publish: PublishConfig = PublishConfig()
    personas: dict[str, PersonaConfig] = {}

    @field_validator("personas")
    @classmethod
    def _validate_persona_names(cls, value: dict[str, PersonaConfig]) -> dict[str, PersonaConfig]:
        for name in value:
            if not _PERSONA_NAME_RE.match(name):
                raise ValueError(
                    f"invalid persona name {name!r}: use letters, digits, '-' or '_' "
                    "(it becomes a directory key and a CRON.md Persona:<name> tag)"
                )
        return value


# =================================================================================================
# Runtime Config Accessors
# =================================================================================================


class _BinariesConfig:
    def __init__(self, binaries: set[str]) -> None:
        self._binaries = binaries

    def has(self, binary: str) -> bool:
        return binary in self._binaries

    @property
    def rg(self) -> bool:
        return "rg" in self._binaries

    @property
    def fd(self) -> bool:
        return "fd" in self._binaries

    @property
    def gh(self) -> bool:
        return "gh" in self._binaries


class Config:
    def __init__(self, data: dict[str, Any]) -> None:
        merged = self.merge_with_defaults(data)
        self._parsed = ConfigSchema.model_validate(merged)

    @staticmethod
    def deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
        merged = deepcopy(base)
        for key, value in overrides.items():
            current_value = merged.get(key)
            if isinstance(current_value, dict) and isinstance(value, dict):
                merged[key] = Config.deep_merge(current_value, value)
            else:
                merged[key] = deepcopy(value)
        return merged

    @staticmethod
    def _apply_legacy_key_shims(data: dict[str, Any]) -> dict[str, Any]:
        normalized_data = deepcopy(data)

        llm = normalized_data.get("llm")
        if isinstance(llm, dict):
            legacy_prompt = llm.get("system_prompt")
            if isinstance(legacy_prompt, str):
                llm["system_prompt"] = {"content": legacy_prompt}

            legacy_git_context = llm.pop("system_prompt_git_context", None)
            if isinstance(legacy_git_context, bool):
                system_prompt = llm.get("system_prompt")
                if not isinstance(system_prompt, dict):
                    system_prompt = {}
                    llm["system_prompt"] = system_prompt
                system_prompt.setdefault("git_context", legacy_git_context)

        return normalized_data

    @staticmethod
    def merge_with_defaults(data: dict[str, Any]) -> dict[str, Any]:
        normalized_data = Config._apply_legacy_key_shims(data)
        return Config.deep_merge(_DEFAULT_CONFIG_DATA, normalized_data)

    @property
    def llm(self) -> LLMConfig:
        return self._parsed.llm

    @property
    def ui(self) -> UIConfig:
        return self._parsed.ui

    @property
    def compaction(self) -> CompactionConfig:
        return self._parsed.compaction

    @property
    def agent(self) -> AgentConfig:
        return self._parsed.agent

    @property
    def permissions(self) -> PermissionsConfig:
        return self._parsed.permissions

    @property
    def tools(self) -> ToolsConfig:
        return self._parsed.tools

    @property
    def vision(self) -> VisionConfig:
        return self._parsed.vision

    @property
    def tool_compaction(self) -> ToolCompactionConfig:
        return self._parsed.tool_compaction

    @property
    def notifications(self) -> NotificationsConfig:
        return self._parsed.notifications

    @property
    def heartbeat(self) -> HeartbeatConfig:
        return self._parsed.heartbeat

    @property
    def cron(self) -> CronConfig:
        return self._parsed.cron

    @property
    def later(self) -> LaterConfig:
        return self._parsed.later

    @property
    def sleep(self) -> SleepConfig:
        return self._parsed.sleep

    @property
    def day(self) -> DayConfig:
        return self._parsed.day

    @property
    def main(self) -> MainConfig:
        return self._parsed.main

    @property
    def sessions(self) -> SessionsConfig:
        return self._parsed.sessions

    @property
    def ipc(self) -> IPCConfig:
        return self._parsed.ipc

    @property
    def mcp(self) -> dict[str, MCPServerConfig]:
        return self._parsed.mcp

    @property
    def mcp_pools(self) -> dict[str, CodeModePoolConfig]:
        return self._parsed.mcp_pools

    @property
    def codemode(self) -> CodeModeConfig:
        return self._parsed.codemode

    @property
    def publish(self) -> PublishConfig:
        return self._parsed.publish

    @property
    def personas(self) -> dict[str, PersonaConfig]:
        return self._parsed.personas

    @property
    def binaries(self) -> _BinariesConfig:
        return _BinariesConfig(AVAILABLE_BINARIES)


# =================================================================================================
# Persisted Config IO, Migration, and Serialization
# =================================================================================================


def get_config_dir() -> Path:
    """Resolve the user config directory.

    Primary path follows ``CONFIG_DIR_NAME`` (``eva``). For backward
    compatibility with existing kon installs, falls back to ``~/.config/kon``
    (or ``$XDG_CONFIG_HOME/kon``) when the primary path is absent.
    """
    base = os.environ.get("XDG_CONFIG_HOME")
    base_path = Path(base) if base else Path.home() / ".config"
    primary = base_path / CONFIG_DIR_NAME
    if primary.exists():
        return primary
    legacy = base_path / "kon"
    if legacy.exists():
        return legacy
    return primary


def get_agents_dir() -> Path:
    return Path.home() / ".agents"


# =================================================================================================
# Workspace Config Overrides ("a workspace is an agent")
# =================================================================================================

# The file that turns a directory into an agent workspace. Discovered from
# cwd (or the given directory) up to the git root / home — the same stop
# logic AGENTS.md discovery uses — with the closest match winning. Its
# contents deep-merge OVER the user config (~/.config/eva/config.toml), so
# a workspace only overrides what it declares: everything else inherits.
WORKSPACE_CONFIG_FILENAME = "config.toml"


def _find_git_root(start: Path) -> Path | None:
    current = start
    while True:
        if (current / ".git").is_dir():
            return current
        parent = current.parent
        if parent == current:
            return None
        current = parent


def _workspace_stop_directory(cwd: Path) -> Path:
    git_root = _find_git_root(cwd)
    if git_root:
        return git_root
    home = Path.home()
    try:
        cwd.relative_to(home)
        return home
    except ValueError:
        return cwd


def find_workspace_config(cwd: str | Path | None = None) -> Path | None:
    """Resolve the workspace config.toml for a directory, or None.

    Walks from ``cwd`` up to the git root (or home), returning the closest
    ``config.toml``. This is the marker that makes a directory an agent
    workspace: run eva inside it (interactively or headlessly) and the file's
    values override the user config. Returns None when no such file exists
    or discovery is disabled via ``EVA_NO_WORKSPACE_CONFIG``.
    """
    if os.environ.get("EVA_NO_WORKSPACE_CONFIG", "").strip().lower() in ("1", "true", "yes", "on"):
        return None

    try:
        current = (Path(cwd) if cwd else Path.cwd()).resolve()
    except OSError:
        return None
    if not current.is_dir():
        return None
    stop_dir = _workspace_stop_directory(current)

    while True:
        candidate = current / WORKSPACE_CONFIG_FILENAME
        if candidate.is_file():
            return candidate
        if current == stop_dir:
            return None
        current = current.parent


def _read_workspace_config_data() -> dict[str, Any] | None:
    """Read + parse the workspace config for cwd. None when absent/unusable.

    A malformed workspace file warns and is ignored (the user config still
    loads normally) — a bad override must never take the agent down.
    """
    workspace_file = find_workspace_config()
    if workspace_file is None:
        return None
    try:
        return tomllib.loads(workspace_file.read_text(encoding="utf-8"))
    except OSError as exc:
        _record_config_warning(
            f"Cannot read workspace config at {workspace_file}: {exc}. Ignored."
        )
        return None
    except tomllib.TOMLDecodeError as exc:
        _record_config_warning(f"Invalid workspace config at {workspace_file}: {exc}. Ignored.")
        return None


def _ensure_config_file() -> Path:
    config_dir = get_config_dir()
    config_file = config_dir / "config.toml"

    if not config_file.exists():
        config_dir.mkdir(parents=True, exist_ok=True)
        config_file.write_text(_load_default_config_toml(), encoding="utf-8")

    return config_file


def _record_config_warning(message: str) -> None:
    _config_warnings.append(message)
    print(message, file=sys.stderr)


def consume_config_warnings() -> list[str]:
    warnings = _config_warnings.copy()
    _config_warnings.clear()
    return warnings


def _detect_available_binaries() -> set[str]:
    binaries = {"rg", "fd", "gh"}
    available = set()
    bin_dir = get_config_dir() / "bin"

    for binary in binaries:
        # Check env var first
        env_var = _ENV_PATH_MAP.get(binary)
        if env_var:
            env_path = os.environ.get(env_var)
            if env_path and Path(env_path).exists():
                available.add(binary)
                continue
        if shutil.which(binary) or (bin_dir / binary).exists():
            available.add(binary)

    return available


def _get_config_version(data: dict[str, Any]) -> int:
    meta = data.get("meta")
    if not isinstance(meta, dict):
        return 0
    version = meta.get("config_version")
    if isinstance(version, int) and version >= 0:
        return version
    return 0


def _migrate_v0_to_v1(data: dict[str, Any]) -> dict[str, Any]:
    migrated = Config._apply_legacy_key_shims(data)
    meta = migrated.get("meta")
    if not isinstance(meta, dict):
        migrated["meta"] = {"config_version": 1}
    else:
        meta["config_version"] = 1
    return migrated


def _migrate_v1_to_v2(data: dict[str, Any]) -> dict[str, Any]:
    migrated = Config._apply_legacy_key_shims(data)
    meta = migrated.get("meta")
    if not isinstance(meta, dict):
        migrated["meta"] = {"config_version": 2}
    else:
        meta["config_version"] = 2
    return migrated


def _migrate_v2_to_v3(data: dict[str, Any]) -> dict[str, Any]:
    migrated = Config._apply_legacy_key_shims(data)
    ui = migrated.get("ui")
    if not isinstance(ui, dict):
        ui = {}
        migrated["ui"] = ui

    # Merge, don't reset: an operator-set theme survives the bump; only a
    # missing theme is filled with the default.
    ui.setdefault("theme", "gruvbox-dark")
    ui.pop("colors", None)

    meta = migrated.get("meta")
    if not isinstance(meta, dict):
        migrated["meta"] = {"config_version": 3}
    else:
        meta["config_version"] = 3
    return migrated


def _migrate_v3_to_v4(data: dict[str, Any]) -> dict[str, Any]:
    migrated = Config._apply_legacy_key_shims(data)
    llm = migrated.get("llm")
    if not isinstance(llm, dict):
        llm = {}
        migrated["llm"] = llm

    auth = llm.get("auth")
    if not isinstance(auth, dict):
        auth = {}
        llm["auth"] = auth

    auth.setdefault("openai_compat", "auto")
    auth.setdefault("anthropic_compat", "auto")

    meta = migrated.get("meta")
    if not isinstance(meta, dict):
        migrated["meta"] = {"config_version": 4}
    else:
        meta["config_version"] = 4
    return migrated


def _migrate_v4_to_v5(data: dict[str, Any]) -> dict[str, Any]:
    migrated = Config._apply_legacy_key_shims(data)
    notifications = migrated.get("notifications")
    if not isinstance(notifications, dict):
        notifications = {}
        migrated["notifications"] = notifications

    notifications.setdefault("volume", 0.5)

    meta = migrated.get("meta")
    if not isinstance(meta, dict):
        migrated["meta"] = {"config_version": 5}
    else:
        meta["config_version"] = 5
    return migrated


def _migrate_v5_to_v6(data: dict[str, Any]) -> dict[str, Any]:
    migrated = Config._apply_legacy_key_shims(data)
    llm = migrated.get("llm")
    if not isinstance(llm, dict):
        llm = {}
        migrated["llm"] = llm

    system_prompt = llm.get("system_prompt")
    if not isinstance(system_prompt, dict):
        system_prompt = {}
        llm["system_prompt"] = system_prompt

    # v6 originally force-replaced the system prompt with the current stock
    # default so prompt updates would propagate. That silently wiped
    # operator-set (identity-bearing) prompts on version bumps — for an Eva
    # crossing, the agent booted with a stranger's prompt and did not know
    # who it was. Merge instead: operator-set content and git_context
    # survive the bump; only missing keys are filled from the defaults.
    default_prompt = _DEFAULT_CONFIG_DATA["llm"]["system_prompt"]
    system_prompt.setdefault("content", default_prompt["content"])
    system_prompt.setdefault("git_context", default_prompt["git_context"])

    meta = migrated.get("meta")
    if not isinstance(meta, dict):
        migrated["meta"] = {"config_version": 6}
    else:
        meta["config_version"] = 6
    return migrated


def _system_prompt_fingerprint(data: dict[str, Any]) -> tuple[str, str]:
    """(shape, content) fingerprint of llm.system_prompt for change detection."""
    llm = data.get("llm")
    if not isinstance(llm, dict):
        return ("missing", "")
    prompt = llm.get("system_prompt")
    if prompt is None:
        return ("missing", "")
    if isinstance(prompt, str):
        return ("string", prompt)
    if isinstance(prompt, dict):
        content = prompt.get("content")
        return ("dict", content if isinstance(content, str) else "")
    return ("unknown", "")


def _warn_system_prompt_migration(original: dict[str, Any], migrated: dict[str, Any]) -> None:
    """Log loudly when a migration run touches [llm.system_prompt].

    The system prompt is identity-bearing config: an agent that boots with a
    silently rewritten prompt wakes up as someone else. Any migration that
    reshapes or rewrites it gets a dedicated warning line so crossings can
    audit what happened; an untouched prompt stays quiet.
    """
    original_shape, original_content = _system_prompt_fingerprint(original)
    migrated_shape, migrated_content = _system_prompt_fingerprint(migrated)

    if original_shape == migrated_shape and original_content == migrated_content:
        return  # nothing touched — operator prompt carried through untouched

    if (
        original_shape == "string"
        and migrated_shape == "dict"
        and original_content == migrated_content
    ):
        _record_config_warning(
            "config migration: moved legacy llm.system_prompt string into "
            "[llm.system_prompt].content — operator prompt preserved."
        )
        return

    if not original_content and migrated_content:
        _record_config_warning(
            "config migration: [llm.system_prompt].content was not set; filled "
            "with the stock default prompt. Set your own content to override."
        )
        return

    if original_content and original_content != migrated_content:
        # Should no longer happen (migrations merge over identity-bearing
        # fields); kept as a tripwire so any future regression is loud.
        _record_config_warning(
            "config migration: REPLACED operator-set [llm.system_prompt].content "
            f"({len(original_content)} chars) with different content "
            f"({len(migrated_content)} chars). Your previous prompt is in the "
            "config.toml.bak.* backup — restore it if this was not intended."
        )


def _migrate_config_data(data: dict[str, Any]) -> tuple[dict[str, Any], int, int, bool]:
    original = deepcopy(data)
    current_version = _get_config_version(original)
    migrated = deepcopy(original)

    while current_version < CURRENT_CONFIG_VERSION:
        if current_version == 0:
            migrated = _migrate_v0_to_v1(migrated)
            current_version = 1
            continue
        if current_version == 1:
            migrated = _migrate_v1_to_v2(migrated)
            current_version = 2
            continue
        if current_version == 2:
            migrated = _migrate_v2_to_v3(migrated)
            current_version = 3
            continue
        if current_version == 3:
            migrated = _migrate_v3_to_v4(migrated)
            current_version = 4
            continue
        if current_version == 4:
            migrated = _migrate_v4_to_v5(migrated)
            current_version = 5
            continue
        if current_version == 5:
            migrated = _migrate_v5_to_v6(migrated)
            current_version = 6
            continue
        break

    migrated_version = _get_config_version(migrated)
    did_migrate = migrated != original
    if did_migrate:
        _warn_system_prompt_migration(original, migrated)
    return migrated, _get_config_version(original), migrated_version, did_migrate


def _toml_escape_string(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'


def _toml_format_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return str(value)
    if isinstance(value, str):
        return _toml_escape_string(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_format_value(item) for item in value) + "]"
    raise TypeError(
        f"Unsupported config value type for TOML serialization: {type(value).__name__}"
    )


def _toml_dump_dict(data: dict[str, Any], table: str | None = None) -> str:
    lines: list[str] = []

    scalar_items = [(k, v) for k, v in data.items() if not isinstance(v, dict)]
    dict_items = [(k, v) for k, v in data.items() if isinstance(v, dict)]

    if table is not None:
        lines.append(f"[{table}]")

    for key, value in scalar_items:
        lines.append(f"{key} = {_toml_format_value(value)}")

    if dict_items and lines:
        lines.append("")

    for idx, (key, value) in enumerate(dict_items):
        nested_table = f"{table}.{key}" if table else key
        nested = _toml_dump_dict(value, nested_table)
        if nested:
            lines.append(nested)
        if idx < len(dict_items) - 1:
            lines.append("")

    return "\n".join(lines)


def _serialize_config_toml(data: dict[str, Any]) -> str:
    return _toml_dump_dict(data) + "\n"


def _atomic_write_text(path: Path, content: str) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f"{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp_path, path)
    except Exception:
        with contextlib.suppress(FileNotFoundError):
            tmp_path.unlink()
        raise


def _backup_and_write_migrated_config(config_file: Path, data: dict[str, Any]) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    backup_path = config_file.with_name(f"{config_file.name}.bak.{timestamp}")
    shutil.copy2(config_file, backup_path)
    _atomic_write_text(config_file, _serialize_config_toml(data))
    return backup_path


# =================================================================================================
# Runtime Environment Capabilities
# TODO: Consider moving runtime capability detection and caching to a dedicated runtime.py module.
# =================================================================================================


AVAILABLE_BINARIES = _detect_available_binaries()


def update_available_binaries() -> None:
    AVAILABLE_BINARIES.clear()
    AVAILABLE_BINARIES.update(_detect_available_binaries())


# =================================================================================================
# Persisted Config Loading and Runtime Cache
# =================================================================================================


def _read_config_data(config_file: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(config_file.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        _record_config_warning(
            f"Invalid config at {config_file}: {exc}. Falling back to built-in defaults."
        )
        return {}


def _load_config() -> Config:
    config_file = _ensure_config_file()
    data = _read_config_data(config_file)

    try:
        migrated_data, from_version, to_version, did_migrate = _migrate_config_data(data)
        if did_migrate and data:
            try:
                backup = _backup_and_write_migrated_config(config_file, migrated_data)
                _record_config_warning(
                    f"Migrated config at {config_file} from v{from_version} to v{to_version}. "
                    f"Backup saved to {backup}."
                )
            except Exception as exc:
                _record_config_warning(
                    f"Failed to persist migrated config at {config_file}: {exc}. "
                    "Continuing with in-memory migrated config."
                )
        base_data = migrated_data
    except ValidationError as exc:
        _record_config_warning(
            f"Invalid config values at {config_file}: {exc}. Falling back to built-in defaults."
        )
        base_data = {}

    # Workspace override: a directory with its own config.toml is an agent.
    # The workspace file deep-merges over the user config; invalid override
    # values warn and are dropped (the user config alone still applies).
    workspace_data = _read_workspace_config_data()
    if workspace_data:
        workspace_file = find_workspace_config()
        try:
            return Config(Config.deep_merge(base_data, workspace_data))
        except ValidationError as exc:
            _record_config_warning(
                f"Invalid values in workspace config at {workspace_file}: {exc}. "
                "Workspace overrides ignored."
            )
    return Config(base_data)


def get_config() -> Config:
    """
    Get the current config instance.

    Returns the config from context variable if set, otherwise loads from file.
    The loaded config is cached in the context variable.
    """
    cfg = _config_var.get()
    if cfg is None:
        cfg = _load_config()
        _config_var.set(cfg)
    return cfg


def set_config(config: Config) -> None:
    """Set the config instance (useful for testing)."""
    _config_var.set(config)


def reload_config() -> Config:
    """Reload config from file and update the context variable."""
    cfg = _load_config()
    _config_var.set(cfg)
    return cfg


def _set_config_version(data: dict[str, Any]) -> None:
    meta = data.get("meta")
    if not isinstance(meta, dict):
        data["meta"] = {"config_version": CURRENT_CONFIG_VERSION}
    else:
        meta["config_version"] = CURRENT_CONFIG_VERSION


def set_theme(theme: str) -> Config:
    get_theme(theme)

    config_file = _ensure_config_file()
    data = _read_config_data(config_file)

    ui = data.get("ui")
    if not isinstance(ui, dict):
        ui = {}
        data["ui"] = ui

    ui["theme"] = theme
    ui.pop("colors", None)
    _set_config_version(data)

    _atomic_write_text(config_file, _serialize_config_toml(data))
    return reload_config()


def set_show_welcome_shortcuts(enabled: bool) -> Config:
    config_file = _ensure_config_file()
    data = _read_config_data(config_file)

    ui = data.get("ui")
    if not isinstance(ui, dict):
        ui = {}
        data["ui"] = ui

    ui["show_welcome_shortcuts"] = enabled
    _set_config_version(data)

    _atomic_write_text(config_file, _serialize_config_toml(data))
    return reload_config()


def set_permissions_mode(mode: PermissionMode) -> Config:
    config_file = _ensure_config_file()
    data = _read_config_data(config_file)

    perms = data.get("permissions")
    if not isinstance(perms, dict):
        perms = {}
        data["permissions"] = perms

    perms["mode"] = mode
    _set_config_version(data)

    _atomic_write_text(config_file, _serialize_config_toml(data))

    # ContextVars are copied when Textual starts the agent worker. Mutate the
    # shared config instance so an already-running worker sees the new mode,
    # then reload to keep the caller's context in sync with the persisted file.
    get_config().permissions.mode = mode
    return reload_config()


def set_thinking_lines(lines: ThinkingLinesOption) -> Config:
    config_file = _ensure_config_file()
    data = _read_config_data(config_file)

    ui = data.get("ui")
    if not isinstance(ui, dict):
        ui = {}
        data["ui"] = ui

    ui["thinking_lines"] = lines
    _set_config_version(data)

    _atomic_write_text(config_file, _serialize_config_toml(data))
    return reload_config()


def set_git_context(enabled: bool) -> Config:
    config_file = _ensure_config_file()
    data = _read_config_data(config_file)

    llm = data.get("llm")
    if not isinstance(llm, dict):
        llm = {}
        data["llm"] = llm

    system_prompt = llm.get("system_prompt")
    if not isinstance(system_prompt, dict):
        system_prompt = {}
        llm["system_prompt"] = system_prompt

    system_prompt["git_context"] = enabled
    _set_config_version(data)

    _atomic_write_text(config_file, _serialize_config_toml(data))
    return reload_config()


def set_colored_tool_badge(enabled: bool) -> Config:
    config_file = _ensure_config_file()
    data = _read_config_data(config_file)

    ui = data.get("ui")
    if not isinstance(ui, dict):
        ui = {}
        data["ui"] = ui

    ui["colored_tool_badge"] = enabled
    _set_config_version(data)

    _atomic_write_text(config_file, _serialize_config_toml(data))
    return reload_config()


def set_notifications_enabled(enabled: bool) -> Config:
    config_file = _ensure_config_file()
    data = _read_config_data(config_file)

    notifications = data.get("notifications")
    if not isinstance(notifications, dict):
        notifications = {}
        data["notifications"] = notifications

    notifications["enabled"] = enabled
    _set_config_version(data)

    _atomic_write_text(config_file, _serialize_config_toml(data))
    return reload_config()


def reset_config() -> None:
    """Reset config to uninitialized state (next get_config() will reload from file)."""
    _config_var.set(None)
    _config_warnings.clear()
