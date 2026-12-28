from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import config as kon_config
from .context import Context
from .core.compaction import build_summary
from .core.handoff import generate_handoff_prompt
from .core.recovery import ROTATION_STUB_SUMMARY, build_recovery_user_message
from .core.types import AssistantMessage, Message, TextContent, Usage, UserMessage
from .llm import (
    ApiType,
    BaseProvider,
    Model,
    ProviderConfig,
    get_max_tokens,
    get_model,
    get_provider_class,
    resolve_provider_api_type,
)
from .llm.base import AuthMode
from .loop import Agent, build_system_prompt
from .session import (
    CompactionEntry,
    CustomMessageEntry,
    MessageEntry,
    Session,
    ToolCompactionResult,
    VisionCompactionResult,
)
from .tools import BaseTool


def default_base_url_for_api(api_type: ApiType, provider: str | None = None) -> str | None:
    if provider == "openrouter":
        return os.environ.get("KON_BASE_URL", "https://openrouter.ai/api/v1")
    if api_type == ApiType.OPENAI_COMPLETIONS:
        return os.environ.get(
            "EVA_BASE_URL", os.environ.get("KON_BASE_URL", "https://api.z.ai/api/coding/paas/v4")
        )
    return None


def create_provider(api_type: ApiType, config: ProviderConfig) -> BaseProvider:
    return get_provider_class(api_type)(config)


@dataclass
class RuntimeInitResult:
    provider_error: str | None = None


@dataclass
class CompactionResult:
    tokens_before: int
    # Continuation Recovery: whether the post-boundary recovery message was
    # injected (rotate_now with recovery armed; always False for compact_now).
    recovery_injected: bool = False


# Stub summary stored at a manual /newshard boundary when no summary text was
# provided (and none can be generated: the whole point of /newshard is that it
# needs zero LLM calls, so it works when the provider — and possibly the
# compaction delegate — is unreachable). Shared with the auto-rotate path
# (on_overflow = "rotate"); defined in core.recovery.
NEWSHARD_STUB_SUMMARY = ROTATION_STUB_SUMMARY


@dataclass
class HandoffResult:
    prompt: str
    source_session: Session
    new_session: Session


@dataclass
class TreeNavigationResult:
    editor_text: str | None = None


class ConversationRuntime:
    def __init__(
        self,
        *,
        cwd: str,
        model: str,
        model_provider: str | None,
        api_key: str | None,
        base_url: str | None,
        thinking_level: str,
        tools: list[BaseTool],
        openai_compat_auth_mode: AuthMode = "auto",
        anthropic_compat_auth_mode: AuthMode = "auto",
        sessions_dir: str | Path | None = None,
        system_prompt_override: str | None = None,
        persona: str = "",
    ) -> None:
        self.cwd = cwd
        self.model = model
        self.model_provider = model_provider
        self.api_key = api_key
        # Keep the explicit CLI override separate from resolved model/session URLs.
        # It intentionally wins for every provider selected during this runtime.
        self.explicit_base_url = base_url
        self.thinking_level = thinking_level
        self.tools = tools
        self.openai_compat_auth_mode: AuthMode = openai_compat_auth_mode
        self.anthropic_compat_auth_mode: AuthMode = anthropic_compat_auth_mode
        # Session home override (persona shards): None = derive from cwd.
        self.sessions_dir = sessions_dir
        # Fixed system prompt override (persona identity): None = resolve from
        # config + workspace context files as usual.
        self.system_prompt_override = system_prompt_override
        # When set, this runtime runs a named persona: boundary re-evaluation
        # reloads config and delegate caches but does NOT adopt the main
        # [llm] defaults — the persona's route is pinned for this run (config
        # edits land at the next dispatch, like CRON.md re-parsing).
        self.persona = persona

        self.provider: BaseProvider | None = None
        self.session: Session | None = None
        self.agent: Agent | None = None
        self.context: Context | None = None
        # Lazily-built compaction delegate (or None if not configured).
        self._compaction_provider: BaseProvider | None = None
        self._compaction_provider_built = False
        # Lazily-built vision delegate (or None if not configured).
        self._vision_provider: BaseProvider | None = None
        self._vision_provider_built = False
        # In-window redaction (tool/vision compaction) bookkeeping: estimated
        # token savings from the latest pass, stamped with the usage entry
        # they apply to (see _note_redaction_savings).
        self._redaction_saved_tokens = 0
        self._redaction_saved_usage_entry_id: str | None = None

    def resolve_system_prompt(
        self, session: Session | None = None, context: Context | None = None
    ) -> str:
        if self.system_prompt_override is not None:
            return self.system_prompt_override
        return (session.system_prompt if session else None) or build_system_prompt(
            self.cwd, context=context, tools=self.tools
        )

    def _provider_config(
        self,
        *,
        model: str,
        provider: str | None,
        base_url: str | None,
        thinking_level: str | None = None,
        session_id: str | None = None,
    ) -> ProviderConfig:
        return ProviderConfig(
            api_key=self.api_key,
            base_url=base_url,
            model=model,
            max_tokens=get_max_tokens(model),
            thinking_level=thinking_level or self.thinking_level,
            provider=provider,
            session_id=session_id,
            openai_compat_auth_mode=self.openai_compat_auth_mode,
            anthropic_compat_auth_mode=self.anthropic_compat_auth_mode,
        )

    def _model_api_and_base_url(
        self, model: str, provider: str | None
    ) -> tuple[ApiType, str | None]:
        model_info = get_model(model, provider)
        # An explicit provider is authoritative. A model ID may collide with a
        # catalog entry owned by another provider (for example, routing
        # `deepseek-flash` through OpenRouter).
        if provider is not None and model_info is not None and model_info.provider != provider:
            model_info = None

        # `default_base_url` is an override for the configured default provider
        # only. When a different provider is in effect (e.g. a catalog model
        # whose provider differs from the default was selected), use that
        # model's own endpoint instead of routing requests to the default
        # provider's host.
        effective_provider = (
            model_info.provider
            if model_info is not None
            else provider or kon_config.llm.default_provider
        )
        config_override = (
            (kon_config.llm.default_base_url or None)
            if effective_provider == kon_config.llm.default_provider
            else None
        )

        if model_info:
            return (
                model_info.api,
                self.explicit_base_url or config_override or model_info.base_url,
            )
        api_type = resolve_provider_api_type(effective_provider)
        return (
            api_type,
            self.explicit_base_url
            or config_override
            or default_base_url_for_api(api_type, effective_provider),
        )

    def get_compaction_provider(self) -> BaseProvider | None:
        """Return the configured compaction delegate, or None to use the main provider.

        Built lazily on first call. If [compaction].model is empty, returns None.
        Build failures (auth/resolve errors) are swallowed and we fall back to
        the main provider — better to compact on the wrong model than fail
        compaction entirely.
        """
        if self._compaction_provider_built:
            return self._compaction_provider
        self._compaction_provider_built = True

        from . import config as kon_config

        cfg = kon_config.compaction
        if not cfg.model.strip():
            return None

        try:
            delegate_model = cfg.model.strip()
            delegate_provider = cfg.provider.strip() or None
            delegate_base_url = cfg.base_url.strip() or None
            delegate_api_key = cfg.api_key.strip() or None

            api_type, _effective_base_url = self._model_api_and_base_url(
                delegate_model, delegate_provider
            )
            provider_config = ProviderConfig(
                api_key=delegate_api_key or self._resolve_api_key(api_type),
                base_url=delegate_base_url,
                model=delegate_model,
                max_tokens=get_max_tokens(delegate_model),
                # Default to "none" for delegates — most summarisation models
                # (DeepSeek-V4-Flash, Gemma, etc) don't accept reasoning_effort
                # and would 400 on the request. Override via [compaction].thinking_level.
                thinking_level=kon_config.compaction.thinking_level.strip() or "none",
                provider=delegate_provider,
                openai_compat_auth_mode=self.openai_compat_auth_mode,
                anthropic_compat_auth_mode=self.anthropic_compat_auth_mode,
            )
            self._compaction_provider = create_provider(api_type, provider_config)
        except Exception:
            self._compaction_provider = None
        return self._compaction_provider

    def get_vision_provider(self) -> BaseProvider | None:
        """Return the configured vision delegate, or None if not configured.

        Built lazily on first call. If [vision].model is empty, returns None
        and image reads pass through as base64 (for vision-capable main
        models). Build failures (auth/resolve errors) are swallowed and we
        return None — the read tool then refuses image reads for vision-less
        main models rather than feeding them base64.
        """
        if self._vision_provider_built:
            return self._vision_provider
        self._vision_provider_built = True

        from . import config as kon_config

        cfg = kon_config.vision
        if not cfg.model.strip():
            return None

        try:
            delegate_model = cfg.model.strip()
            delegate_provider = cfg.provider.strip() or None
            delegate_base_url = cfg.base_url.strip() or None
            delegate_api_key = cfg.api_key.strip() or None

            api_type, _effective_base_url = self._model_api_and_base_url(
                delegate_model, delegate_provider
            )
            provider_config = ProviderConfig(
                api_key=delegate_api_key or self._resolve_api_key(api_type),
                base_url=delegate_base_url,
                model=delegate_model,
                max_tokens=get_max_tokens(delegate_model),
                # Default to "none" for delegates — most vision models don't
                # accept reasoning_effort and would 400 on the request.
                # Override via [vision].thinking_level.
                thinking_level=kon_config.vision.thinking_level.strip() or "none",
                provider=delegate_provider,
                openai_compat_auth_mode=self.openai_compat_auth_mode,
                anthropic_compat_auth_mode=self.anthropic_compat_auth_mode,
            )
            self._vision_provider = create_provider(api_type, provider_config)
        except Exception:
            self._vision_provider = None
        return self._vision_provider

    def _wire_read_tool_image_routing(self) -> None:
        """Tell the read tool how to route image reads for the current model.

        Wired on initialize/prepare_for_run and again on model switches: the
        main model's vision support decides whether passthrough base64 is safe
        when no vision delegate is configured.
        """
        from .tools.read import ReadTool

        model_info = get_model(self.model, self.model_provider)
        for tool in self.tools:
            if isinstance(tool, ReadTool):
                tool.set_image_routing(
                    vision_delegate=self.get_vision_provider(),
                    main_model_supports_images=(
                        model_info.supports_images if model_info else None
                    ),
                )

    def _resolve_api_key(self, api_type: ApiType) -> str | None:
        """Resolve a sensible API key for the delegate based on its API type.

        Priority (highest wins):
        1. ``[compaction].api_key`` (handled by caller; if non-empty we don't get here)
        2. ``[llm].default_api_key`` — covers the "one host, many models" pattern
        3. CLI flag ``--api-key`` (``self.api_key``)
        4. Common env vars
        5. Placeholder if ``[llm.auth].openai_compat = "none"`` or "auto"

        The auth_mode check is *last* — returning "placeholder" eagerly was a
        bug when ``openai_compat = "none"`` was set for a different reason
        (e.g. local-only main agent) but the delegate still needed a real key.
        """
        import os

        from . import config as kon_config

        if kon_config.llm.default_api_key.strip():
            return kon_config.llm.default_api_key.strip()

        if self.api_key:
            return self.api_key

        for env_var in (
            "EVA_API_KEY",
            "KON_API_KEY",
            "OPENAI_API_KEY",
            "DEEPSEEK_API_KEY",
            "ANTHROPIC_API_KEY",
        ):
            val = os.environ.get(env_var)
            if val:
                return val

        auth_mode = self.openai_compat_auth_mode
        if auth_mode in ("none", "auto"):
            return "placeholder"
        return None

    def _new_agent(
        self, provider: BaseProvider, session: Session, context: Context | None = None
    ) -> Agent:
        context = context or Context.load(self.cwd)
        return Agent(
            provider=provider,
            tools=self.tools,
            session=session,
            cwd=self.cwd,
            context=context,
            system_prompt=self.resolve_system_prompt(session, context=context),
            compaction_provider=self.get_compaction_provider(),
            boundary_hook=self._on_compaction_boundary,
            on_redaction_savings=self._note_redaction_savings,
        )

    def initialize(
        self, *, resume_session: str | None = None, continue_recent: bool = False
    ) -> RuntimeInitResult:
        session: Session | None = None
        context = Context.load(self.cwd)
        self.context = context
        model = self.model
        model_provider = self.model_provider
        session_base_url: str | None = None
        thinking_level = self.thinking_level

        if resume_session:
            if self.sessions_dir is not None:
                session = Session.continue_by_id(
                    self.cwd, resume_session, sessions_dir=self.sessions_dir
                )
            else:
                session = Session.continue_by_id(self.cwd, resume_session)
            if session.entries:
                model_info = session.model
                if model_info:
                    model_provider, model, session_base_url = model_info
                thinking_level = session.thinking_level
        elif continue_recent:
            if self.sessions_dir is not None:
                session = Session.continue_recent(
                    self.cwd,
                    provider=model_provider,
                    model_id=model,
                    thinking_level=thinking_level,
                    system_prompt=self.resolve_system_prompt(None, context=context),
                    sessions_dir=self.sessions_dir,
                )
            else:
                session = Session.continue_recent(
                    self.cwd,
                    provider=model_provider,
                    model_id=model,
                    thinking_level=thinking_level,
                    system_prompt=self.resolve_system_prompt(None, context=context),
                )
            if session.entries:
                model_info = session.model
                if model_info:
                    model_provider, model, session_base_url = model_info
                thinking_level = session.thinking_level

        api_type, resolved_base_url = self._model_api_and_base_url(model, model_provider)
        effective_base_url = self.explicit_base_url or session_base_url or resolved_base_url
        provider_config = self._provider_config(
            model=model,
            provider=model_provider,
            base_url=effective_base_url,
            thinking_level=thinking_level,
            session_id=session.id if session else None,
        )

        provider: BaseProvider | None = None
        provider_error: str | None = None
        try:
            provider = create_provider(api_type, provider_config)
        except ValueError as e:
            provider_error = str(e)

        if provider:
            valid_levels = provider.thinking_levels
            if thinking_level not in valid_levels:
                thinking_level = valid_levels[0] if valid_levels else "high"
                provider.set_thinking_level(thinking_level)

        if not continue_recent and not resume_session:
            selected_model = get_model(model, model_provider)
            model_provider = (
                selected_model.provider
                if selected_model
                else (provider.name if provider else model_provider)
            )
            session = Session.create(
                self.cwd,
                provider=model_provider,
                model_id=model,
                thinking_level=thinking_level,
                system_prompt=self.resolve_system_prompt(None, context=context),
                tools=[t.name for t in self.tools],
            )
            if model_provider:
                session.append_model_change(model_provider, model, effective_base_url)

        self.model = model
        self.model_provider = model_provider
        self.thinking_level = thinking_level
        self.provider = provider
        self.session = session
        self.agent = self._new_agent(provider, session, context) if provider and session else None
        self._sync_provider_session_id()
        self._wire_read_tool_image_routing()

        return RuntimeInitResult(provider_error=provider_error)

    def _sync_provider_session_id(self) -> None:
        if self.provider and self.session:
            self.provider.config.session_id = self.session.id

    def _current_provider_api_type(self) -> ApiType | None:
        if self.provider is None:
            return None
        if (model_info := get_model(self.model, self.model_provider)) is not None:
            return model_info.api
        try:
            return resolve_provider_api_type(self.model_provider)
        except ValueError:
            return ApiType.OPENAI_COMPLETIONS

    def create_session(self) -> Session:
        selected_model = get_model(self.model, self.model_provider)
        model_provider = (
            selected_model.provider
            if selected_model
            else (self.provider.name if self.provider else self.model_provider or "openai")
        )
        model_base_url = self.provider.config.base_url if self.provider else None
        if model_base_url is None and selected_model:
            _, model_base_url = self._model_api_and_base_url(
                selected_model.id, selected_model.provider
            )

        if self.sessions_dir is not None:
            session = Session.create(
                self.cwd,
                provider=model_provider,
                model_id=self.model,
                thinking_level=self.thinking_level,
                system_prompt=self.resolve_system_prompt(),
                tools=[t.name for t in self.tools],
                sessions_dir=self.sessions_dir,
            )
        else:
            session = Session.create(
                self.cwd,
                provider=model_provider,
                model_id=self.model,
                thinking_level=self.thinking_level,
                system_prompt=self.resolve_system_prompt(),
                tools=[t.name for t in self.tools],
            )
        session.append_model_change(model_provider, self.model, model_base_url)
        return session

    def new_session(self, *, reload_context: bool = False) -> Session:
        session = self.create_session()
        self.session = session
        self.model_provider = session.model[0] if session.model else self.model_provider
        self._sync_provider_session_id()
        if self.agent is not None:
            self.agent.session = session
            if reload_context:
                self.agent.reload_context()
        elif self.provider is not None:
            self.agent = self._new_agent(self.provider, session)
        return session

    def switch_model(self, model: Model) -> None:
        current_api_type = self._current_provider_api_type()
        current_provider = (
            self.provider.config.provider or self.model_provider
            if self.provider
            else self.model_provider
        )
        target_api_type, target_base_url = self._model_api_and_base_url(model.id, model.provider)
        current_base_url = self.provider.config.base_url if self.provider else None
        base_url_changed = (current_base_url or "").rstrip("/") != (target_base_url or "").rstrip(
            "/"
        )
        provider_changed = current_provider != model.provider
        replacement_provider: BaseProvider | None = None

        if target_api_type != current_api_type or provider_changed or base_url_changed:
            provider_config = self._provider_config(
                model=model.id,
                provider=model.provider,
                base_url=target_base_url,
                session_id=self.session.id if self.session else None,
            )
            replacement_provider = create_provider(target_api_type, provider_config)

        if replacement_provider is not None:
            self.provider = replacement_provider
        elif self.provider:
            self.provider.config.model = model.id
            self.provider.config.base_url = target_base_url
            self.provider.config.max_tokens = get_max_tokens(model.id)
            self.provider.config.provider = model.provider

        self.model = model.id
        self.model_provider = model.provider

        if self.session:
            self.session.set_model(model.provider, model.id, target_base_url)
        if self.agent and self.provider:
            self.agent.provider = self.provider
        self._wire_read_tool_image_routing()

    def set_thinking_level(self, level: str) -> None:
        if self.provider is None:
            return
        self.provider.set_thinking_level(level)
        self.thinking_level = level
        if self.session:
            self.session.set_thinking_level(level)

    def load_session(self, session_path: str | Path) -> Session:
        session = Session.load(session_path)
        model = self.model
        model_provider = self.model_provider
        provider = self.provider
        thinking_level = session.thinking_level

        model_info = session.model
        if model_info:
            model_provider, model, session_base_url = model_info
            restored_model = get_model(model, model_provider)

            if restored_model:
                _, resolved_base_url = self._model_api_and_base_url(model, model_provider)
                restored_base_url = self.explicit_base_url or session_base_url or resolved_base_url
                current_api_type = self._current_provider_api_type()
                if provider is None or restored_model.api != current_api_type:
                    provider_config = self._provider_config(
                        model=model,
                        provider=model_provider,
                        base_url=restored_base_url,
                        thinking_level=thinking_level,
                        session_id=session.id,
                    )
                    provider = create_provider(restored_model.api, provider_config)
            elif provider is None:
                api_type, resolved_base_url = self._model_api_and_base_url(model, model_provider)
                restored_base_url = self.explicit_base_url or session_base_url or resolved_base_url
                provider_config = self._provider_config(
                    model=model,
                    provider=model_provider,
                    base_url=restored_base_url,
                    thinking_level=thinking_level,
                    session_id=session.id,
                )
                provider = create_provider(api_type, provider_config)
            else:
                restored_base_url = (
                    self.explicit_base_url or session_base_url or provider.config.base_url
                )
        else:
            restored_base_url = None

        if provider:
            valid_levels = provider.thinking_levels
            if valid_levels and thinking_level not in valid_levels:
                thinking_level = valid_levels[0]

        # Commit only after all provider construction/validation above has succeeded.
        self.session = session
        self.model = model
        self.model_provider = model_provider
        self.thinking_level = thinking_level
        self.provider = provider

        if model_info and self.provider:
            self.provider.config.model = model
            if restored_base_url:
                self.provider.config.base_url = restored_base_url
            self.provider.config.max_tokens = get_max_tokens(model)
            self.provider.config.provider = model_provider
            self.provider.config.session_id = session.id

        if self.provider:
            self.provider.set_thinking_level(thinking_level)
            self.agent = self._new_agent(self.provider, session)
        elif self.agent is not None:
            self.agent.session = session

        self._wire_read_tool_image_routing()
        return session

    def navigate_tree(self, entry_id: str) -> TreeNavigationResult:
        if self.session is None:
            raise RuntimeError("Agent not initialized")
        entry = self.session.get_entry(entry_id)
        if entry is None:
            raise ValueError(f"Entry not found: {entry_id}")

        editor_text: str | None = None
        if isinstance(entry, MessageEntry) and isinstance(entry.message, UserMessage):
            self.session.move_to(entry.parent_id)
            content = entry.message.content
            if isinstance(content, str):
                editor_text = content
            else:
                editor_text = "".join(
                    part.text for part in content if isinstance(part, TextContent)
                )
        elif isinstance(entry, CustomMessageEntry):
            self.session.move_to(entry.parent_id)
            editor_text = entry.content
        else:
            self.session.move_to(entry_id)

        if self.agent is not None:
            self.agent.session = self.session
        self._sync_provider_session_id()
        return TreeNavigationResult(editor_text=editor_text)

    def prepare_for_run(self) -> Agent | None:
        if self.provider is None or self.session is None:
            return None
        if self.agent is None:
            self.agent = self._new_agent(self.provider, self.session)

        model_info = get_model(self.model, self.model_provider)
        self.agent.provider = self.provider
        self.agent.session = self.session
        self.agent.tools = self.tools
        self.agent.config.context_window = model_info.context_window if model_info else None
        self.agent.config.max_output_tokens = model_info.max_tokens if model_info else None
        self._wire_read_tool_image_routing()
        return self.agent

    def reload_context(self) -> None:
        if self.agent is not None:
            self.agent.reload_context()
            self.context = self.agent.context
        else:
            self.context = Context.load(self.cwd)

    def latest_assistant_usage_tokens(self) -> int:
        measured = self._last_usage_entry()
        if measured is None:
            return 0
        entry, usage = measured
        total = (
            usage.input_tokens
            + usage.output_tokens
            + usage.cache_read_tokens
            + usage.cache_write_tokens
        )
        if entry.id == self._redaction_saved_usage_entry_id:
            return max(0, total - self._redaction_saved_tokens)
        return total

    def _last_usage_entry(self) -> tuple[MessageEntry, Usage] | None:
        if self.session is None:
            return None
        for entry in reversed(self.session.active_entries):
            if isinstance(entry, MessageEntry) and isinstance(entry.message, AssistantMessage):
                usage = entry.message.usage
                if usage is None:
                    continue
                return entry, usage
        return None

    def _note_redaction_savings(self, tokens: int) -> None:
        """Record context-token savings from an in-window redaction pass.

        Redaction (tool/vision compaction) shrinks what the provider replays,
        but the reported usage only reflects that after the next turn. Fill
        estimates that read ``latest_assistant_usage_tokens`` (the LATER
        skip threshold, remote context awareness) subtract these savings
        until a newer measurement arrives — savings are stamped with the
        usage entry they modify, so they never outlive it.
        """
        if tokens <= 0:
            return
        measured = self._last_usage_entry()
        if measured is None:
            return
        entry, _usage = measured
        if entry.id == self._redaction_saved_usage_entry_id:
            self._redaction_saved_tokens += tokens
        else:
            self._redaction_saved_usage_entry_id = entry.id
            self._redaction_saved_tokens = tokens

    def run_later_compactions(
        self,
    ) -> tuple[ToolCompactionResult | None, VisionCompactionResult | None]:
        """Idle-time (LATER pulse) tool/vision compaction — the cache-cold trigger.

        Runs the compactions whose ``trigger = "later"`` down to their
        ``keep_last`` while agent and user are idle: the prompt cache is
        already cold there, and the next request re-establishes it on the
        smaller window. During operation nothing is rewritten, so the cache
        stays warm — the whole point of deferring past the per-request
        trigger. Results are None for compactions that are disabled or
        scheduled elsewhere ("request" / "warning").
        """
        from . import config as kon_config
        from .core.tool_compaction import estimate_redaction_tokens

        tool_result: ToolCompactionResult | None = None
        vision_result: VisionCompactionResult | None = None
        if self.session is None:
            return tool_result, vision_result

        tc = kon_config.tool_compaction
        if tc.trigger == "later" and tc.max_chars > 0:
            tool_result = self.session.compact_tools(
                keep_last=tc.keep_last, min_chars=tc.min_chars, limit=tc.max_chars, reason="later"
            )
        vc = kon_config.vision
        if vc.trigger == "later" and vc.max_images > 0:
            vision_result = self.session.compact_vision(
                keep_last=vc.keep_last, limit=vc.max_images, reason="later"
            )

        savings = estimate_redaction_tokens(
            tool_result.chars_redacted if tool_result else 0,
            vision_result.redacted if vision_result else 0,
        )
        self._note_redaction_savings(savings)
        return tool_result, vision_result

    def current_window_usage_tokens(self) -> int:
        """Context tokens of the *active* window: the last assistant usage
        after the most recent boundary.

        Unlike :meth:`latest_assistant_usage_tokens` the scan stops at the
        boundary, so a freshly rotated window honestly reports 0 instead of
        the archived segment's stale usage — this is what remote context
        awareness (``eva ipc status``, boundary events) reports.
        """
        if self.session is None:
            return 0
        for entry in reversed(self.session.active_entries):
            if isinstance(entry, CompactionEntry):
                return 0
            if isinstance(entry, MessageEntry) and isinstance(entry.message, AssistantMessage):
                usage = entry.message.usage
                if usage is None:
                    continue
                return (
                    usage.input_tokens
                    + usage.output_tokens
                    + usage.cache_read_tokens
                    + usage.cache_write_tokens
                )
        return 0

    async def compact_now(self, lam: str | None = None) -> CompactionResult:
        """Manual LLM boundary (``/compact``, IPC compact, sleep stage 3).

        ``lam``: the sleep cycle's held Last Assistant Message
        — the curate turn's closing prose. When set (and non-blank), it is
        appended, labeled, to the summary before the boundary lands, so the
        next wake's prior tokens are EOD_SUM + LAM. Only the Sleep Cycle
        passes it: emergency (auto-overflow) compaction and plain manual
        compaction deliberately stay LAM-free — the graceful night train is
        where the handoff belongs.
        """
        if self.provider is None or self.session is None or self.agent is None:
            raise RuntimeError("Agent not initialized")

        tokens_before = self.latest_assistant_usage_tokens()
        summary_provider = self.get_compaction_provider() or self.provider
        from . import config as kon_config
        from .context.system import KEY_COMPACTION_MANUAL, system_prose

        summary = await self._build_summary(
            self.session.all_messages,
            summary_provider,
            self.agent.system_prompt,
            tokens_before=tokens_before,
            prompt=system_prose(
                KEY_COMPACTION_MANUAL, kon_config.compaction.manual_summary_prompt, self.cwd
            ).strip()
            or None,
        )
        if lam is not None:
            from .core.compaction import append_lam_block

            summary = append_lam_block(summary, lam)
        self.session.append_compaction(
            summary=summary,
            first_kept_entry_id=self.session.leaf_id or "",
            tokens_before=tokens_before,
        )
        # Layer B: manual boundary — re-evaluate settings from config.toml.
        self._on_compaction_boundary()
        return CompactionResult(tokens_before=tokens_before)

    def compact_vision_now(self, keep_last: int | None = None) -> VisionCompactionResult:
        """Manual vision compaction (``/compactvision``, ``eva ipc compactvision``).

        Redacts every image from the LLM view except the trailing
        ``keep_last`` (default: ``[vision].keep_last``). Unlike the automatic
        path this ignores ``[vision].max_images`` — the operator asked for it,
        so the limit is irrelevant. LLM-free and instantaneous.
        """
        if self.session is None:
            raise RuntimeError("No active session")
        from . import config as kon_config

        keep = kon_config.vision.keep_last if keep_last is None else max(0, keep_last)
        return self.session.compact_vision(
            keep_last=keep, limit=kon_config.vision.max_images, reason="manual"
        )

    def compact_tools_now(self, keep_last: int | None = None) -> ToolCompactionResult:
        """Manual tool call compaction (``/compacttools``, ``eva ipc compacttools``).

        Redacts every tool result from the LLM view except the trailing
        ``keep_last`` (default: ``[tool_compaction].keep_last``). Unlike the
        automatic path this ignores ``[tool_compaction].max_chars`` — the
        operator asked for it, so the limit is irrelevant. LLM-free and
        instantaneous.
        """
        if self.session is None:
            raise RuntimeError("No active session")
        from . import config as kon_config

        keep = kon_config.tool_compaction.keep_last if keep_last is None else max(0, keep_last)
        return self.session.compact_tools(
            keep_last=keep,
            min_chars=kon_config.tool_compaction.min_chars,
            limit=kon_config.tool_compaction.max_chars,
            reason="manual",
        )

    def rotate_now(self, summary: str | None = None) -> CompactionResult:
        """Manual, LLM-free shard boundary (``/newshard``).

        Appends a compaction entry with an operator/agent-authored summary (or
        a stub) and lets the existing rotation machinery archive the current
        segment and rotate ``current.jsonl``. Makes **zero LLM calls**: the
        provider may be entirely unreachable (the provider-death escape
        hatch — compaction delegates can be dead too). The session id and the
        shard chain are preserved, so continuity survives the model swap.
        """
        if self.session is None:
            raise RuntimeError("No active session")
        if not self.session.active_entries:
            raise RuntimeError("No conversation to archive")
        if not self.session.has_entries_since_last_compaction:
            raise RuntimeError("Nothing new since the last boundary")

        text = (summary or "").strip() or ROTATION_STUB_SUMMARY
        tokens_before = self.latest_assistant_usage_tokens()
        self.session.append_compaction(
            summary=text,
            first_kept_entry_id=self.session.leaf_id or "",
            tokens_before=tokens_before,
            details={"manual": True, "reason": "newshard"},
        )
        # Layer B: the manual boundary is the provider-death runbook — adopt
        # whatever config.toml now says (model, thinking, system prompt),
        # rebuilding the provider if needed. Works with provider=None.
        self._on_compaction_boundary()
        # Continuation Recovery: when armed ([compaction].recovery_filename /
        # recovery_prose / recovery_prompt, or on_overflow = "rotate"), the
        # same synthetic recovery message the auto-rotate path injects lands
        # here too — recovery-file read-back, identity file, and the identity
        # trajectory (last N prose messages). Default config injects nothing
        # (upstream /newshard behavior is unchanged).
        if kon_config.compaction.recovery_armed:
            from .context.system import KEY_COMPACTION_RECOVERY, system_prose

            self.session.append_message(
                build_recovery_user_message(
                    recovery_filename=kon_config.compaction.recovery_filename,
                    recovery_prose=kon_config.compaction.recovery_prose,
                    recovery_prompt=system_prose(
                        KEY_COMPACTION_RECOVERY, kon_config.compaction.recovery_prompt, self.cwd
                    ),
                    messages=self.session.all_messages,
                )
            )
            recovery_injected = True
        else:
            recovery_injected = False
        return CompactionResult(tokens_before=tokens_before, recovery_injected=recovery_injected)

    def _on_compaction_boundary(self) -> None:
        """Layer B (PRD-002): settings re-evaluation at a compaction boundary.

        config.toml is reloaded from disk first (the Eva runbook edits it
        mid-process), the compaction-delegate cache is invalidated so the next
        compaction uses the fresh ``[compaction]`` section, and — when
        ``[sessions].reevaluate = "boundary"`` — the configured model, thinking
        level and system prompt are adopted for the next window. Called from
        inside the agent loop (auto-overflow) and from ``compact_now`` /
        ``rotate_now``; must never raise.
        """
        # The boundary itself (summary + rotation) has already landed;
        # settings re-evaluation is best-effort and must not kill the run.
        with contextlib.suppress(Exception):
            self._do_boundary_reevaluation()

    def _do_boundary_reevaluation(self) -> None:
        from . import config as kon_config
        from .config import reload_config

        reload_config()

        # The delegate is resolved lazily from config and cached; a boundary
        # is the right moment to forget it (the config may have just changed).
        self._compaction_provider_built = False
        self._compaction_provider = None

        if self.persona:
            # A persona's route and identity are pinned for this run (its own
            # [personas.<name>] section, not [llm]): re-adopting the main
            # defaults here would silently rewrite the persona into the main
            # model/prompt mid-run. Config edits land at the NEXT dispatch —
            # each dispatch re-resolves the persona, the same way CRON.md is
            # re-parsed on every poll.
            return

        if kon_config.sessions.reevaluate != "boundary":
            return
        session = self.session
        if session is None:
            return

        context = Context.load(self.cwd)
        self.context = context

        llm = kon_config.llm
        cfg_model = (llm.default_model or "").strip()
        cfg_provider = (llm.default_provider or "").strip() or None
        cfg_thinking = (llm.default_thinking_level or "").strip() or "high"
        if llm.default_api_key:
            # Adopt a (possibly new) config key; clearing one needs a restart.
            self.api_key = llm.default_api_key

        if cfg_model:
            api_type, resolved_base = self._model_api_and_base_url(cfg_model, cfg_provider)
            effective_base = self.explicit_base_url or resolved_base
            current = session.model
            target_provider = cfg_provider or (current[0] if current else "openai")

            provider_cfg = self.provider.config if self.provider is not None else None
            needs_swap = provider_cfg is None or (
                provider_cfg.provider,
                provider_cfg.model,
                provider_cfg.base_url,
            ) != (target_provider, cfg_model, effective_base)

            new_provider = None
            if needs_swap:
                provider_config = self._provider_config(
                    model=cfg_model,
                    provider=target_provider,
                    base_url=effective_base,
                    thinking_level=cfg_thinking,
                    session_id=session.id,
                )
                try:
                    new_provider = create_provider(api_type, provider_config)
                except ValueError:
                    # Cannot build the configured model's provider (auth,
                    # unknown api). Keep the current provider and session
                    # settings — safer than recording a model we cannot run.
                    return

            if current is None or (current[0], current[1]) != (target_provider, cfg_model):
                session.set_model(target_provider, cfg_model, effective_base)

            if new_provider is not None:
                valid_levels = new_provider.thinking_levels
                if valid_levels and cfg_thinking not in valid_levels:
                    cfg_thinking = valid_levels[0]
                    new_provider.set_thinking_level(cfg_thinking)
                self.provider = new_provider
                self.model = cfg_model
                self.model_provider = target_provider
                if self.agent is not None:
                    self.agent.provider = new_provider
                else:
                    self.agent = self._new_agent(new_provider, session, context)
                self._sync_provider_session_id()
                self._wire_read_tool_image_routing()

        if cfg_thinking != session.thinking_level:
            session.set_thinking_level(cfg_thinking)
        self.thinking_level = session.thinking_level

        # Fresh system prompt for the new window: rebuild context (AGENTS.md,
        # skills) and persist it into current.jsonl's header so resume agrees
        # with what this window is actually running. Shards keep their own
        # headers (what those windows ran).
        if self.agent is not None:
            self.agent.reload_context()
            fresh_prompt = self.agent.system_prompt
        else:
            fresh_prompt = build_system_prompt(self.cwd, context, tools=self.tools)
        session.refresh_system_prompt(fresh_prompt)

    async def _build_summary(
        self,
        messages: list[Message],
        provider: BaseProvider,
        system_prompt: str | None,
        tokens_before: int = 0,
        prompt: str | None = None,
    ) -> str:
        """Build a compaction summary via the durable retry ladder.

        Delegates to ``core.compaction.build_summary``: single call → chunked
        reduction → fine chunked reduction → deterministic stub. Never
        raises (short of cancellation), so manual ``/compact`` and IPC
        compaction always land a boundary.
        """
        from . import config as kon_config

        if self.agent is None:
            raise RuntimeError("Agent not initialized")

        # Sizing follows the SUMMARISER (delegate manifest), not the main
        # model () — same resolution as the auto path.
        context_window, provider_max_tokens = self.agent.summariser_limits()
        summariser_model, summariser_base_url = self.agent.summariser_identity()
        outcome = await build_summary(
            messages,
            provider,
            system_prompt=system_prompt,
            cancel_event=None,
            token_cap=kon_config.compaction.summary_input_token_cap,
            max_tokens=None,
            prompt=prompt,
            tool_result_char_cap=kon_config.compaction.summary_tool_result_chars,
            context_window=context_window,
            provider_max_tokens=provider_max_tokens,
            stub_fallback=kon_config.compaction.stub_fallback,
            summariser_model=summariser_model,
            summariser_base_url=summariser_base_url,
        )
        return outcome.text

    async def create_handoff(self, query: str) -> HandoffResult:
        if self.provider is None or self.session is None or self.agent is None:
            raise RuntimeError("Agent not initialized")

        source_session = self.session
        prompt = await generate_handoff_prompt(
            source_session.all_messages,
            self.provider,
            system_prompt=self.agent.system_prompt,
            query=query,
        )

        source_session_id = source_session.id
        new_session = self.create_session()
        new_session.append_custom_message(
            "handoff_backlink",
            f"Handoff from {source_session_id[:8]}",
            display=False,
            details={"target_session_id": source_session_id, "query": query},
        )
        source_session.append_custom_message(
            "handoff_forward_link",
            f"Handoff to {new_session.id[:8]}",
            display=False,
            details={"target_session_id": new_session.id, "query": query},
        )

        new_session.ensure_persisted()
        source_session.ensure_persisted()

        self.session = new_session
        self._sync_provider_session_id()
        if self.agent is not None:
            self.agent.session = new_session

        return HandoffResult(prompt=prompt, source_session=source_session, new_session=new_session)


def context_fill_percent(runtime: Any) -> float:
    """Context window fill estimate as a percentage (0.0 when unknown).

    Latest assistant usage against the agent's context window (the global
    default when the runtime's agent declares none) — the same number a
    compaction reports as ``tokens_before``. Shared by the fill-gated
    skips: LATER pulses (``later.skip_later_crons``) and cron-driven
    compaction (``compaction.cron_fill_skip``). Duck-typed on the runtime
    so test fakes only need ``latest_assistant_usage_tokens``.
    """
    used = runtime.latest_assistant_usage_tokens()
    window = 0
    agent = getattr(runtime, "agent", None)
    if agent is not None:
        window = getattr(agent.config, "context_window", 0) or 0
    if not window:
        window = kon_config.agent.default_context_window
    if window <= 0:
        return 0.0
    return (used / window) * 100.0
