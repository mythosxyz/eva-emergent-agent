"""Tests for the compaction delegate improvements.

Covers:
- llm.default_api_key field works for the main LLM
- Delegate api_key resolution prefers llm.default_api_key before placeholder
- Delegate thinking_level defaults to "none" (the source of the DeepInfra 400)
- compaction.thinking_level config field is honoured
"""

from __future__ import annotations

from kon import get_config, reset_config


def test_llm_default_api_key_field_exists():
    """The main LLM config supports an api_key field."""
    reset_config()
    cfg = get_config()
    assert hasattr(cfg.llm, "default_api_key")
    assert cfg.llm.default_api_key == ""  # default empty


def test_llm_default_api_key_can_be_set(monkeypatch):
    reset_config()
    cfg = get_config()
    monkeypatch.setattr(cfg.llm, "default_api_key", "sk-test-123")
    assert get_config().llm.default_api_key == "sk-test-123"


def test_compaction_thinking_level_field_default_empty():
    reset_config()
    cfg = get_config()
    assert cfg.compaction.thinking_level == ""


# -----------------------------------------------------------------------
# Delegate api_key resolution: prefer llm.default_api_key
# -----------------------------------------------------------------------


def test_delegate_api_key_prefers_llm_default_api_key(monkeypatch):
    """When compaction.api_key is empty, delegate falls back to llm.default_api_key
    BEFORE trying env vars or placeholder. This is what makes the DeepInfra
    "one key serves many models" pattern work."""
    reset_config()
    cfg = get_config()
    monkeypatch.setattr(cfg.llm, "default_api_key", "sk-deepinfra-main")
    monkeypatch.setattr(cfg.compaction, "model", "deepseek-ai/DeepSeek-V4-Flash")
    monkeypatch.setattr(cfg.compaction, "provider", "openai")
    monkeypatch.setattr(cfg.compaction, "api_key", "")  # delegate's api_key empty
    monkeypatch.setattr(cfg.compaction, "base_url", "https://api.deepinfra.com/v1/openai")
    # Even with OPENAI_API_KEY set in env, default_api_key should win
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")

    from kon.runtime import ConversationRuntime

    runtime = ConversationRuntime(
        cwd="/tmp",
        model="deepseek-ai/DeepSeek-V4-Flash",
        model_provider="openai",
        api_key=None,  # no CLI flag
        base_url="https://api.deepinfra.com/v1/openai",
        thinking_level="low",
        tools=[],
    )

    delegate = runtime.get_compaction_provider()
    assert delegate is not None
    assert delegate.config.api_key == "sk-deepinfra-main"


def test_delegate_api_key_uses_cli_flag_when_no_default_api_key(monkeypatch):
    """If llm.default_api_key is empty but the CLI flag passed a key, use that."""
    reset_config()
    cfg = get_config()
    monkeypatch.setattr(cfg.llm, "default_api_key", "")
    monkeypatch.setattr(cfg.compaction, "model", "deepseek-ai/DeepSeek-V4-Flash")
    monkeypatch.setattr(cfg.compaction, "provider", "openai")
    monkeypatch.setattr(cfg.compaction, "api_key", "")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("EVA_API_KEY", raising=False)
    monkeypatch.delenv("KON_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    from kon.runtime import ConversationRuntime

    runtime = ConversationRuntime(
        cwd="/tmp",
        model="deepseek-ai/DeepSeek-V4-Flash",
        model_provider="openai",
        api_key="sk-from-cli",
        base_url="https://api.deepinfra.com/v1/openai",
        thinking_level="low",
        tools=[],
    )

    delegate = runtime.get_compaction_provider()
    assert delegate is not None
    assert delegate.config.api_key == "sk-from-cli"


def test_delegate_api_key_uses_explicit_delegate_value(monkeypatch):
    """Explicit compaction.api_key always wins over fallbacks."""
    reset_config()
    cfg = get_config()
    monkeypatch.setattr(cfg.llm, "default_api_key", "sk-main")
    monkeypatch.setattr(cfg.compaction, "model", "deepseek-ai/DeepSeek-V4-Flash")
    monkeypatch.setattr(cfg.compaction, "provider", "openai")
    monkeypatch.setattr(cfg.compaction, "api_key", "sk-delegate-specific")
    monkeypatch.setattr(cfg.compaction, "base_url", "https://api.deepinfra.com/v1/openai")

    from kon.runtime import ConversationRuntime

    runtime = ConversationRuntime(
        cwd="/tmp",
        model="deepseek-ai/DeepSeek-V4-Flash",
        model_provider="openai",
        api_key="sk-from-cli",
        base_url="https://api.deepinfra.com/v1/openai",
        thinking_level="low",
        tools=[],
    )

    delegate = runtime.get_compaction_provider()
    assert delegate is not None
    assert delegate.config.api_key == "sk-delegate-specific"


# -----------------------------------------------------------------------
# Delegate thinking_level: defaults to "none"
# -----------------------------------------------------------------------


def test_delegate_thinking_level_defaults_to_none(monkeypatch):
    """Critical: most summarisation models (DeepSeek-V4-Flash, Gemma, etc)
    reject reasoning_effort with HTTP 400. Default to "none" unless the user
    explicitly configures a thinking-capable delegate."""
    reset_config()
    cfg = get_config()
    monkeypatch.setattr(cfg.compaction, "model", "deepseek-ai/DeepSeek-V4-Flash")
    monkeypatch.setattr(cfg.compaction, "provider", "openai")
    monkeypatch.setattr(cfg.compaction, "api_key", "sk-test")
    monkeypatch.setattr(cfg.compaction, "base_url", "https://api.deepinfra.com/v1/openai")
    monkeypatch.setattr(cfg.compaction, "thinking_level", "")  # default empty

    from kon.runtime import ConversationRuntime

    runtime = ConversationRuntime(
        cwd="/tmp",
        model="deepseek-ai/DeepSeek-V4-Flash",
        model_provider="openai",
        api_key="sk-test",
        base_url="https://api.deepinfra.com/v1/openai",
        thinking_level="high",  # main agent has thinking on
        tools=[],
    )

    delegate = runtime.get_compaction_provider()
    assert delegate is not None
    assert delegate.config.thinking_level == "none"


def test_delegate_thinking_level_explicit_override(monkeypatch):
    """If the user sets compaction.thinking_level, that value wins."""
    reset_config()
    cfg = get_config()
    monkeypatch.setattr(cfg.compaction, "model", "deepseek-ai/DeepSeek-V4-Flash")
    monkeypatch.setattr(cfg.compaction, "provider", "openai")
    monkeypatch.setattr(cfg.compaction, "api_key", "sk-test")
    monkeypatch.setattr(cfg.compaction, "base_url", "https://api.deepinfra.com/v1/openai")
    monkeypatch.setattr(cfg.compaction, "thinking_level", "low")

    from kon.runtime import ConversationRuntime

    runtime = ConversationRuntime(
        cwd="/tmp",
        model="deepseek-ai/DeepSeek-V4-Flash",
        model_provider="openai",
        api_key="sk-test",
        base_url="https://api.deepinfra.com/v1/openai",
        thinking_level="high",
        tools=[],
    )

    delegate = runtime.get_compaction_provider()
    assert delegate is not None
    assert delegate.config.thinking_level == "low"


# -----------------------------------------------------------------------
# DeepInfra integration smoke test (uses MockProvider for isolation)
# -----------------------------------------------------------------------


def test_deepinfra_pattern_resolves_correctly(monkeypatch):
    """The documented DeepInfra pattern in defaults/config.toml works:
    both main + delegate point at the same host, delegate inherits api_key."""
    reset_config()
    cfg = get_config()
    # Main LLM config
    monkeypatch.setattr(cfg.llm, "default_provider", "openai")
    monkeypatch.setattr(cfg.llm, "default_model", "deepseek-ai/GLM-5")
    monkeypatch.setattr(cfg.llm, "default_base_url", "https://api.deepinfra.com/v1/openai")
    monkeypatch.setattr(cfg.llm, "default_api_key", "key_xxx")
    # Delegate config
    monkeypatch.setattr(cfg.compaction, "model", "deepseek-ai/DeepSeek-V4-Flash")
    monkeypatch.setattr(cfg.compaction, "provider", "openai")
    monkeypatch.setattr(cfg.compaction, "base_url", "https://api.deepinfra.com/v1/openai")
    monkeypatch.setattr(cfg.compaction, "api_key", "")  # inherit

    from kon.runtime import ConversationRuntime

    runtime = ConversationRuntime(
        cwd="/tmp",
        model="deepseek-ai/GLM-5",
        model_provider="openai",
        api_key=None,  # let it pick up default_api_key
        base_url="https://api.deepinfra.com/v1/openai",
        thinking_level="low",
        tools=[],
    )

    delegate = runtime.get_compaction_provider()
    assert delegate is not None
    assert delegate.config.model == "deepseek-ai/DeepSeek-V4-Flash"
    assert delegate.config.api_key == "key_xxx"  # inherited
    assert delegate.config.thinking_level == "none"  # default for delegates


# -----------------------------------------------------------------------
# Regression: a seat's scenario (openai_compat = "none" + real key set)
# -----------------------------------------------------------------------


def test_openai_compat_none_does_not_short_circuit_real_api_key(monkeypatch):
    """Regression: when [llm.auth].openai_compat = "none" is set BUT a real
    key is also configured via llm.default_api_key, the delegate MUST use the
    real key, not "placeholder".

    This was a seat's bug: she had openai_compat = "none" AND default_api_key
    = "mykey" set. The delegate resolver short-circuited on "none" and
    returned "placeholder" → 401 from DeepInfra.
    """
    reset_config()
    cfg = get_config()
    monkeypatch.setattr(cfg.llm, "default_api_key", "mykey")
    monkeypatch.setattr(cfg.compaction, "model", "deepseek-ai/DeepSeek-V4-Flash")
    monkeypatch.setattr(cfg.compaction, "provider", "openai")
    monkeypatch.setattr(cfg.compaction, "base_url", "https://api.deepinfra.com/v1")
    monkeypatch.setattr(cfg.compaction, "api_key", "")  # inherit
    monkeypatch.setattr(cfg.compaction, "thinking_level", "")

    from kon.runtime import ConversationRuntime

    runtime = ConversationRuntime(
        cwd="/tmp",
        model="zai-org/GLM-5",
        model_provider="openai",
        api_key=None,
        base_url="https://api.deepinfra.com/v1",
        thinking_level="low",
        tools=[],
        openai_compat_auth_mode="none",  # a seat's setting
    )

    delegate = runtime.get_compaction_provider()
    assert delegate is not None
    assert delegate.config.api_key == "mykey"
    assert delegate.config.api_key != "placeholder"


def test_openai_compat_none_returns_placeholder_only_as_last_resort(monkeypatch):
    """When openai_compat = "none" AND no key is configured anywhere, the
    placeholder is still used (preserves existing local-llama behaviour)."""
    reset_config()
    cfg = get_config()
    monkeypatch.setattr(cfg.llm, "default_api_key", "")
    monkeypatch.setattr(cfg.compaction, "model", "deepseek-ai/DeepSeek-V4-Flash")
    monkeypatch.setattr(cfg.compaction, "provider", "openai")
    monkeypatch.setattr(cfg.compaction, "api_key", "")
    monkeypatch.setattr(cfg.compaction, "base_url", "http://localhost:8080/v1")
    for v in (
        "OPENAI_API_KEY",
        "DEEPSEEK_API_KEY",
        "EVA_API_KEY",
        "KON_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        monkeypatch.delenv(v, raising=False)

    from kon.runtime import ConversationRuntime

    runtime = ConversationRuntime(
        cwd="/tmp",
        model="some-local-model",
        model_provider="openai",
        api_key=None,
        base_url="http://localhost:8080/v1",
        thinking_level="low",
        tools=[],
        openai_compat_auth_mode="none",
    )

    delegate = runtime.get_compaction_provider()
    assert delegate is not None
    assert delegate.config.api_key == "placeholder"
