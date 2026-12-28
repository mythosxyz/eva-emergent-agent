"""The LLM parameter manifest — catalog, host dialects, and resolution.

 (the smoking gun behind the manifest): the durable context
engine sized its summarisation request against the MAIN model's window while
sending it to a DELEGATE whose host has its own arithmetic — DeepInfra counts
input+output against one combined 1,048,576 cap for DeepSeek-V4-Flash-0731
(the exact 400 the deployment hit: "at most 1048576 combined input and output
tokens"). The manifest resolves a configured model REFERENCE (catalog id,
router alias, host-prefixed id) to the parameters the engine must size
against. Under test here:

- exact catalog ids resolve (glm-5.3-flash: 1M decimal window, 131072 out);
- the DeepInfra DeepSeek dialect resolves the measured combined budget —
  for the house delegate refs across their spellings;
- router aliases resolve via catalog-id-as-substring;
- unknown references return None (historic fallback, never a guess);
- effective_window prefers the combined budget (summary_max_tokens' formula
  IS the combined formula);
- a combined-budget window actually binds the output clamp (the deployment's
  arithmetic returns 4,449, not 16,384);
- the loop sizes by the summariser: a delegate with a smaller effective
  window changes the clamp even when the main model is 1M-class.
"""

from __future__ import annotations

import pytest

from kon import reset_config
from kon.core.compaction import summary_max_tokens
from kon.llm.base import ProviderConfig
from kon.llm.manifest import ModelParams, resolve_model_params
from kon.loop import Agent, AgentConfig
from kon.session import Session


@pytest.fixture(autouse=True)
def _clean_config():
    reset_config()
    yield
    reset_config()


# ---------------------------------------------------------------------------
# Catalog resolution
# ---------------------------------------------------------------------------


def test_exact_catalog_id_resolves():
    params = resolve_model_params("glm-5.3-flash")
    assert params is not None
    assert params.source == "catalog"
    assert params.context_window == 1_000_000
    assert params.max_output_tokens == 131_072
    assert params.combined_budget is None
    assert params.effective_window == 1_000_000


def test_catalog_id_under_host_prefix_resolves():
    params = resolve_model_params("my-proxy/glm-5.3-flash")
    assert params is not None
    assert params.source == "catalog"
    assert params.effective_window == 1_000_000


# ---------------------------------------------------------------------------
# The DeepInfra DeepSeek dialect — the measured smoking gun
# ---------------------------------------------------------------------------


def test_house_delegate_ref_resolves_the_deepinfra_dialect():
    # The exact ref in every fleet seat + the deployment's [compaction].model.
    params = resolve_model_params("deepinfra-deepseek-ai-deepseek-v4-flash-0731")
    assert params is not None
    assert params.source == "dialect"
    assert params.combined_budget == 1_048_576
    assert params.max_output_tokens == 384_000
    assert params.effective_window == 1_048_576
    assert any("1048576" in note for note in params.notes)


def test_pi_fleet_prefixed_ref_resolves_the_same_dialect():
    params = resolve_model_params("my-proxy/deepinfra-deepseek-ai-deepseek-v4-flash-0731")
    assert params is not None
    assert params.source == "dialect"
    assert params.combined_budget == 1_048_576


def test_upstream_id_spelling_resolves_the_same_dialect():
    params = resolve_model_params("deepinfra/deepseek-ai/DeepSeek-V4-Flash-0731")
    assert params is not None
    assert params.source == "dialect"
    assert params.combined_budget == 1_048_576


def test_dialect_is_case_insensitive():
    params = resolve_model_params("DeepInfra-DeepSeek-AI-DeepSeek-V4-Flash-0731")
    assert params is not None
    assert params.source == "dialect"


def test_deepinfra_without_deepseek_does_not_match_the_dialect():
    assert resolve_model_params("deepinfra/some-other-model") is None


def test_deepseek_without_deepinfra_does_not_match_the_dialect():
    # 4.1 free variants etc are NOT measured — must not inherit the numbers.
    assert resolve_model_params("opencode-zen-deepseek-v4.1-flash-free") is None


# ---------------------------------------------------------------------------
# Router aliases via catalog substring
# ---------------------------------------------------------------------------


def test_router_alias_resolves_via_catalog_substring():
    params = resolve_model_params("my-relay-glm-5.3-flash")
    assert params is not None
    assert params.source == "catalog-substring"
    assert params.effective_window == 1_000_000
    assert params.max_output_tokens == 131_072


def test_unknown_reference_returns_none():
    assert resolve_model_params("totally-unknown-model") is None
    assert resolve_model_params("") is None
    assert resolve_model_params(None) is None
    assert resolve_model_params("   ") is None


# ---------------------------------------------------------------------------
# effective_window + the clamp (the deployment's arithmetic)
# ---------------------------------------------------------------------------


def test_combined_budget_binds_the_clamp():
    # the deployment's exact arithmetic through the DIALECT window: 1,048,576 -
    # 1,043,871 input - 256 margin = 4,449 output (not 16,384 — the 400).
    assert summary_max_tokens(1_048_576, 1_043_871, 384_000) == 4_449


def test_effective_window_property_prefers_combined_budget():
    p = ModelParams(
        model_ref="x", source="dialect", context_window=2_000_000, combined_budget=1_048_576
    )
    assert p.effective_window == 1_048_576


# ---------------------------------------------------------------------------
# The loop sizes by the summariser
# ---------------------------------------------------------------------------


class _RefProvider:
    """Minimal stand-in carrying just the config the limits need."""

    def __init__(self, model: str, max_tokens: int = 16_384):
        self.config = ProviderConfig(model=model, max_tokens=max_tokens)


def _agent(main_ref: str, delegate_ref: str | None) -> Agent:
    session = Session.in_memory()
    main = _RefProvider(main_ref)
    delegate = _RefProvider(delegate_ref) if delegate_ref else None
    return Agent(
        main,  # type: ignore[arg-type]
        tools=[],
        session=session,
        config=AgentConfig(context_window=1_000_000, max_output_tokens=131_072),
        compaction_provider=delegate,  # type: ignore[arg-type]
    )


def test_delegate_limits_win_over_main_model_limits():
    agent = _agent("glm-5.3-flash", "deepinfra-deepseek-ai-deepseek-v4-flash-0731")
    window, max_out = agent.summariser_limits()
    # The delegate's combined budget, NOT the main model's 1M decimal window.
    assert window == 1_048_576
    assert max_out == 384_000


def test_main_provider_limits_when_no_delegate():
    agent = _agent("glm-5.3-flash", None)
    window, max_out = agent.summariser_limits()
    assert window == 1_000_000
    assert max_out == 131_072


def test_unknown_refs_fall_back_to_configured_values():
    agent = _agent("totally-unknown-model", None)
    window, max_out = agent.summariser_limits()
    assert window == 1_000_000  # AgentConfig.context_window
    assert max_out == 16_384  # the provider config's max_tokens


def test_operator_pins_beat_the_manifest():
    from kon import get_config

    agent = _agent("glm-5.3-flash", "deepinfra-deepseek-ai-deepseek-v4-flash-0731")
    get_config().compaction.context_window = 500_000
    get_config().compaction.max_output_tokens = 8_192
    window, max_out = agent.summariser_limits()
    assert window == 500_000
    assert max_out == 8_192


def test_summariser_identity_reports_the_delegate():
    agent = _agent("glm-5.3-flash", "deepinfra-deepseek-ai-deepseek-v4-flash-0731")
    model, base_url = agent.summariser_identity()
    assert model == "deepinfra-deepseek-ai-deepseek-v4-flash-0731"
    assert base_url == ""


def test_summariser_identity_falls_back_to_main():
    agent = _agent("glm-5.3-flash", None)
    model, _ = agent.summariser_identity()
    assert model == "glm-5.3-flash"
