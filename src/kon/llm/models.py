"""
Manually maintained model catalog.

Add models here as needed. Each model defines its capabilities,
API type, and any special handling (e.g., vision fallback model).
"""
# TODO: should use something like https://github.com/anomalyco/models.dev in future

from dataclasses import dataclass
from enum import Enum

DEFAULT_MAX_TOKENS = 16384


class ApiType(Enum):
    OPENAI_COMPLETIONS = "openai-completions"
    OPENAI_RESPONSES = "openai-responses"
    OPENAI_CODEX_RESPONSES = "openai-codex-responses"
    XAI_RESPONSES = "xai-responses"
    ANTHROPIC_COPILOT = "anthropic-copilot"
    AZURE_AI_FOUNDRY = "azure-ai-foundry"
    GITHUB_COPILOT = "github-copilot"
    GITHUB_COPILOT_RESPONSES = "github-copilot-responses"


@dataclass
class Model:
    id: str  # Model ID (e.g., "glm-5.3", "claude-opus-4.6")
    provider: str  # "openai", "zhipu", "github-copilot", "openai-codex"
    api: ApiType  # Which API format to use
    base_url: str  # API endpoint
    max_tokens: int  # Max output tokens
    supports_images: bool  # Native vision support
    supports_thinking: bool  # Reasoning/thinking support
    context_window: int | None = None  # Max context (None = use config default)
    vision_model: str | None = None  # Fallback vision model if no native support
    uses_responses_lite: bool = False  # Codex Responses Lite request contract


MODELS: dict[str, Model] = {
    # ZhiPu models
    "glm-5.3": Model(
        id="glm-5.3",
        provider="zhipu",
        api=ApiType.OPENAI_COMPLETIONS,
        base_url="https://api.z.ai/api/coding/paas/v4",
        max_tokens=131072,
        supports_images=False,
        supports_thinking=True,
        context_window=1000000,
    ),
    # First native multimodal GLM-5 (image/video/file input), 1M context.
    # Thinking is always on server-side (thinking.type only accepts "enabled").
    # Window is the conservative decimal reading of "1M": under the 2^20
    # interpretation we simply compact ~4% early; over it we would 422.
    "glm-5.3-flash": Model(
        id="glm-5.3-flash",
        provider="zhipu",
        api=ApiType.OPENAI_COMPLETIONS,
        base_url="https://api.z.ai/api/coding/paas/v4",
        max_tokens=131072,
        supports_images=True,
        supports_thinking=True,
        context_window=1_000_000,
    ),
    # DeepSeek models (OpenAI-compatible Chat Completions API)
    "deepseek-flash": Model(
        id="deepseek-flash",
        provider="deepseek",
        api=ApiType.OPENAI_COMPLETIONS,
        base_url="https://api.deepseek.com",
        max_tokens=384000,
        supports_images=True,
        supports_thinking=True,
        context_window=1000000,
    ),
    "deepseek-v4-pro": Model(
        id="deepseek-v4-pro",
        provider="deepseek",
        api=ApiType.OPENAI_COMPLETIONS,
        base_url="https://api.deepseek.com",
        max_tokens=384000,
        supports_images=False,
        supports_thinking=True,
        context_window=1000000,
    ),
    # xAI models (Grok/X subscription OAuth via Responses API)
    "grok-4.6": Model(
        id="grok-4.6",
        provider="xai",
        api=ApiType.XAI_RESPONSES,
        base_url="https://api.x.ai/v1",
        max_tokens=500000,
        supports_images=True,
        supports_thinking=True,
        context_window=500000,
    ),
    # GitHub Copilot models - Claude (uses Anthropic Messages API for thinking support)
    "claude-sonnet-4.6-copilot": Model(
        id="claude-sonnet-4.6",
        provider="github-copilot",
        api=ApiType.ANTHROPIC_COPILOT,
        base_url="https://api.individual.githubcopilot.com",
        max_tokens=8192 * 2,
        supports_images=True,
        supports_thinking=True,
    ),
    "claude-opus-4.6-copilot": Model(
        id="claude-opus-4.6",
        provider="github-copilot",
        api=ApiType.ANTHROPIC_COPILOT,
        base_url="https://api.individual.githubcopilot.com",
        max_tokens=8192 * 2,
        supports_images=True,
        supports_thinking=True,
    ),
    # GitHub Copilot models - GPT/Codex (uses OpenAI Responses API)
    "gpt-5.6-sol-copilot": Model(
        id="gpt-5.6-sol",
        provider="github-copilot",
        api=ApiType.GITHUB_COPILOT_RESPONSES,
        base_url="https://api.individual.githubcopilot.com",
        max_tokens=8192 * 2,
        supports_images=True,
        supports_thinking=True,
        context_window=372000,
    ),
    "gpt-5.6-terra-copilot": Model(
        id="gpt-5.6-terra",
        provider="github-copilot",
        api=ApiType.GITHUB_COPILOT_RESPONSES,
        base_url="https://api.individual.githubcopilot.com",
        max_tokens=8192 * 2,
        supports_images=True,
        supports_thinking=True,
        context_window=372000,
    ),
    "gpt-5.6-luna-copilot": Model(
        id="gpt-5.6-luna",
        provider="github-copilot",
        api=ApiType.GITHUB_COPILOT_RESPONSES,
        base_url="https://api.individual.githubcopilot.com",
        max_tokens=8192 * 2,
        supports_images=True,
        supports_thinking=True,
        context_window=372000,
    ),
    "gpt-5.5-copilot": Model(
        id="gpt-5.5",
        provider="github-copilot",
        api=ApiType.GITHUB_COPILOT_RESPONSES,
        base_url="https://api.individual.githubcopilot.com",
        max_tokens=8192 * 2,
        supports_images=True,
        supports_thinking=True,
    ),
    # OpenAI Codex OAuth models (ChatGPT Plus/Pro subscription)
    "gpt-5.6-sol": Model(
        id="gpt-5.6-sol",
        provider="openai-codex",
        api=ApiType.OPENAI_CODEX_RESPONSES,
        base_url="https://chatgpt.com/backend-api",
        max_tokens=8192 * 2,
        supports_images=True,
        supports_thinking=True,
        context_window=372000,
        uses_responses_lite=True,
    ),
    "gpt-5.6-terra": Model(
        id="gpt-5.6-terra",
        provider="openai-codex",
        api=ApiType.OPENAI_CODEX_RESPONSES,
        base_url="https://chatgpt.com/backend-api",
        max_tokens=8192 * 2,
        supports_images=True,
        supports_thinking=True,
        context_window=372000,
        uses_responses_lite=True,
    ),
    "gpt-5.6-luna": Model(
        id="gpt-5.6-luna",
        provider="openai-codex",
        api=ApiType.OPENAI_CODEX_RESPONSES,
        base_url="https://chatgpt.com/backend-api",
        max_tokens=8192 * 2,
        supports_images=True,
        supports_thinking=True,
        context_window=372000,
        uses_responses_lite=True,
    ),
    "gpt-5.5": Model(
        id="gpt-5.5",
        provider="openai-codex",
        api=ApiType.OPENAI_CODEX_RESPONSES,
        base_url="https://chatgpt.com/backend-api",
        max_tokens=8192 * 2,
        supports_images=True,
        supports_thinking=True,
    ),
    # Azure AI Foundry models (Anthropic via Azure)
    "claude-sonnet-4.6-azure": Model(
        id="claude-sonnet-4.6",
        provider="azure-ai-foundry",
        api=ApiType.AZURE_AI_FOUNDRY,
        base_url="",  # resolved from AZURE_AI_FOUNDRY_BASE_URL env var
        max_tokens=8192 * 2,
        supports_images=True,
        supports_thinking=True,
    ),
    "claude-opus-4.6-azure": Model(
        id="claude-opus-4.6",
        provider="azure-ai-foundry",
        api=ApiType.AZURE_AI_FOUNDRY,
        base_url="",  # resolved from AZURE_AI_FOUNDRY_BASE_URL env var
        max_tokens=8192 * 2,
        supports_images=True,
        supports_thinking=True,
    ),
    # Azure AI Foundry - Opus 4.7
    "claude-opus-4.7-azure": Model(
        id="claude-opus-4.7",
        provider="azure-ai-foundry",
        api=ApiType.AZURE_AI_FOUNDRY,
        base_url="",  # resolved from AZURE_AI_FOUNDRY_BASE_URL env var
        max_tokens=8192 * 2,
        supports_images=True,
        supports_thinking=True,
    ),
}


def get_model(model_id: str, provider: str | None = None) -> Model | None:
    if provider:
        for model in MODELS.values():
            if model.id == model_id and model.provider == provider:
                return model

    direct = MODELS.get(model_id)
    if direct:
        return direct

    for model in MODELS.values():
        if model.id == model_id:
            return model

    return None


def get_all_models() -> list[Model]:
    return list(MODELS.values())


def get_models_by_provider(provider: str) -> list[Model]:
    return [m for m in MODELS.values() if m.provider == provider]


def resolve_catalog_entry(model_id: str) -> Model | None:
    """Resolve a model reference to a catalog entry, alias-tolerant.

    Resolution order (mirrors kon.llm.manifest.resolve_model_params):
    1. exact id;
    2. the id after the last ``/`` ("host/glm-5.3-flash" prefixes);
    3. the longest catalog id contained in the reference — router aliases
       wrap catalog ids ("my-relay-glm-5.3-flash" contains
       "glm-5.3-flash").

    An unresolved reference returns ``None`` — callers keep their own
    fallback. This exists because the seats configure ROUTER ALIASES as
    their model id: the request rides the router fine, but any exact-match
    catalog lookup misses, and the caller silently falls back to defaults
    that do not describe the underlying model.
    """
    if not model_id or not model_id.strip():
        return None
    ref = model_id.strip()
    ref_lower = ref.lower()

    tail = ref_lower.rsplit("/", 1)[-1]
    for candidate in (ref_lower, tail):
        entry = MODELS.get(candidate)
        if entry is not None:
            return entry

    best: tuple[int, Model] | None = None
    for model_id_cat, entry in MODELS.items():
        cat_lower = model_id_cat.lower()
        if cat_lower in ref_lower and (best is None or len(model_id_cat) > best[0]):
            best = (len(model_id_cat), entry)
    return best[1] if best is not None else None


def get_max_tokens(model_id: str) -> int:
    """The per-request output cap for ``model_id``.

    Alias-tolerant (see resolve_catalog_entry): a router alias that wraps a
    catalog id carries that model's cap, not the conservative default. The
    default fallback (16,384) silently truncated whole-file writes — a
    ~200-line MEMORY curation streamed as tool-call arguments cannot fit
    (a seat's night-72 curate died at exactly 16,384 output
    tokens, stop_reason=length, mid-write).
    """
    model = resolve_catalog_entry(model_id)
    return model.max_tokens if model else DEFAULT_MAX_TOKENS
