"""
LLM parameter manifest — the durable context engine's own model table.

kon's catalog (``kon.llm.models``) knows upstream vendor models by their
exact ids. But a compaction delegate is configured as a *reference* — a
router alias (``deepinfra-deepseek-ai-deepseek-v4-flash-0731``), a
host-prefixed id (``my-proxy/...``), or an upstream id with its org
(``deepseek-ai/DeepSeek-V4-Flash-0731``) — and the host the request actually
lands on has its OWN arithmetic: DeepInfra counts input+output against ONE
combined cap (1,048,576 for DeepSeek-V4-Flash-0731) no matter what the MAIN
model's window says. Sizing the summarisation request against the main
model's window while sending it to a delegate with a smaller combined budget
is exactly how the deployment's compaction 400'd: "This model configuration accepts
at most 1048576 combined input and output tokens ... asks for 16384 output
tokens" ( audit;  proved the delegate itself —
DeepInfra's DeepSeek — produced that error, byte-for-byte).

The manifest resolves a model reference into the parameters that matter for
request sizing:

- ``context_window`` — the model's total-token window;
- ``max_output_tokens`` — the per-request output cap;
- ``combined_budget`` — set when the host counts input+output against one
  cap; ``effective_window`` returns it because the output clamp
  (``summary_max_tokens``) is already the combined formula
  (output <= window - input - margin).

Resolution order in ``resolve_model_params``:

1. the built-in catalog, exact id match;
2. the dialect table (host patterns, first match wins);
3. the catalog by id-as-substring (router aliases wrap catalog ids, e.g.
   ``my-relay-glm-5.3-flash`` contains ``glm-5.3-flash``).

``None`` means "not in the manifest" — callers keep their historic fallback
(configured / main-model values), so an unknown reference never changes
behaviour. Dialect entries carry only MEASURED facts (host model metadata,
reproduced 400s, audit evidence); an entry that cannot cite its number does
not belong here. Operators can always pin the numbers explicitly via
``[compaction].context_window`` / ``[compaction].max_output_tokens``.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelParams:
    """Effective request-sizing parameters for a model reference."""

    model_ref: str
    source: str  # "catalog" | "catalog-substring" | "dialect"
    context_window: int | None = None
    max_output_tokens: int | None = None
    combined_budget: int | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def effective_window(self) -> int | None:
        """The window arithmetic a request must actually satisfy.

        A combined budget (input+output counted against one cap) binds
        harder than the plain window, so it wins when present.
        """
        return self.combined_budget or self.context_window


# Measured on api.deepinfra.com (GET /models/deepseek-ai/DeepSeek-V4-Flash-0731:
# max_tokens=1048576, max_output_tokens=384000) and reproduced byte-for-byte
# through the local router on 2026-11-26 ( investigation).
_DEEPINFRA_DEEPSEEK_V4_FLASH_NOTES = (
    "DeepInfra counts input+output against one combined cap: "
    "input + max_tokens <= 1048576 (400 wording: 'accepts at most 1048576 "
    "combined input and output tokens')",
    "silently returns empty text past its real window (the chunked ladder "
    "rungs exist for hosts like this)",
    "base64 in the request tokenizes as text (~2 chars/token) — images must "
    "not enter summarisation requests",
)


def _dialect_params(ref_lower: str) -> ModelParams | None:
    """Host dialect rules. First match wins; only measured facts below."""
    # DeepInfra DeepSeek-V4-Flash(-0731): combined 1,048,576, output 384,000.
    # Matches the house delegate refs — "deepinfra-deepseek-ai-deepseek-
    # v4-flash-0731" (kon seats), "my-proxy/deepinfra-..." (fleet deployment),
    # "deepseek-ai/DeepSeek-V4-Flash-0731" served by a deepinfra base_url.
    if (
        "deepinfra" in ref_lower
        and "deepseek" in ref_lower
        and ("v4-flash" in ref_lower or "v4_flash" in ref_lower)
    ):
        return ModelParams(
            model_ref=ref_lower,
            source="dialect",
            context_window=1_048_576,
            max_output_tokens=384_000,
            combined_budget=1_048_576,
            notes=_DEEPINFRA_DEEPSEEK_V4_FLASH_NOTES,
        )
    return None


def resolve_model_params(model_ref: str | None) -> ModelParams | None:
    """Resolve a configured model reference to its sizing parameters.

    ``model_ref`` is whatever the config carries — a catalog id
    (``glm-5.3-flash``), a router alias
    (``deepinfra-deepseek-ai-deepseek-v4-flash-0731``), or a prefixed form
    (``my-proxy/my-relay-glm-5.3-flash``). Returns ``None`` when
    nothing in the manifest knows the reference.
    """
    if not model_ref or not model_ref.strip():
        return None
    ref = model_ref.strip()
    ref_lower = ref.lower()

    from .models import MODELS

    # 1. Catalog, exact id (also under a "host/" prefix — the id after the
    #    last slash is still an exact catalog hit, e.g. "x/glm-5.3-flash").
    tail = ref_lower.rsplit("/", 1)[-1]
    for candidate in (ref_lower, tail):
        entry = MODELS.get(candidate)
        if entry is not None:
            return ModelParams(
                model_ref=ref,
                source="catalog",
                context_window=entry.context_window,
                max_output_tokens=entry.max_tokens,
                combined_budget=None,
            )

    # 2. Dialect table.
    dialect = _dialect_params(ref_lower)
    if dialect is not None:
        return ModelParams(
            model_ref=ref,
            source="dialect",
            context_window=dialect.context_window,
            max_output_tokens=dialect.max_output_tokens,
            combined_budget=dialect.combined_budget,
            notes=dialect.notes,
        )

    # 3. Catalog id as a substring of the reference (router aliases wrap
    #    catalog ids: "my-relay-glm-5.3-flash" contains "glm-5.3-flash").
    #    Longest id wins so "glm-5.3-flash" beats a hypothetical "glm-5.3".
    best: tuple[int, object] | None = None
    for model_id, entry in MODELS.items():
        model_lower = model_id.lower()
        if model_lower in ref_lower and (best is None or len(model_id) > best[0]):
            best = (len(model_id), entry)
    if best is not None:
        entry = best[1]
        return ModelParams(
            model_ref=ref,
            source="catalog-substring",
            context_window=entry.context_window,
            max_output_tokens=entry.max_tokens,
            combined_budget=None,
        )

    return None
