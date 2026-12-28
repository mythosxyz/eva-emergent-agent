"""The alias-tolerant output-cap resolution.

The seats configure ROUTER ALIASES as their model id
(``my-relay-glm-5.3-flash`` via the local router). The request rides the
router fine, but ``get_max_tokens`` used to do a bare exact-match catalog
lookup, missed, and shipped ``DEFAULT_MAX_TOKENS`` (16,384) as the
per-request output cap — while the wrapped catalog model
(``glm-5.3-flash``) advertises 131,072. The failure that named the fix:
a seat's night-72 sleep-cycle curate emitted a whole-file MEMORY.md write,
the response hit exactly 16,384 output tokens (``stop_reason=length``)
mid-arguments, and the write was skipped — the curation lost.

The resolution mirrors ``kon.llm.manifest.resolve_model_params`` (exact id,
id under a ``host/`` prefix, longest catalog-id substring), so a ref the
compaction manifest already sizes correctly gets the same output cap.
"""

from kon.llm.manifest import resolve_model_params
from kon.llm.models import DEFAULT_MAX_TOKENS, get_max_tokens


def test_router_alias_resolves_wrapped_models_cap():
    # The exact house alias all four fleet seats configure. Before the fix
    # this returned 16,384 — the cap that truncated a seat's curate.
    assert get_max_tokens("my-relay-glm-5.3-flash") == 131_072


def test_host_prefixed_catalog_id_resolves():
    assert get_max_tokens("my-proxy/glm-5.3-flash") == 131_072


def test_exact_catalog_id_still_resolves():
    assert get_max_tokens("glm-5.3-flash") == 131_072
    assert get_max_tokens("deepseek-flash") == 384_000


def test_unknown_reference_keeps_the_default():
    assert get_max_tokens("totally-unknown-model") == DEFAULT_MAX_TOKENS


def test_empty_reference_keeps_the_default():
    assert get_max_tokens("") == DEFAULT_MAX_TOKENS
    assert get_max_tokens("   ") == DEFAULT_MAX_TOKENS


def test_case_insensitive_alias():
    assert get_max_tokens("OpenCode-GO-GLM-5.3-Flash") == 131_072


def test_alias_resolution_agrees_with_the_compaction_manifest():
    # One reference, one set of numbers: wherever the manifest can size a
    # request from the catalog, get_max_tokens must ship the same cap.
    for ref in (
        "my-relay-glm-5.3-flash",
        "my-proxy/glm-5.3-flash",
        "glm-5.3-flash",
        "deepseek-flash",
    ):
        params = resolve_model_params(ref)
        assert params is not None, ref
        assert get_max_tokens(ref) == params.max_output_tokens, ref


def test_longest_catalog_id_wins_on_ambiguous_aliases():
    # If two catalog ids are substrings, the longest match decides — the
    # same rule resolve_model_params applies.
    assert get_max_tokens("router-glm-5.3-flash-extra") == 131_072
