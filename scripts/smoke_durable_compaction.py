"""Live-LLM smoke test for the durable compaction ladder.

Simulated only — a synthetic session, a real router (localhost:8080/v1),
no live seat touched. Exercises:
  1. single-call summary against a real OpenAI-compatible endpoint;
  2. the chunked rung (small token_cap forces reduction);
  3. the stub rung (dead endpoint — boundary still lands, degraded).

Run with the repo venv: .venv/bin/python scripts/smoke_durable_compaction.py
"""

from __future__ import annotations

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from kon.core.compaction import build_summary
from kon.core.types import UserMessage
from kon.llm.base import ProviderConfig
from kon.llm.models import ApiType
from kon.llm.providers import get_provider_class

BASE_URL = os.environ.get("SMOKE_BASE_URL", "http://localhost:8080/v1")
MODEL = os.environ.get("SMOKE_MODEL", "opencode-go-beam-free")


def _segment(messages: int = 60, size: int = 1500):
    """A synthetic 'day' of agent work: ~90K chars (~22K estimated tokens)."""
    out = []
    for i in range(messages):
        body = (
            f"Turn {i}: audited module_{i % 7}.py, found the retry path "
            + "skipping backoff on 429s. "
            + "detail " * (size // 7)
        )
        out.append(UserMessage(content=body))
    return out


async def main() -> int:
    print(f"router: {BASE_URL}  model: {MODEL}")
    segment = _segment()

    from kon import Config, set_config

    set_config(Config({}))

    provider = get_provider_class(ApiType.OPENAI_COMPLETIONS)(
        ProviderConfig(model=MODEL, base_url=BASE_URL, api_key="none", max_tokens=1024)
    )
    outcome = await build_summary(
        segment,
        provider,
        token_cap=200_000,
        max_tokens=800,
        context_window=131_072,
        provider_max_tokens=1024,
        stub_fallback=False,
    )
    print(f"[single] approach={outcome.approach} ok={outcome.ok} chars={len(outcome.text)}")
    print(f"[single] head: {outcome.text[:160]!r}")
    assert outcome.ok and outcome.approach == "single", "single call should land"

    # 2) chunked (cap forces reduction)
    outcome = await build_summary(
        segment,
        provider,
        token_cap=2_000,
        max_tokens=800,
        context_window=131_072,
        provider_max_tokens=1024,
        stub_fallback=False,
    )
    print(
        f"[chunked] approach={outcome.approach} ok={outcome.ok} "
        f"attempts={[a.approach for a in outcome.attempts]}"
    )
    assert outcome.ok and outcome.approach.startswith("chunked"), (
        "cap must force chunked reduction"
    )

    # 3) stub (dead endpoint — the durable guarantee)
    dead = get_provider_class(ApiType.OPENAI_COMPLETIONS)(
        ProviderConfig(model=MODEL, base_url="http://127.0.0.1:9/v1", api_key="x", max_tokens=1024)
    )
    outcome = await build_summary(segment, dead, token_cap=200_000, stub_fallback=True)
    print(
        f"[stub] approach={outcome.approach} degraded={outcome.degraded} chars={len(outcome.text)}"
    )
    assert outcome.degraded and "Degraded compaction boundary" in outcome.text
    assert outcome.attempts, "attempts recorded"

    print("SMOKE OK — durable ladder lands a boundary on every rung")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
