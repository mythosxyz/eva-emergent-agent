"""PyPI identity pins — post-launch.

The identity march has landed: the distribution publishes as
``eva-emergent-agent`` (the shell's own name — the peel's distribution
form, born with the public launch). These pins hold the launched
identity in place:

- the operational identity in pyproject.toml is ``eva-emergent-agent``;
- version resolution knows the pre-launch march names as drop-in
  heritage, deduped with the ``PACKAGE_NAME`` the tree or wheel actually
  carries, so seats installed under an earlier name keep reporting true
  versions across the window (``kon-coding-agent`` stays as kon
  heritage);
- the PyPI update-check probes the names we own, in march order, and
  stops at the first live identity, so pre-launch wheels keep noticing
  post-launch releases (upstream kon's dist deliberately excluded).
"""

import tomllib
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pytest

import kon.version as version_mod
from kon.update_check import get_newer_pypi_version_any
from kon.version import DIST_NAME_CANDIDATES, PACKAGE_NAME, PYPI_IDENTITY_CANDIDATES

REPO_ROOT = Path(__file__).resolve().parents[1]


def _pyproject_name() -> str:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return data["project"]["name"]


def test_launched_pyproject_identity_is_pinned():
    assert _pyproject_name() == "eva-emergent-agent"


def test_dist_candidates_carry_the_march_deduped():
    assert DIST_NAME_CANDIDATES == (
        "eva-emergent-agent",
        "eva-code-agent",
        "eva-coding-agent",
        "kon-coding-agent",
    )
    assert PACKAGE_NAME in DIST_NAME_CANDIDATES
    assert len(DIST_NAME_CANDIDATES) == len(set(DIST_NAME_CANDIDATES))


def test_pypi_identity_candidates_are_ours_only():
    # The update check probes names WE own; upstream kon's live dist
    # (0.4.3, not ours) must never decide an eva update notice.
    assert PYPI_IDENTITY_CANDIDATES == ("eva-emergent-agent", "eva-code-agent", "eva-coding-agent")
    assert "kon-coding-agent" not in PYPI_IDENTITY_CANDIDATES


def test_launched_identity_leads_the_march():
    # The launch folded the march into the shell's name: the dist the
    # tree declares is the name the release publishes under, and it
    # probes first.
    assert PACKAGE_NAME == "eva-emergent-agent"
    assert DIST_NAME_CANDIDATES[0] == "eva-emergent-agent"
    assert PYPI_IDENTITY_CANDIDATES[0] == "eva-emergent-agent"


@pytest.mark.parametrize(
    "dist_name", ["eva-emergent-agent", "eva-code-agent", "eva-coding-agent", "kon-coding-agent"]
)
def test_version_resolves_under_each_march_name(dist_name, monkeypatch):
    def fake_version(name: str) -> str:
        if name == dist_name:
            return "1.2.3"
        raise PackageNotFoundError(name)

    monkeypatch.setattr(version_mod, "version", fake_version)
    assert version_mod._resolve_version() == "1.2.3"


@pytest.mark.asyncio
async def test_update_check_probes_candidates_until_one_resolves(monkeypatch) -> None:
    probed: list[str] = []

    async def fake_fetch(package_name: str, timeout_seconds: float = 4.0) -> str | None:
        probed.append(package_name)
        return "9.9.9" if package_name == "eva-emergent-agent" else None

    monkeypatch.setattr("kon.update_check.fetch_latest_pypi_version", fake_fetch)

    result = await get_newer_pypi_version_any(PYPI_IDENTITY_CANDIDATES, "0.5.1")
    assert result == "9.9.9"
    # Dead names (404/None) are skipped; the live one decides and the probe ends.
    assert probed[-1] == "eva-emergent-agent"


@pytest.mark.asyncio
async def test_update_check_stops_at_first_live_identity(monkeypatch) -> None:
    probed: list[str] = []

    async def fake_fetch(package_name: str, timeout_seconds: float = 4.0) -> str | None:
        probed.append(package_name)
        if package_name in ("eva-emergent-agent", "eva-code-agent"):
            return "0.5.1"
        return "9.9.9"

    monkeypatch.setattr("kon.update_check.fetch_latest_pypi_version", fake_fetch)

    # The first live identity reports the current version: the probe stops
    # there — a later name holding a newer release never decides the notice.
    result = await get_newer_pypi_version_any(PYPI_IDENTITY_CANDIDATES, "0.5.1")
    assert result is None
    assert len(probed) == 1
    assert probed[0] in ("eva-emergent-agent", "eva-code-agent")


@pytest.mark.asyncio
async def test_update_check_returns_none_when_all_names_are_dead(monkeypatch) -> None:
    async def fake_fetch(package_name: str, timeout_seconds: float = 4.0) -> str | None:
        return None

    monkeypatch.setattr("kon.update_check.fetch_latest_pypi_version", fake_fetch)

    result = await get_newer_pypi_version_any(PYPI_IDENTITY_CANDIDATES, "0.5.1")
    assert result is None
