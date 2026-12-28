"""Public-launch metadata pins — the path to public.

The launch ships THIS metadata to pypi.org; the kon-era stub must never
ride a public wheel. These pins hold the launch pre-flight in place — the
publish itself lands with the public release motion. The dist name is
pinned separately by tests/test_pypi_identity_march.py; this file pins
everything around it.
"""

import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _project() -> dict:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return data["project"]


def test_summary_names_eva_not_the_kon_stub():
    summary = _project()["description"]
    assert summary != "Minimal coding agent"
    assert "Eva" in summary


def test_license_is_spdx_mit():
    # PEP 639 SPDX expression: PyPI renders "License: MIT" from it, so no
    # License:: classifier rides alongside (the deprecated combination).
    assert _project()["license"] == "MIT"


def test_authorship_carries_the_public_name():
    authors = _project()["authors"]
    assert any("mythosxyz" in a.get("name", "") for a in authors)


def test_classifiers_are_launch_shaped():
    classifiers = _project()["classifiers"]
    assert "Development Status :: 4 - Beta" in classifiers
    assert "Programming Language :: Python :: 3.12" in classifiers
    assert "Programming Language :: Python :: 3.13" in classifiers
    assert not any(c.startswith("License ::") for c in classifiers)


def test_project_urls_point_at_the_public_homes():
    # The public mirror lands with the launch — the PyPI page now carries
    # the real doors. A dead URL here means the launch lied; keep them true.
    urls = _project()["urls"]
    assert urls["Repository"] == "https://github.com/mythosxyz/eva-emergent-agent"
    assert urls["Homepage"] == "https://mythos.xyz/"
    assert urls["Documentation"] == "https://docs.mythos.xyz/eva/"


def test_readme_rides_as_the_long_description():
    project = _project()
    assert project["readme"] == "README.md"
    assert (REPO_ROOT / "README.md").exists()
