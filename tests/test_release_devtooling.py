"""Release dev-tooling pins.

A fresh `uv build` now carries ``Metadata-Version: 2.5`` in the wheel
(hatchling moved on); twine 6.2.0 (Sept 2025) cannot parse that version
and `twine check dist/*` — the release skill's artifact gate — hard-failed
with ``InvalidDistribution: '2.5' is not a valid metadata version`` on
perfectly valid metadata. Twine 7.0.0 (July 2026, which also dropped the
pkginfo dependency for its own parser) reads 2.5 and passes both
artifacts. These pins keep the gate from silently going stale again: the
dev-group floor can't be lowered, and the lock can't drift below it.
"""

import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# First twine that parses Metadata-Version 2.5 (and passes `twine check`
# on the artifacts `uv build` emits today).
MIN_TWINE = (7, 0, 0)


def _dev_twine_requirement() -> str:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    for dep in pyproject["dependency-groups"]["dev"]:
        if dep.split(">=")[0].split("==")[0].strip() == "twine":
            return dep
    raise AssertionError("twine missing from the [dependency-groups] dev group")


def test_dev_group_pins_twine_at_metadata_25_floor():
    requirement = _dev_twine_requirement()
    floor = tuple(int(x) for x in requirement.split(">=")[1].split(",")[0].split("."))
    assert floor >= MIN_TWINE, (
        f"dev-group requirement {requirement!r} allows twine below "
        f"{MIN_TWINE}: twine check false-fails on Metadata-Version 2.5 wheels"
    )


def test_lock_twine_is_not_stale_below_metadata_25_floor():
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    versions = [p["version"] for p in lock["package"] if p["name"] == "twine"]
    assert versions, "twine missing from uv.lock"
    for version in versions:
        parts = tuple(int(x) for x in version.split("."))
        assert parts >= MIN_TWINE, (
            f"uv.lock pins twine {version} (< {MIN_TWINE}): `twine check` "
            "hard-fails on the Metadata-Version 2.5 wheels `uv build` emits "
            "(`InvalidDistribution: '2.5' is not a valid metadata version`). "
            "Run `uv lock --upgrade-package twine`."
        )
