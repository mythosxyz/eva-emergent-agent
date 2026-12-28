import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _get_package_name() -> str:
    pyproject_path = Path(__file__).parent.parent.parent / "pyproject.toml"
    if pyproject_path.exists():
        try:
            data = tomllib.loads(pyproject_path.read_text())
            return data["project"]["name"]
        except Exception:
            pass
    return "eva-emergent-agent"


PACKAGE_NAME = _get_package_name()

# Candidate installed-dist names, in order. The source-tree case resolves
# PACKAGE_NAME from pyproject.toml; installed wheels may carry another name
# than the one the source tree declares, and a miss used to fall through to
# a hardcoded string that went stale every release — seats reported "0.4.6"
# while running 0.4.7 (the exact staleness an update manager exists to
# catch). importlib.metadata distribution search as the net.
#
# The PyPI identity march has landed: the distribution publishes as
# eva-emergent-agent (the module peel's shell name — the shell and the
# runtime ship in one wheel now). The earlier march names stay as
# drop-in heritage candidates so any seat installed under a pre-launch
# name keeps resolving versions; dict.fromkeys folds PACKAGE_NAME in
# deduped, so source trees and wheels resolve under whichever name they
# actually carry. kon-coding-agent stays as the kon heritage name.
DIST_NAME_CANDIDATES = tuple(
    dict.fromkeys((PACKAGE_NAME, "eva-code-agent", "eva-coding-agent", "kon-coding-agent"))
)
_CANDIDATE_NAMES = DIST_NAME_CANDIDATES

# Names WE own — the PyPI update check probes these and stops at the
# first live identity. Upstream kon's dist is deliberately excluded: its
# releases are not ours to notice.
PYPI_IDENTITY_CANDIDATES = tuple(
    dict.fromkeys((PACKAGE_NAME, "eva-code-agent", "eva-coding-agent"))
)

# Last-resort dist prefixes for the packages_distributions sweep. The
# prefixes are pairwise disjoint: "eva-emergent" does not prefix-match
# "eva-code" or "eva-coding", and neither matches the other.
_FALLBACK_DIST_PREFIXES = ("eva-emergent", "eva-coding", "eva-code", "kon-coding")


def _resolve_version() -> str:
    seen: set[str] = set()
    for name in _CANDIDATE_NAMES:
        if name in seen:
            continue
        seen.add(name)
        try:
            return version(name)
        except PackageNotFoundError:
            continue
    # Last resort: any installed dist that ships this package.
    try:
        from importlib.metadata import packages_distributions

        for dists in packages_distributions().values():
            for dist in dists:
                if dist.lower().startswith(_FALLBACK_DIST_PREFIXES):
                    return version(dist)
    except Exception:
        pass
    return "0.0.0+unknown"


VERSION = _resolve_version()
