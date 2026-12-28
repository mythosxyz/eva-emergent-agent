"""The module-peel law ( — the 0.6 synthesis).

Pins the peel's shape: the ``eva_emergent_agent`` shell exists at the top
level, consumes the runtime ONE-WAY, facades the emergent layers' live
surfaces, keeps the IPC wire interface frozen, stays out of the TUI, and
rides the distribution without touching the operational identity until
the PyPI flip (the operator-gate) splits the names.
"""

import importlib
import subprocess
import sys
import tomllib
from pathlib import Path

import eva_emergent_agent
import kon.ipc
import kon.version
from eva_emergent_agent import LAYERS, PEEL_MANIFEST

REPO_ROOT = Path(__file__).parent.parent


def test_shell_version_tracks_the_runtime():
    assert eva_emergent_agent.__version__ == kon.version.VERSION


def test_peel_manifest_covers_exactly_the_layers():
    assert tuple(PEEL_MANIFEST) == LAYERS
    assert set(LAYERS) == {"day", "sleep", "personas", "system", "heartbeat", "cron", "ipc"}


def test_peel_manifest_modules_resolve():
    for layer, modules in PEEL_MANIFEST.items():
        assert modules, f"layer {layer} maps to no runtime modules"
        for module in modules:
            importlib.import_module(module)


def test_shell_layer_modules_exist_for_every_layer():
    for layer in LAYERS:
        module = importlib.import_module(f"eva_emergent_agent.{layer}")
        assert module.__all__, f"shell layer {layer} exports nothing"


def test_layer_surfaces_are_the_runtime_objects():
    for layer, modules in PEEL_MANIFEST.items():
        shell_module = importlib.import_module(f"eva_emergent_agent.{layer}")
        kon_modules = [importlib.import_module(name) for name in modules]
        for name in shell_module.__all__:
            shell_object = getattr(shell_module, name)
            assert any(getattr(module, name, None) is shell_object for module in kon_modules), (
                f"{layer}.{name} is not the runtime object"
            )


def test_dependency_arrow_is_one_way():
    offenders = [
        str(path)
        for path in sorted((REPO_ROOT / "src" / "kon").rglob("*.py"))
        if "eva_emergent_agent" in path.read_text(encoding="utf-8")
    ]
    assert offenders == [], f"kon must never import the shell: {offenders}"


def test_ipc_interface_frozen_through_the_shell():
    shell_ipc = importlib.import_module("eva_emergent_agent.ipc")
    assert set(kon.ipc.__all__) <= set(shell_ipc.__all__)
    for name in kon.ipc.__all__:
        assert getattr(shell_ipc, name) is getattr(kon.ipc, name)


def test_shell_import_stays_out_of_the_tui():
    code = (
        "import sys, eva_emergent_agent\n"
        "leaked = sorted(m for m in sys.modules if m == 'textual' or m.startswith('textual.'))\n"
        "assert not leaked, f'textual leaked through the shell: {leaked}'\n"
        "assert not any(m == 'kon.ui' or m.startswith('kon.ui.') for m in sys.modules), "
        "'kon.ui leaked through the shell'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr


def test_shell_rides_the_distribution_without_touching_the_identity():
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    packages = data["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
    assert "src/kon" in packages
    assert "eva_emergent_agent" in packages
    # At the public launch the shell and the runtime share one identity:
    # the dist name IS the shell's name (the peel's distribution form).
    assert data["project"]["name"] == "eva-emergent-agent"
