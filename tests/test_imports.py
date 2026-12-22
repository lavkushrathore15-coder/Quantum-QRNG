"""Import checks and AST verification for Quantum-QRNG modules."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"

MODULES = [
    "src",
    "src.qrng_circuit",
    "src.quantum_backend",
    "src.classical_rng",
    "src.stats_validator",
    "src.noise_simulator",
    "src.post_processor",
    "src.random_utils",
    "experiments.experiment_config",
    "experiments.run_experiments",
    "main",
    "app",
]


def test_all_project_modules_import_cleanly() -> None:
    """Ensure all modular packages and entrypoints import without error."""
    for module_name in MODULES:
        mod = importlib.import_module(module_name)
        assert mod is not None


def test_no_deprecated_qiskit_apis_in_src() -> None:
    """Verify legacy Qiskit APIs (BasicAer, qiskit.execute) are not imported or called."""
    for py_file in SRC_DIR.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "BasicAer" not in alias.name, (
                        f"Deprecated BasicAer imported in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                imported = {alias.name for alias in node.names}
                assert "BasicAer" not in module and "BasicAer" not in imported, (
                    f"Deprecated BasicAer imported in {py_file.name}"
                )
                if module == "qiskit" or module.startswith("qiskit."):
                    assert "execute" not in imported, (
                        f"Deprecated qiskit.execute imported in {py_file.name}"
                    )
            elif isinstance(node, ast.Attribute):
                if (
                    isinstance(node.value, ast.Name)
                    and node.value.id == "qiskit"
                    and node.attr == "execute"
                ):
                    raise AssertionError(
                        f"Deprecated qiskit.execute attribute access in {py_file.name}"
                    )
