"""Quantum circuit construction and diagram utilities for Hadamard-based QRNG.

Quantum Principle:
    Each qubit begins in the computational basis state |0>. Applying a
    Hadamard gate H places the qubit into an equal superposition:

        H |0> = |+> = (|0> + |1>) / sqrt(2)

    For n independent qubits prepared in |0>^n, applying H^(x n) produces a
    uniform superposition over all 2^n computational basis states:

        H^(x n) |0>^n = (1 / sqrt(2^n)) * sum_{x in {0,1}^n} |x>

    Measuring each qubit in the computational (Z) basis collapses the state
    onto outcome x with Born-rule probability |1 / sqrt(2^n)|^2 = 1 / 2^n,
    producing n uniformly random bits per circuit shot under ideal dynamics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister


def build_qrng_circuit(
    num_qubits: int = 1,
    *,
    add_barrier: bool = True,
    explicit_reset: bool = False,
    circuit_name: str | None = None,
) -> QuantumCircuit:
    """Build a reusable Hadamard-superposition QRNG QuantumCircuit.

    Args:
        num_qubits: Number of qubits (and classical bits) in the circuit.
            Supports 1-qubit and multi-qubit configurations (e.g., 8 qubits).
        add_barrier: If True, insert a barrier separating state preparation
            (Hadamard layer) from projective measurement.
        explicit_reset: If True, append an explicit ``reset`` instruction to
            each qubit to emphasize |0> state preparation in the gate schedule.
            By Qiskit convention, newly allocated qubits already start in |0>.
        circuit_name: Optional custom name for the returned ``QuantumCircuit``.

    Returns:
        Configured ``QuantumCircuit`` ready for transpilation and simulation.

    Raises:
        ValueError: If ``num_qubits`` is not a positive integer.
    """
    if isinstance(num_qubits, bool) or not isinstance(num_qubits, int) or num_qubits < 1:
        raise ValueError(f"num_qubits must be a positive integer >= 1, got {num_qubits!r}.")

    qreg = QuantumRegister(num_qubits, name="q")
    creg = ClassicalRegister(num_qubits, name="c")
    name = circuit_name or f"qrng_{num_qubits}q"
    qc = QuantumCircuit(qreg, creg, name=name)

    # All qubits start in |0> on allocation; explicit reset can be included if desired.
    if explicit_reset:
        qc.reset(qreg)

    # Apply a Hadamard gate to every qubit to create an equal superposition |+>^n.
    for qubit in qreg:
        qc.h(qubit)

    if add_barrier:
        qc.barrier(qreg)

    # Measure every qubit q[i] into its corresponding classical bit c[i].
    qc.measure(qreg, creg)
    return qc


def render_circuit_text(circuit: QuantumCircuit, fold: int = 120) -> str:
    """Render the quantum circuit diagram as Unicode ASCII/box-drawing text."""
    return str(circuit.draw(output="text", fold=fold))


def render_circuit_figure(
    circuit: QuantumCircuit,
    *,
    fold: int = -1,
    style: str | dict[str, Any] | None = None,
) -> Figure:
    """Render the quantum circuit diagram as a Matplotlib Figure for display/export.

    Args:
        circuit: Circuit to render.
        fold: Maximum gates per line before wrapping (``-1`` disables folding).
        style: Optional Qiskit Matplotlib drawer style name or dictionary.

    Returns:
        A ``matplotlib.figure.Figure`` object representing the circuit diagram.
    """
    draw_kwargs: dict[str, Any] = {"output": "mpl", "fold": fold}
    if style is not None:
        draw_kwargs["style"] = style
    fig = circuit.draw(**draw_kwargs)
    if not isinstance(fig, Figure):
        raise RuntimeError(f"Expected matplotlib Figure from circuit.draw, got {type(fig)!r}.")
    return fig


def export_circuit_diagram(
    circuit: QuantumCircuit,
    output_path: str | Path,
    *,
    output_format: str | None = None,
    dpi: int = 200,
    fold: int = -1,
) -> Path:
    """Export a circuit diagram to disk (png, svg, pdf, txt, or tex).

    Args:
        circuit: Circuit to export.
        output_path: Destination file path.
        output_format: Explicit format (``png``, ``svg``, ``pdf``, ``txt``,
            ``latex_source``). Inferred from ``output_path`` suffix if omitted.
        dpi: Resolution in dots per inch for raster image exports.
        fold: Line wrapping width passed to the Qiskit circuit drawer.

    Returns:
        Resolved ``Path`` of the written diagram file.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = (output_format or path.suffix.lstrip(".") or "png").lower()

    if fmt in ("txt", "text"):
        text_diagram = render_circuit_text(circuit, fold=120 if fold == -1 else fold)
        path.write_text(text_diagram, encoding="utf-8")
        return path

    if fmt in ("tex", "latex", "latex_source"):
        latex_src = str(circuit.draw(output="latex_source"))
        path.write_text(latex_src, encoding="utf-8")
        return path

    if fmt in ("png", "svg", "pdf"):
        fig = render_circuit_figure(circuit, fold=fold)
        try:
            fig.savefig(path, format=fmt, dpi=dpi, bbox_inches="tight")
        finally:
            plt.close(fig)
        return path

    raise ValueError(
        f"Unsupported diagram export format {fmt!r}. "
        "Supported formats: png, svg, pdf, txt, tex."
    )


def summarize_circuit(circuit: QuantumCircuit) -> dict[str, Any]:
    """Return structural metadata summarizing a ``QuantumCircuit``."""
    return {
        "name": circuit.name,
        "num_qubits": circuit.num_qubits,
        "num_clbits": circuit.num_clbits,
        "depth": circuit.depth(),
        "size": circuit.size(),
        "operations": {str(op): int(count) for op, count in circuit.count_ops().items()},
    }
