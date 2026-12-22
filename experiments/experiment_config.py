"""Experiment definitions and directory paths for Quantum-QRNG runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
RAW_RESULTS_DIR = RESULTS_DIR / "raw"
REPORTS_DIR = RESULTS_DIR / "reports"
CHARTS_DIR = RESULTS_DIR / "charts"

DEFAULT_REPRODUCIBLE_SEED = 20261215
DEFAULT_VALIDATION_SHOTS: tuple[int, int] = (2048, 8192)


@dataclass(frozen=True, slots=True)
class QRNGRunConfig:
    """Configuration for a single QRNG simulation experiment."""

    experiment_id: str
    num_qubits: int
    shots: int = 2048
    noise_profile: str = "ideal"
    bit_order: str = "qiskit_little_endian"
    seed_simulator: int | None = None
    description: str = ""


DEFAULT_QRNG_EXPERIMENTS: tuple[QRNGRunConfig, ...] = (
    QRNGRunConfig(
        experiment_id="qrng_1q_2048shots_ideal",
        num_qubits=1,
        shots=2048,
        noise_profile="ideal",
        description="Single-qubit Hadamard QRNG baseline (2048 simulated shots, ideal AerSimulator).",
    ),
    QRNGRunConfig(
        experiment_id="qrng_8q_2048shots_ideal",
        num_qubits=8,
        shots=2048,
        noise_profile="ideal",
        description="8-qubit parallel Hadamard QRNG (2048 simulated shots -> 16384 bits, ideal AerSimulator).",
    ),
)

DEFAULT_CLASSICAL_COMPARISON_BITS = 16384
DEFAULT_ALTERNATING_CONTROL_BITS = 2048

DEFAULT_NOISY_READOUT_CONFIG = QRNGRunConfig(
    experiment_id="qrng_8q_2048shots_asymmetric_readout_10pct",
    num_qubits=8,
    shots=2048,
    noise_profile="asymmetric_readout_bias",
    description=(
        "8-qubit QRNG under asymmetric readout error P(read 0 | |1>) = 10%, "
        "P(read 1 | |0>) = 0% (2048 shots -> 16384 raw bits)."
    ),
)
