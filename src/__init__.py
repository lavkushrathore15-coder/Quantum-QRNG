"""Core modular package for the True Quantum Random Number Generator (QRNG) project."""

from src.qrng_circuit import (
    build_qrng_circuit,
    export_circuit_diagram,
    render_circuit_figure,
    render_circuit_text,
    summarize_circuit,
)
from src.quantum_backend import (
    REAL_QPU_ENTROPY_CLASS,
    SIMULATOR_ENTROPY_CLASS,
    SIMULATOR_SCIENTIFIC_DISCLAIMER,
    QRNGExecutionResult,
    create_aer_simulator,
    execute_qrng_circuit,
    generate_quantum_bits,
    transpile_for_backend,
)
from src.random_utils import (
    BoundedIntResult,
    HexTokenResult,
    InsufficientBitsError,
    RandomBitstreamConsumer,
    RandomUtility,
)

__all__ = [
    "BoundedIntResult",
    "HexTokenResult",
    "InsufficientBitsError",
    "QRNGExecutionResult",
    "REAL_QPU_ENTROPY_CLASS",
    "RandomBitstreamConsumer",
    "RandomUtility",
    "SIMULATOR_ENTROPY_CLASS",
    "SIMULATOR_SCIENTIFIC_DISCLAIMER",
    "build_qrng_circuit",
    "create_aer_simulator",
    "execute_qrng_circuit",
    "export_circuit_diagram",
    "generate_quantum_bits",
    "render_circuit_figure",
    "render_circuit_text",
    "summarize_circuit",
    "transpile_for_backend",
]
