"""Modern Qiskit SDK v2.x & Qiskit Aer execution backend for QRNG circuits.

Design & Scientific Integrity Notes:
    1. Modern Qiskit v2 APIs:
       Uses ``qiskit.transpiler.generate_preset_pass_manager`` and
       ``qiskit_aer.AerSimulator`` directly (no legacy ``execute`` or
       ``BasicAer``).
    2. Chronological Per-Shot Extraction:
       Executes with ``memory=True`` and extracts individual shots via
       ``result.get_memory(...)`` (or optional ``SamplerV2`` ``BitArray.get_bitstrings()``).
       Chronological ordering is NEVER reconstructed from aggregated ``counts``.
    3. Qiskit Bit Ordering:
       Qiskit represents multi-qubit classical register outputs in little-endian
       bit order: ``c[n-1] ... c[1] c[0]``, where ``c[0]`` (from ``q[0]``) is the
       rightmost character and ``c[n-1]`` (from ``q[n-1]``) is the leftmost.
       Both ``raw_bitstrings`` and ``counts`` keys are normalized consistently
       according to the caller's chosen ``bit_order`` (``"qiskit_little_endian"``
       or ``"qubit_order"``).
    4. Simulator vs. Real QPU Distinction:
       Local ``AerSimulator`` outputs are explicitly labeled as
       *simulated quantum-circuit measurements* powered by classical pseudo-random
       sampling of computed Born probabilities—NOT true physical quantum entropy.
       Real-QPU hardware execution (e.g., via IBM Quantum Runtime) would carry
       ``entropy_source_type = "real_quantum_hardware_measurement"`` and
       ``is_simulated = False``.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import qiskit
import qiskit_aer
from qiskit import QuantumCircuit
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel

from src.qrng_circuit import build_qrng_circuit
from src.random_utils import (
    VALID_BIT_ORDERS,
    bitstrings_to_bitstream,
    normalize_qiskit_bitstring,
    utc_timestamp_iso,
)

DEFAULT_SHOTS = 2048

SIMULATOR_ENTROPY_CLASS = "simulated_quantum_circuit_measurement"
REAL_QPU_ENTROPY_CLASS = "real_quantum_hardware_measurement"

SIMULATOR_SCIENTIFIC_DISCLAIMER = (
    "Simulated quantum-circuit measurements executed on local Qiskit AerSimulator. "
    "Local simulation samples theoretical Born probabilities using classical PRNG "
    "algorithms and does NOT provide true physical quantum entropy. True physical "
    "quantum entropy requires real QPU hardware measurements "
    f"(entropy_source_type='{REAL_QPU_ENTROPY_CLASS}')."
)


@dataclass(slots=True)
class QRNGExecutionResult:
    """Structured output from executing a QRNG circuit on a quantum backend."""

    num_qubits: int
    shots: int
    raw_bitstrings: list[str]
    bitstream: str
    counts: dict[str, int]
    bit_order: str
    backend_name: str
    entropy_source_type: str
    is_simulated: bool
    scientific_label: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(
        self,
        *,
        include_raw_bitstrings: bool = True,
        include_bitstream: bool = True,
    ) -> dict[str, Any]:
        """Serialize the execution result into a JSON-compatible dictionary."""
        payload: dict[str, Any] = {
            "num_qubits": self.num_qubits,
            "shots": self.shots,
            "total_bits": len(self.bitstream),
            "bit_order": self.bit_order,
            "backend_name": self.backend_name,
            "entropy_source_type": self.entropy_source_type,
            "is_simulated": self.is_simulated,
            "scientific_label": self.scientific_label,
            "counts": dict(self.counts),
            "metadata": dict(self.metadata),
        }
        if include_raw_bitstrings:
            payload["raw_bitstrings"] = list(self.raw_bitstrings)
        if include_bitstream:
            payload["bitstream"] = self.bitstream
        return payload


def create_aer_simulator(
    *,
    noise_model: NoiseModel | None = None,
    simulation_method: str = "automatic",
    seed_simulator: int | None = None,
) -> AerSimulator:
    """Instantiate a Qiskit ``AerSimulator`` with modern configuration options.

    Args:
        noise_model: Optional ``qiskit_aer.noise.NoiseModel`` for noisy runs.
        simulation_method: Aer simulation method (e.g., ``"automatic"``,
            ``"statevector"``, ``"density_matrix"``).
        seed_simulator: Optional deterministic seed for debugging or regression
            tests. Leave ``None`` for non-fixed simulator seeding.

    Returns:
        Configured ``AerSimulator`` instance.
    """
    sim_kwargs: dict[str, Any] = {"method": simulation_method}
    if noise_model is not None:
        sim_kwargs["noise_model"] = noise_model
    if seed_simulator is not None:
        sim_kwargs["seed_simulator"] = seed_simulator
    return AerSimulator(**sim_kwargs)


def transpile_for_backend(
    circuit: QuantumCircuit,
    backend: Any,
    *,
    optimization_level: int = 1,
    seed_transpiler: int | None = None,
) -> QuantumCircuit:
    """Transpile a circuit into an ISA circuit using Qiskit v2 preset pass manager."""
    pm = generate_preset_pass_manager(
        optimization_level=optimization_level,
        backend=backend,
        seed_transpiler=seed_transpiler,
    )
    return pm.run(circuit)


def execute_qrng_circuit(
    circuit: QuantumCircuit,
    *,
    shots: int = DEFAULT_SHOTS,
    noise_model: NoiseModel | None = None,
    noise_profile: str = "ideal",
    simulation_method: str = "automatic",
    seed_simulator: int | None = None,
    optimization_level: int = 1,
    bit_order: str = "qiskit_little_endian",
    backend: AerSimulator | None = None,
) -> QRNGExecutionResult:
    """Execute a QRNG ``QuantumCircuit`` on ``AerSimulator`` with per-shot memory.

    Extracts chronological per-shot bitstrings via ``memory=True`` and
    ``result.get_memory()``, normalizes both per-shot bitstrings and aggregated
    counts under ``bit_order``, and attaches clear scientific provenance metadata.

    Args:
        circuit: Measured ``QuantumCircuit`` (must have ``num_clbits >= 1``).
        shots: Number of circuit executions (default: ``2048``).
        noise_model: Optional Qiskit Aer ``NoiseModel``.
        noise_profile: Descriptive label for the applied noise model.
        simulation_method: Aer simulation backend method.
        seed_simulator: Optional simulator RNG seed (for reproducibility tests).
        optimization_level: Preset pass manager optimization level (0..3).
        bit_order: Bitstring normalization order:
            - ``"qiskit_little_endian"``: Qiskit native ``c[n-1]...c[0]``
            - ``"qubit_order"``: Reversed ``c[0]...c[n-1]`` matching qubit indices
        backend: Optional pre-configured ``AerSimulator`` instance.

    Returns:
        ``QRNGExecutionResult`` containing chronological ``raw_bitstrings``,
        flattened ``bitstream``, normalized ``counts``, and ``metadata``.
    """
    if isinstance(shots, bool) or not isinstance(shots, int) or shots < 1:
        raise ValueError(f"shots must be a positive integer >= 1, got {shots!r}.")
    if circuit.num_clbits < 1:
        raise ValueError(
            "Circuit must contain at least one classical bit with measurement operations."
        )
    if bit_order not in VALID_BIT_ORDERS:
        raise ValueError(
            f"Unsupported bit_order {bit_order!r}. Choose one of {VALID_BIT_ORDERS}."
        )

    num_bits_per_shot = circuit.num_clbits
    simulator = backend or create_aer_simulator(
        noise_model=noise_model,
        simulation_method=simulation_method,
        seed_simulator=seed_simulator,
    )

    t0 = time.perf_counter()
    isa_circuit = transpile_for_backend(
        circuit,
        simulator,
        optimization_level=optimization_level,
    )

    # Request per-shot chronological memory directly from AerSimulator.
    job = simulator.run(isa_circuit, shots=shots, memory=True)
    result = job.result()
    elapsed = time.perf_counter() - t0

    # Extract chronological shot sequence directly via get_memory().
    raw_memory: list[str] = list(result.get_memory(isa_circuit))
    if len(raw_memory) != shots:
        raise RuntimeError(
            f"Expected {shots} memory entries from AerSimulator, got {len(raw_memory)}."
        )

    normalized_bitstrings = [
        normalize_qiskit_bitstring(bs, num_qubits=num_bits_per_shot, bit_order=bit_order)
        for bs in raw_memory
    ]
    flattened_bitstream = bitstrings_to_bitstream(normalized_bitstrings)

    # Extract and normalize aggregated counts using identical bit_order.
    raw_counts = result.get_counts(isa_circuit)
    normalized_counts: dict[str, int] = {}
    for raw_key, count in raw_counts.items():
        norm_key = normalize_qiskit_bitstring(
            raw_key, num_qubits=num_bits_per_shot, bit_order=bit_order
        )
        normalized_counts[norm_key] = normalized_counts.get(norm_key, 0) + int(count)

    # Verify shot-level memory agrees exactly with aggregated counts.
    if dict(Counter(normalized_bitstrings)) != normalized_counts:
        raise RuntimeError(
            "Inconsistency detected between per-shot get_memory() sequence and get_counts()."
        )

    backend_name = getattr(simulator, "name", "aer_simulator")
    if callable(backend_name):
        backend_name = backend_name()

    aer_metadata = dict(getattr(result, "metadata", {}) or {})
    metadata: dict[str, Any] = {
        "timestamp_utc": utc_timestamp_iso(),
        "qiskit_version": qiskit.__version__,
        "qiskit_aer_version": qiskit_aer.__version__,
        "circuit_name": circuit.name,
        "circuit_num_qubits": circuit.num_qubits,
        "circuit_num_clbits": circuit.num_clbits,
        "circuit_depth_original": circuit.depth(),
        "circuit_depth_isa": isa_circuit.depth(),
        "transpiler_optimization_level": optimization_level,
        "simulation_method": simulation_method,
        "seed_simulator": seed_simulator,
        "noise_model_active": noise_model is not None or getattr(simulator.options, "noise_model", None) is not None,
        "noise_profile": noise_profile,
        "chronological_extraction_method": "AerSimulator.run(..., memory=True) -> result.get_memory()",
        "qiskit_native_bit_order": "little_endian (c[n-1]...c[0], c[0] rightmost)",
        "normalized_bit_order": bit_order,
        "elapsed_seconds": elapsed,
        "aer_result_metadata": aer_metadata,
        "scientific_distinction": {
            "this_run_source": SIMULATOR_ENTROPY_CLASS,
            "is_true_physical_quantum_entropy": False,
            "real_qpu_source_identifier": REAL_QPU_ENTROPY_CLASS,
            "disclaimer": SIMULATOR_SCIENTIFIC_DISCLAIMER,
        },
    }

    return QRNGExecutionResult(
        num_qubits=circuit.num_qubits,
        shots=shots,
        raw_bitstrings=normalized_bitstrings,
        bitstream=flattened_bitstream,
        counts=dict(sorted(normalized_counts.items())),
        bit_order=bit_order,
        backend_name=str(backend_name),
        entropy_source_type=SIMULATOR_ENTROPY_CLASS,
        is_simulated=True,
        scientific_label=(
            "Simulated Quantum-Circuit Measurements (Qiskit AerSimulator) — "
            "Not True Physical Quantum Entropy"
        ),
        metadata=metadata,
    )


def generate_quantum_bits(
    num_bits: int,
    *,
    num_qubits: int = 8,
    noise_model: NoiseModel | None = None,
    noise_profile: str = "ideal",
    seed_simulator: int | None = None,
    bit_order: str = "qiskit_little_endian",
) -> QRNGExecutionResult:
    """Build and simulate an ``num_qubits`` QRNG circuit for at least ``num_bits`` bits.

    Computes ``shots = math.ceil(num_bits / num_qubits)`` so the returned
    ``QRNGExecutionResult`` preserves exact shot-to-bitstream correspondence
    (``len(result.bitstream) == shots * num_qubits >= num_bits``).
    """
    if isinstance(num_bits, bool) or not isinstance(num_bits, int) or num_bits < 1:
        raise ValueError(f"num_bits must be >= 1, got {num_bits!r}.")

    shots = math.ceil(num_bits / num_qubits)
    circuit = build_qrng_circuit(num_qubits=num_qubits)
    result = execute_qrng_circuit(
        circuit,
        shots=shots,
        noise_model=noise_model,
        noise_profile=noise_profile,
        seed_simulator=seed_simulator,
        bit_order=bit_order,
    )
    result.metadata["requested_min_bits"] = num_bits
    return result
