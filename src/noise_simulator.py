"""Quantum noise modeling and noisy QRNG simulation using Qiskit Aer NoiseModel.

Supports:
    - Configurable asymmetric readout (measurement assignment) errors, including
      the default 10% excited-state relaxation bias P(read 0 | prepared |1>) = 0.10.
    - Configurable depolarizing gate errors.
    - Configurable T1/T2 thermal relaxation noise (``thermal_relaxation_error``).
    - Execution on ``AerSimulator`` preserving chronological shot memory via
      ``memory=True`` / ``get_memory()`` and saving genuine raw noisy outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from qiskit import QuantumCircuit
from qiskit_aer.noise import (
    NoiseModel,
    ReadoutError,
    depolarizing_error,
    thermal_relaxation_error,
)

from src.qrng_circuit import build_qrng_circuit, summarize_circuit
from src.quantum_backend import DEFAULT_SHOTS, QRNGExecutionResult, execute_qrng_circuit
from src.random_utils import compute_sha256_digest, save_json_artifact

DEFAULT_SINGLE_QUBIT_GATES: tuple[str, ...] = (
    "h",
    "u",
    "u1",
    "u2",
    "u3",
    "rz",
    "sx",
    "x",
)

DEFAULT_EXCITED_TO_GROUND_READOUT_ERROR = 0.10

SUPPORTED_NOISE_PROFILES = (
    "ideal",
    "low_noise",
    "moderate_nisq",
    "asymmetric_readout_bias",
)


@dataclass(slots=True)
class NoiseProfileSpec:
    """Metadata describing a configured quantum noise profile."""

    name: str
    description: str
    p_gate_depolarizing: float
    p_readout_0_given_1: float
    p_readout_1_given_0: float
    t1_ns: float | None = None
    t2_ns: float | None = None
    gate_time_ns: float | None = None
    excited_state_population: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize noise specification to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "description": self.description,
            "p_gate_depolarizing": self.p_gate_depolarizing,
            "p_readout_0_given_1": self.p_readout_0_given_1,
            "p_readout_1_given_0": self.p_readout_1_given_0,
            "t1_ns": self.t1_ns,
            "t2_ns": self.t2_ns,
            "gate_time_ns": self.gate_time_ns,
            "excited_state_population": self.excited_state_population,
        }


NOISE_PROFILE_SPECS: dict[str, NoiseProfileSpec] = {
    "ideal": NoiseProfileSpec(
        name="ideal",
        description="Noise-free ideal quantum simulation.",
        p_gate_depolarizing=0.0,
        p_readout_0_given_1=0.0,
        p_readout_1_given_0=0.0,
    ),
    "low_noise": NoiseProfileSpec(
        name="low_noise",
        description="Mild depolarizing gate noise (0.1%) and symmetric readout error (1%).",
        p_gate_depolarizing=0.001,
        p_readout_0_given_1=0.01,
        p_readout_1_given_0=0.01,
    ),
    "moderate_nisq": NoiseProfileSpec(
        name="moderate_nisq",
        description="Depolarizing + T1/T2 thermal relaxation + moderate readout error.",
        p_gate_depolarizing=0.005,
        p_readout_0_given_1=0.03,
        p_readout_1_given_0=0.02,
        t1_ns=80_000.0,
        t2_ns=60_000.0,
        gate_time_ns=50.0,
    ),
    "asymmetric_readout_bias": NoiseProfileSpec(
        name="asymmetric_readout_bias",
        description=(
            "Asymmetric readout assignment bias P(read 0 | state |1>) = 10% "
            "and P(read 1 | state |0>) = 0% simulating |1>->|0> readout decay."
        ),
        p_gate_depolarizing=0.0,
        p_readout_0_given_1=DEFAULT_EXCITED_TO_GROUND_READOUT_ERROR,
        p_readout_1_given_0=0.0,
    ),
}


def _validate_probability(value: float, name: str) -> float:
    """Validate that a probability parameter lies within [0.0, 1.0]."""
    val = float(value)
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be within [0.0, 1.0], got {value!r}.")
    return val


def create_custom_noise_model(
    *,
    p_readout_0_given_1: float = DEFAULT_EXCITED_TO_GROUND_READOUT_ERROR,
    p_readout_1_given_0: float = 0.0,
    p_gate_depolarizing: float = 0.0,
    t1_ns: float | None = None,
    t2_ns: float | None = None,
    gate_time_ns: float | None = None,
    excited_state_population: float = 0.0,
    single_qubit_gates: Sequence[str] = DEFAULT_SINGLE_QUBIT_GATES,
) -> NoiseModel:
    """Build a configurable ``qiskit_aer.noise.NoiseModel``.

    Args:
        p_readout_0_given_1: Probability of reading classical ``0`` when the
            qubit state was ``|1>`` (default ``0.10`` = 10%).
        p_readout_1_given_0: Probability of reading classical ``1`` when the
            qubit state was ``|0>`` (default ``0.0``).
        p_gate_depolarizing: Single-qubit depolarizing error probability.
        t1_ns: Optional amplitude relaxation time T1 in nanoseconds (> 0).
        t2_ns: Optional dephasing time T2 in nanoseconds (must satisfy T2 <= 2*T1).
        gate_time_ns: Gate duration in nanoseconds used with T1/T2 relaxation.
        excited_state_population: Thermal equilibrium |1> population in [0, 1].
        single_qubit_gates: Gate names receiving single-qubit quantum errors.

    Returns:
        Configured Qiskit Aer ``NoiseModel``.
    """
    p01 = _validate_probability(p_readout_0_given_1, "p_readout_0_given_1")
    p10 = _validate_probability(p_readout_1_given_0, "p_readout_1_given_0")
    p_depol = _validate_probability(p_gate_depolarizing, "p_gate_depolarizing")
    eq_pop = _validate_probability(excited_state_population, "excited_state_population")

    has_thermal_params = any(v is not None for v in (t1_ns, t2_ns, gate_time_ns))
    if has_thermal_params:
        if t1_ns is None or t2_ns is None or gate_time_ns is None:
            raise ValueError(
                "t1_ns, t2_ns, and gate_time_ns must all be provided together when "
                "configuring thermal relaxation noise."
            )
        if t1_ns <= 0.0 or t2_ns <= 0.0 or gate_time_ns < 0.0:
            raise ValueError(
                f"Thermal parameters must satisfy t1_ns > 0, t2_ns > 0, gate_time_ns >= 0; "
                f"got t1_ns={t1_ns}, t2_ns={t2_ns}, gate_time_ns={gate_time_ns}."
            )
        if t2_ns > 2.0 * t1_ns:
            raise ValueError(
                f"Physical decoherence constraint violated: t2_ns ({t2_ns}) "
                f"cannot exceed 2 * t1_ns ({2.0 * t1_ns})."
            )

    noise_model = NoiseModel()
    gate_list = list(single_qubit_gates)

    quantum_error = None
    if p_depol > 0.0:
        quantum_error = depolarizing_error(p_depol, 1)

    if has_thermal_params:
        relax_err = thermal_relaxation_error(
            t1=float(t1_ns),
            t2=float(t2_ns),
            time=float(gate_time_ns),
            excited_state_population=eq_pop,
        )
        quantum_error = relax_err if quantum_error is None else quantum_error.compose(relax_err)

    if quantum_error is not None:
        noise_model.add_all_qubit_quantum_error(quantum_error, gate_list)

    # Measurement assignment matrix:
    # Row 0: [P(0|0), P(1|0)], Row 1: [P(0|1), P(1|1)]
    if p10 > 0.0 or p01 > 0.0:
        readout_matrix = [
            [1.0 - p10, p10],
            [p01, 1.0 - p01],
        ]
        noise_model.add_all_qubit_readout_error(ReadoutError(readout_matrix))

    return noise_model


def build_noise_model(profile: str = "ideal") -> NoiseModel | None:
    """Construct a Qiskit Aer ``NoiseModel`` for a named preset profile.

    Returns ``None`` for ``"ideal"`` so callers can run noise-free simulation
    with zero overhead.
    """
    if profile not in NOISE_PROFILE_SPECS:
        raise ValueError(
            f"Unknown noise profile {profile!r}. "
            f"Supported profiles: {SUPPORTED_NOISE_PROFILES}."
        )

    spec = NOISE_PROFILE_SPECS[profile]
    if profile == "ideal":
        return None

    return create_custom_noise_model(
        p_readout_0_given_1=spec.p_readout_0_given_1,
        p_readout_1_given_0=spec.p_readout_1_given_0,
        p_gate_depolarizing=spec.p_gate_depolarizing,
        t1_ns=spec.t1_ns,
        t2_ns=spec.t2_ns,
        gate_time_ns=spec.gate_time_ns,
        excited_state_population=spec.excited_state_population,
    )


def get_noise_profile_summary(profile: str) -> dict[str, Any]:
    """Return a JSON-serializable summary of a noise profile specification."""
    if profile not in NOISE_PROFILE_SPECS:
        raise ValueError(f"Unknown noise profile {profile!r}.")
    return NOISE_PROFILE_SPECS[profile].to_dict()


def run_noisy_qrng_simulation(
    *,
    num_qubits: int = 8,
    shots: int = DEFAULT_SHOTS,
    p_readout_0_given_1: float = DEFAULT_EXCITED_TO_GROUND_READOUT_ERROR,
    p_readout_1_given_0: float = 0.0,
    p_gate_depolarizing: float = 0.0,
    t1_ns: float | None = None,
    t2_ns: float | None = None,
    gate_time_ns: float | None = None,
    noise_profile_label: str | None = None,
    seed_simulator: int | None = None,
    bit_order: str = "qiskit_little_endian",
    circuit: QuantumCircuit | None = None,
) -> QRNGExecutionResult:
    """Run a QRNG circuit under configurable Aer noise while preserving shot memory.

    Delegates execution to ``execute_qrng_circuit`` with ``memory=True`` and
    ``get_memory()`` so chronological shot ordering and simulator provenance
    metadata are preserved.
    """
    target_circuit = circuit if circuit is not None else build_qrng_circuit(num_qubits=num_qubits)
    noise_model = create_custom_noise_model(
        p_readout_0_given_1=p_readout_0_given_1,
        p_readout_1_given_0=p_readout_1_given_0,
        p_gate_depolarizing=p_gate_depolarizing,
        t1_ns=t1_ns,
        t2_ns=t2_ns,
        gate_time_ns=gate_time_ns,
    )
    profile_name = noise_profile_label or (
        f"custom_readout_p01_{p_readout_0_given_1:.2f}_p10_{p_readout_1_given_0:.2f}"
    )

    result = execute_qrng_circuit(
        target_circuit,
        shots=shots,
        noise_model=noise_model,
        noise_profile=profile_name,
        seed_simulator=seed_simulator,
        bit_order=bit_order,
    )
    result.metadata["noise_parameters"] = {
        "p_readout_0_given_1": float(p_readout_0_given_1),
        "p_readout_1_given_0": float(p_readout_1_given_0),
        "p_gate_depolarizing": float(p_gate_depolarizing),
        "t1_ns": t1_ns,
        "t2_ns": t2_ns,
        "gate_time_ns": gate_time_ns,
        "noise_model_basis_gates": list(noise_model.basis_gates),
        "noise_model_instructions": list(noise_model.noise_instructions),
    }
    return result


def save_noisy_measurement_data(
    execution: QRNGExecutionResult,
    output_path: str | Path,
    *,
    experiment_id: str | None = None,
    circuit: QuantumCircuit | None = None,
) -> Path:
    """Persist raw noisy simulation bitstrings, flattened bitstream, and metadata."""
    payload = execution.to_dict(include_raw_bitstrings=True, include_bitstream=True)
    if experiment_id is not None:
        payload["experiment_id"] = experiment_id
    if circuit is not None:
        payload["circuit_summary"] = summarize_circuit(circuit)
    payload["bitstream_sha256"] = compute_sha256_digest(execution.bitstream)
    return save_json_artifact(payload, output_path)
