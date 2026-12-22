"""Unit and integration tests for QRNG circuit construction and Aer execution."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
from matplotlib.figure import Figure
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from experiments.experiment_config import QRNGRunConfig
from experiments.run_experiments import run_single_qrng_experiment
from src.classical_rng import generate_csprng_bits, generate_weak_lcg_bits
from src.noise_simulator import build_noise_model
from src.post_processor import von_neumann_extract, xor_parity_fold
from src.qrng_circuit import (
    build_qrng_circuit,
    export_circuit_diagram,
    render_circuit_figure,
    render_circuit_text,
    summarize_circuit,
)
from src.quantum_backend import (
    DEFAULT_SHOTS,
    REAL_QPU_ENTROPY_CLASS,
    SIMULATOR_ENTROPY_CLASS,
    execute_qrng_circuit,
    generate_quantum_bits,
)
from src.random_utils import compute_sha256_digest, load_json_artifact
from src.stats_validator import evaluate_bitstream


@pytest.mark.parametrize("num_qubits", [1, 2, 4, 8, 12])
def test_qrng_circuit_dimensions_gates_and_measurements(num_qubits: int) -> None:
    """Verify qubit/clbit dimensions, Hadamard gates, and measurement mapping."""
    qc = build_qrng_circuit(num_qubits=num_qubits)

    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == num_qubits
    assert qc.num_clbits == num_qubits

    ops = qc.count_ops()
    assert ops.get("h") == num_qubits
    assert ops.get("measure") == num_qubits

    # Verify each qubit 0..n-1 receives a Hadamard and measures into matching c[i].
    h_qubits = {
        qc.find_bit(inst.qubits[0]).index
        for inst in qc.data
        if inst.operation.name == "h"
    }
    assert h_qubits == set(range(num_qubits))

    measured_pairs = {
        (qc.find_bit(inst.qubits[0]).index, qc.find_bit(inst.clbits[0]).index)
        for inst in qc.data
        if inst.operation.name == "measure"
    }
    assert measured_pairs == {(i, i) for i in range(num_qubits)}

    summary = summarize_circuit(qc)
    assert summary["num_qubits"] == num_qubits
    assert summary["num_clbits"] == num_qubits


def test_qrng_circuit_explicit_reset_and_validation() -> None:
    """Verify explicit reset flag and invalid num_qubits validation."""
    qc_reset = build_qrng_circuit(num_qubits=4, explicit_reset=True, add_barrier=False)
    ops = qc_reset.count_ops()
    assert ops.get("reset") == 4
    assert ops.get("h") == 4
    assert ops.get("measure") == 4
    assert "barrier" not in ops

    for bad_val in (0, -3, True, False, 2.5, "8"):
        with pytest.raises(ValueError):
            build_qrng_circuit(num_qubits=bad_val)  # type: ignore[arg-type]


def test_circuit_diagram_rendering_and_export(tmp_path: Path) -> None:
    """Verify text, Matplotlib figure, and file export for 1-qubit and 8-qubit circuits."""
    qc = build_qrng_circuit(num_qubits=8)

    text_diag = render_circuit_text(qc)
    assert "H" in text_diag
    assert "q_0" in text_diag
    assert "q_7" in text_diag

    fig = render_circuit_figure(qc)
    assert isinstance(fig, Figure)
    plt.close(fig)

    for ext in ("txt", "png", "svg", "tex"):
        out = export_circuit_diagram(qc, tmp_path / f"qrng_8q.{ext}")
        assert out.exists()
        assert out.stat().st_size > 0


@pytest.mark.parametrize("num_qubits,shots", [(1, 2048), (8, 2048), (4, 512)])
def test_aer_execution_shots_bitstream_and_memory_consistency(
    num_qubits: int,
    shots: int,
) -> None:
    """Verify AerSimulator execution, shot counts, chronological memory, and validity."""
    qc = build_qrng_circuit(num_qubits=num_qubits)
    res = execute_qrng_circuit(qc, shots=shots)

    assert res.num_qubits == num_qubits
    assert res.shots == shots
    assert len(res.raw_bitstrings) == shots
    assert len(res.bitstream) == shots * num_qubits
    assert sum(res.counts.values()) == shots
    assert set(res.bitstream).issubset({"0", "1"})
    assert all(len(bs) == num_qubits and set(bs).issubset({"0", "1"}) for bs in res.raw_bitstrings)

    # Confirm aggregated counts exactly match the chronological per-shot memory.
    assert dict(Counter(res.raw_bitstrings)) == res.counts

    # Confirm chronological extraction metadata is recorded.
    assert "get_memory()" in res.metadata["chronological_extraction_method"]


def test_default_shots_constant_and_chronological_order_not_sorted() -> None:
    """Verify default shots is 2048 and raw_bitstrings are not sorted-by-count artifacts."""
    assert DEFAULT_SHOTS == 2048
    qc = build_qrng_circuit(num_qubits=1)
    res = execute_qrng_circuit(qc)

    assert res.shots == 2048
    assert len(res.raw_bitstrings) == 2048
    # A genuine 2048-shot Hadamard run cannot have all '0's before all '1's (or vice versa).
    assert res.raw_bitstrings != sorted(res.raw_bitstrings)
    assert res.raw_bitstrings != sorted(res.raw_bitstrings, reverse=True)


def test_qiskit_bit_ordering_normalization_deterministic() -> None:
    """Verify little-endian vs qubit_order normalization on deterministic |0001> state."""
    q = QuantumRegister(4, "q")
    c = ClassicalRegister(4, "c")
    qc = QuantumCircuit(q, c, name="bit_order_probe")
    qc.x(q[0])  # Set q[0] = 1, q[1..3] = 0
    qc.measure(q, c)

    res_le = execute_qrng_circuit(qc, shots=16, bit_order="qiskit_little_endian")
    assert res_le.raw_bitstrings == ["0001"] * 16
    assert res_le.counts == {"0001": 16}

    res_qo = execute_qrng_circuit(qc, shots=16, bit_order="qubit_order")
    assert res_qo.raw_bitstrings == ["1000"] * 16
    assert res_qo.counts == {"1000": 16}


def test_scientific_simulator_vs_real_qpu_labeling() -> None:
    """Verify AerSimulator outputs are explicitly labeled as simulated, not true QPU entropy."""
    res = generate_quantum_bits(num_bits=1024, num_qubits=8)

    assert res.is_simulated is True
    assert res.entropy_source_type == SIMULATOR_ENTROPY_CLASS
    assert res.entropy_source_type != REAL_QPU_ENTROPY_CLASS
    assert "simulated" in res.scientific_label.lower()
    assert "not true physical quantum entropy" in res.scientific_label.lower()
    assert res.metadata["scientific_distinction"]["is_true_physical_quantum_entropy"] is False
    assert (
        res.metadata["scientific_distinction"]["real_qpu_source_identifier"]
        == REAL_QPU_ENTROPY_CLASS
    )


def test_noisy_execution_and_saving_genuine_raw_output(tmp_path: Path) -> None:
    """Verify noise model integration and saving genuine raw experiment JSON."""
    cfg = QRNGRunConfig(
        experiment_id="test_qrng_8q_128shots_low_noise",
        num_qubits=8,
        shots=128,
        noise_profile="low_noise",
    )
    out_path, _ = run_single_qrng_experiment(cfg, output_dir=tmp_path)
    assert out_path.exists()

    loaded = load_json_artifact(out_path)
    assert loaded["experiment_id"] == cfg.experiment_id
    assert loaded["shots"] == 128
    assert loaded["num_qubits"] == 8
    assert loaded["total_bits"] == 128 * 8
    assert loaded["is_simulated"] is True
    assert loaded["entropy_source_type"] == SIMULATOR_ENTROPY_CLASS
    assert len(loaded["raw_bitstrings"]) == 128
    assert loaded["bitstream_sha256"] == compute_sha256_digest(loaded["bitstream"])
    assert build_noise_model("ideal") is None


def test_stats_validator_post_processing_and_classical_baselines() -> None:
    """Verify post-processing, statistical validation, and classical RNG interoperability."""
    qrng_res = generate_quantum_bits(num_bits=2048, num_qubits=8)
    report = evaluate_bitstream(qrng_res.bitstream, source_label=qrng_res.scientific_label)
    assert report.num_bits == len(qrng_res.bitstream)
    assert 0.0 <= report.shannon_entropy_per_bit <= 1.0
    assert report.total_tests >= 3

    vn = von_neumann_extract(qrng_res.bitstream)
    assert vn.input_bits == len(qrng_res.bitstream)
    assert 0 < vn.output_bits <= vn.input_bits // 2
    assert set(vn.bitstream).issubset({"0", "1"})

    xf = xor_parity_fold(qrng_res.bitstream, group_size=2)
    assert xf.output_bits == len(qrng_res.bitstream) // 2

    csprng = generate_csprng_bits(1024)
    assert len(csprng.bitstream) == 1024

    weak = generate_weak_lcg_bits(1024)
    weak_report = evaluate_bitstream(weak.bitstream, source_label=weak.generator_name)
    assert weak_report.passed_count < weak_report.total_tests
