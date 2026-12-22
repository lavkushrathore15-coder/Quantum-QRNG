"""Unit and integration tests for Aer noise simulation and Von Neumann debiasing."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit_aer.noise import NoiseModel

from experiments.run_experiments import run_noise_and_debiasing_experiment
from src.noise_simulator import (
    DEFAULT_EXCITED_TO_GROUND_READOUT_ERROR,
    NOISE_PROFILE_SPECS,
    build_noise_model,
    create_custom_noise_model,
    run_noisy_qrng_simulation,
    save_noisy_measurement_data,
)
from src.post_processor import (
    VON_NEUMANN_LIMITATIONS,
    von_neumann_extract,
)
from src.random_utils import compute_sha256_digest, load_json_artifact
from src.stats_validator import evaluate_bitstream


def test_default_asymmetric_readout_noise_profile_and_validation() -> None:
    """Verify default 10% |1>->|0> asymmetric readout configuration and parameter bounds."""
    assert DEFAULT_EXCITED_TO_GROUND_READOUT_ERROR == 0.10
    spec = NOISE_PROFILE_SPECS["asymmetric_readout_bias"]
    assert math.isclose(spec.p_readout_0_given_1, 0.10, abs_tol=1e-12)
    assert math.isclose(spec.p_readout_1_given_0, 0.0, abs_tol=1e-12)

    nm = build_noise_model("asymmetric_readout_bias")
    assert isinstance(nm, NoiseModel)
    assert "measure" in nm.noise_instructions

    # Invalid probability bounds must fail clearly.
    for bad_prob in (-0.01, 1.05):
        with pytest.raises(ValueError):
            create_custom_noise_model(p_readout_0_given_1=bad_prob)
        with pytest.raises(ValueError):
            create_custom_noise_model(p_readout_1_given_0=bad_prob)

    # Thermal relaxation constraint T2 <= 2*T1 and complete-triple validation.
    with pytest.raises(ValueError):
        create_custom_noise_model(t1_ns=10_000.0, t2_ns=25_000.0, gate_time_ns=50.0)
    with pytest.raises(ValueError):
        create_custom_noise_model(t1_ns=10_000.0)


def test_asymmetric_readout_error_behavior_on_basis_states() -> None:
    """Verify P(read 0 | |1>) = 10% and P(read 1 | |0>) = 0% physically."""
    # Circuit preparing |0000> -> with P(1|0)=0%, every shot must stay '0000'.
    q0 = QuantumRegister(4, "q")
    c0 = ClassicalRegister(4, "c")
    qc_zero = QuantumCircuit(q0, c0, name="all_zeros")
    qc_zero.measure(q0, c0)

    res_zero = run_noisy_qrng_simulation(
        shots=256,
        p_readout_0_given_1=0.10,
        p_readout_1_given_0=0.0,
        circuit=qc_zero,
        seed_simulator=42,
    )
    assert res_zero.bitstream == "0" * (256 * 4)

    # Circuit preparing |1111> -> with P(0|1)=10%, ~10% of measured bits flip to '0'.
    q1 = QuantumRegister(4, "q")
    c1 = ClassicalRegister(4, "c")
    qc_one = QuantumCircuit(q1, c1, name="all_ones")
    qc_one.x(q1)
    qc_one.measure(q1, c1)

    res_one = run_noisy_qrng_simulation(
        shots=1000,
        p_readout_0_given_1=0.10,
        p_readout_1_given_0=0.0,
        circuit=qc_one,
        seed_simulator=42,
    )
    zeros_fraction = res_one.bitstream.count("0") / len(res_one.bitstream)
    assert 0.07 < zeros_fraction < 0.13


def test_thermal_relaxation_and_chronological_memory_persistence(tmp_path: Path) -> None:
    """Verify T1/T2 thermal relaxation noise execution, memory preservation, and JSON export."""
    res = run_noisy_qrng_simulation(
        num_qubits=4,
        shots=256,
        p_readout_0_given_1=0.10,
        p_readout_1_given_0=0.0,
        t1_ns=50_000.0,
        t2_ns=40_000.0,
        gate_time_ns=100.0,
        seed_simulator=99,
    )

    assert res.is_simulated is True
    assert len(res.raw_bitstrings) == 256
    assert len(res.bitstream) == 256 * 4
    assert dict(Counter(res.raw_bitstrings)) == res.counts
    assert "get_memory()" in res.metadata["chronological_extraction_method"]
    assert res.metadata["noise_parameters"]["t1_ns"] == 50_000.0
    assert res.metadata["noise_parameters"]["t2_ns"] == 40_000.0

    out_path = save_noisy_measurement_data(
        res,
        tmp_path / "noisy_sample.json",
        experiment_id="noisy_sample_test",
    )
    loaded = load_json_artifact(out_path)
    assert loaded["experiment_id"] == "noisy_sample_test"
    assert loaded["metadata"]["noise_parameters"]["p_readout_0_given_1"] == 0.10
    assert loaded["bitstream_sha256"] == compute_sha256_digest(loaded["bitstream"])


@pytest.mark.parametrize(
    "pair,expected_bits,expected_out_count,expected_discarded,expected_eff",
    [
        ("01", "0", 1, 0, 0.5),
        ("10", "1", 1, 0, 0.5),
        ("00", "", 0, 1, 0.0),
        ("11", "", 0, 1, 0.0),
    ],
)
def test_von_neumann_all_four_pair_mappings(
    pair: str,
    expected_bits: str,
    expected_out_count: int,
    expected_discarded: int,
    expected_eff: float,
) -> None:
    """Verify exact pair-to-bit mappings for 01, 10, 00, and 11."""
    res = von_neumann_extract(pair)
    assert res.bitstream == expected_bits
    assert res.pairs_examined == 1
    assert res.pairs_discarded == expected_discarded
    assert res.output_bits == expected_out_count
    assert math.isclose(res.extraction_efficiency, expected_eff, abs_tol=1e-12)


def test_von_neumann_non_overlapping_and_edge_cases() -> None:
    """Verify non-overlapping pairing, odd trailing bit, empty, constant, and invalid inputs."""
    # Combined sequence of all four mappings in non-overlapping pairs: 01 | 10 | 00 | 11
    res_all = von_neumann_extract("01100011")
    assert res_all.bitstream == "01"
    assert res_all.pairs_examined == 4
    assert res_all.pairs_discarded == 2
    assert res_all.output_bits == 2
    assert math.isclose(res_all.extraction_efficiency, 0.25, abs_tol=1e-12)
    assert math.isclose(res_all.pair_acceptance_rate, 0.50, abs_tol=1e-12)

    # Non-overlapping boundary check: "011" -> pair "01" -> "0", trailing "1" ignored (NOT "11").
    res_odd = von_neumann_extract("011")
    assert res_odd.bitstream == "0"
    assert res_odd.pairs_examined == 1
    assert res_odd.pairs_discarded == 0
    assert res_odd.output_bits == 1
    assert res_odd.trailing_unpaired_bits == 1
    assert math.isclose(res_odd.extraction_efficiency, 1.0 / 3.0, rel_tol=1e-12)

    # Empty & single-bit inputs must not crash.
    res_empty = von_neumann_extract("")
    assert res_empty.bitstream == ""
    assert res_empty.pairs_examined == 0
    assert res_empty.pairs_discarded == 0
    assert res_empty.output_bits == 0
    assert res_empty.extraction_efficiency == 0.0

    res_single = von_neumann_extract("1")
    assert res_single.bitstream == ""
    assert res_single.pairs_examined == 0
    assert res_single.trailing_unpaired_bits == 1
    assert res_single.output_bits == 0

    # Constant sequences discard every pair.
    res_zeros = von_neumann_extract("0" * 40)
    assert res_zeros.bitstream == ""
    assert res_zeros.pairs_examined == 20
    assert res_zeros.pairs_discarded == 20
    assert res_zeros.output_bits == 0

    # Invalid characters raise ValueError.
    with pytest.raises(ValueError):
        von_neumann_extract("0102")


def test_von_neumann_limitation_on_correlated_sequence() -> None:
    """Demonstrate that Von Neumann does not repair correlated non-i.i.d. inputs."""
    # Perfectly 50/50 balanced alternating bits ("010101...") violate independence:
    # every non-overlapping pair is "01", so Von Neumann outputs all zeros ("000...").
    correlated = "01" * 100
    res = von_neumann_extract(correlated)
    assert res.output_bits == 100
    assert res.bitstream == "0" * 100
    assert "independent" in res.limitations.lower()
    assert "correlations" in VON_NEUMANN_LIMITATIONS.lower()


def test_ideal_noisy_and_von_neumann_end_to_end_pipeline(tmp_path: Path) -> None:
    """Verify full Ideal vs. Noisy (10% readout bias) vs. Von Neumann pipeline."""
    artifacts = run_noise_and_debiasing_experiment(
        num_qubits=8,
        shots=2048,
        p_readout_0_given_1=0.10,
        p_readout_1_given_0=0.0,
        seed_simulator=123,
        raw_dir=tmp_path / "raw",
        reports_dir=tmp_path / "reports",
        charts_dir=tmp_path / "charts",
    )

    assert len(artifacts["raw"]) == 2
    assert len(artifacts["reports"]) == 2
    assert len(artifacts["charts"]) == 2
    for paths in artifacts.values():
        for p in paths:
            assert p.exists()
            assert p.stat().st_size > 0

    noisy_data = load_json_artifact(artifacts["raw"][0])
    vn_data = load_json_artifact(artifacts["raw"][1])

    noisy_report = evaluate_bitstream(noisy_data["bitstream"], alpha=0.05)
    vn_report = evaluate_bitstream(vn_data["bitstream"], alpha=0.05)

    # 10% |1>->|0> readout decay pushes 1s fraction near ~45% (clearly failing 50/50 Chi-Square).
    assert noisy_report.bit_distribution.ones_percentage < 47.0
    assert noisy_report.chi_square_test.passed is False

    # Von Neumann recovers balance closer to 50/50 and raises Shannon entropy above the biased noisy raw stream.
    assert vn_report.bit_distribution.abs_pct_deviation_from_50 < noisy_report.bit_distribution.abs_pct_deviation_from_50
    assert vn_report.shannon_entropy_per_bit > noisy_report.shannon_entropy_per_bit
