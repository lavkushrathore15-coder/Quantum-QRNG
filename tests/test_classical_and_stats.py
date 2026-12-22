"""Unit tests for classical PRNG baseline, statistical validator, and comparison outputs."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from experiments.experiment_config import QRNGRunConfig
from experiments.run_experiments import run_all_qrng_experiments
from src.classical_rng import (
    CLASSICAL_PRNG_LABEL,
    generate_classical_bits,
    generate_mt19937_bits,
)
from src.stats_validator import (
    DEFAULT_SIGNIFICANCE_LEVEL,
    analyze_bit_distribution,
    compute_shannon_entropy,
    evaluate_bitstream,
    pearson_chi_square_test,
    wald_wolfowitz_runs_test,
)


@pytest.mark.parametrize("num_bits", [1, 64, 2048, 8192])
def test_classical_rng_configurable_length_and_labeling(num_bits: int) -> None:
    """Verify Python random PRNG baseline generates requested length and warns on security."""
    res = generate_classical_bits(num_bits=num_bits, seed=42)

    assert res.num_bits == num_bits
    assert len(res.bitstream) == num_bits
    assert set(res.bitstream).issubset({"0", "1"})
    assert res.is_cryptographic is False
    assert res.metadata["is_cryptographically_secure"] is False
    assert "classical prng baseline" in res.scientific_label.lower()
    assert "not cryptographically secure" in res.scientific_label.lower()
    assert res.scientific_label == CLASSICAL_PRNG_LABEL

    # Seeded generation via Python random must be reproducible.
    res_repeat = generate_mt19937_bits(num_bits=num_bits, seed=42)
    assert res.bitstream == res_repeat.bitstream


def test_classical_rng_invalid_length_raises() -> None:
    """Reject non-positive or boolean bit counts."""
    for bad in (0, -5, True, False, 12.5):
        with pytest.raises(ValueError):
            generate_classical_bits(num_bits=bad)  # type: ignore[arg-type]


def test_bit_distribution_and_shannon_entropy_edge_cases() -> None:
    """Verify bit distribution metrics and safe Shannon entropy edge-case handling."""
    # Empty input must not crash or raise ZeroDivisionError.
    empty_dist = analyze_bit_distribution("")
    assert empty_dist.num_bits == 0
    assert empty_dist.zeros_count == 0
    assert empty_dist.ones_count == 0
    assert compute_shannon_entropy("") == 0.0

    # Zero-probability edge cases (all-zeros and all-ones) must yield 0.0 bits/bit.
    assert compute_shannon_entropy("0" * 100) == 0.0
    assert compute_shannon_entropy("1" * 100) == 0.0

    # Balanced bitstream yields maximum Shannon entropy = 1.0 bits/bit.
    assert math.isclose(compute_shannon_entropy("01010101"), 1.0, rel_tol=1e-12)

    # Skewed 25% zeros / 75% ones check.
    skewed = "0" * 25 + "1" * 75
    dist = analyze_bit_distribution(skewed)
    assert dist.zeros_count == 25
    assert dist.ones_count == 75
    assert math.isclose(dist.zeros_percentage, 25.0)
    assert math.isclose(dist.ones_percentage, 75.0)
    assert math.isclose(dist.abs_pct_deviation_from_50, 25.0)
    expected_h = -(0.25 * math.log2(0.25) + 0.75 * math.log2(0.75))
    assert math.isclose(compute_shannon_entropy(skewed), expected_h, rel_tol=1e-12)


def test_pearson_chi_square_test_behavior_and_edge_cases() -> None:
    """Verify scipy.stats.chisquare behavior at alpha=0.05 and safe empty handling."""
    assert DEFAULT_SIGNIFICANCE_LEVEL == 0.05

    empty_chi = pearson_chi_square_test("")
    assert empty_chi.passed is False
    assert empty_chi.alpha == 0.05

    biased = "0" * 900 + "1" * 100
    biased_res = pearson_chi_square_test(biased)
    assert biased_res.alpha == 0.05
    assert biased_res.p_value < 0.05
    assert biased_res.passed is False
    assert "reject h0" in biased_res.interpretation.lower()

    balanced = "0011" * 250
    balanced_res = pearson_chi_square_test(balanced)
    assert math.isclose(balanced_res.statistic, 0.0, abs_tol=1e-12)
    assert math.isclose(balanced_res.p_value, 1.0, abs_tol=1e-12)
    assert balanced_res.passed is True
    assert "not proof" in balanced_res.interpretation.lower()


def test_wald_wolfowitz_runs_edge_cases_and_exact_formulas() -> None:
    """Verify Wald-Wolfowitz expected runs, variance, and degenerate edge cases."""
    # Empty, single-bit, all-zero, and all-one cases must return safely without errors.
    for degenerate in ("", "0", "1", "0" * 128, "1" * 128):
        res = wald_wolfowitz_runs_test(degenerate)
        assert res.passed is False
        assert res.details["variance"] == 0.0

    # Hand-checked sequence: "0001110011" -> n=10, n0=5, n1=5, runs=4 ("000","111","00","11").
    seq = "0001110011"
    res = wald_wolfowitz_runs_test(seq)
    expected_r = (2 * 5 * 5) / 10 + 1.0  # 6.0
    expected_var = (2 * 5 * 5 * (2 * 5 * 5 - 10)) / (100 * 9)  # 4000 / 900 = 4.4444...
    expected_z = (4 - expected_r) / math.sqrt(expected_var)
    assert res.details["observed_runs"] == 4
    assert math.isclose(res.details["expected_runs"], expected_r, rel_tol=1e-12)
    assert math.isclose(res.details["variance"], expected_var, rel_tol=1e-12)
    assert math.isclose(res.statistic, expected_z, rel_tol=1e-12)

    # Same 0/1 counts sorted ("0000011111") must produce 2 runs, proving order matters.
    sorted_seq = "".join(sorted(seq))
    sorted_res = wald_wolfowitz_runs_test(sorted_seq)
    assert sorted_res.details["observed_runs"] == 2
    assert sorted_res.details["observed_runs"] != res.details["observed_runs"]


def test_deterministic_alternating_sequence_proves_balance_insufficient() -> None:
    """Demonstrate via 010101... that 50/50 balance + Chi-Square pass != randomness."""
    alternating = "01" * 1024  # 2048 bits: exact 50/50 balance, completely deterministic!
    report = evaluate_bitstream(alternating, source_label="Deterministic Alternating 010101...")

    # Frequency metrics and Chi-Square look "perfect":
    assert report.bit_distribution.zeros_count == 1024
    assert report.bit_distribution.ones_count == 1024
    assert math.isclose(report.bit_distribution.abs_pct_deviation_from_50, 0.0, abs_tol=1e-12)
    assert math.isclose(report.shannon_entropy_per_bit, 1.0, rel_tol=1e-12)
    assert math.isclose(report.chi_square_test.statistic, 0.0, abs_tol=1e-12)
    assert math.isclose(report.chi_square_test.p_value, 1.0, abs_tol=1e-12)
    assert report.chi_square_test.passed is True

    # Chronological Wald-Wolfowitz Runs test catches the periodic alternation immediately:
    ww = report.wald_wolfowitz_runs_test
    assert ww.details["observed_runs"] == 2048
    assert math.isclose(ww.details["expected_runs"], 1025.0, rel_tol=1e-12)
    assert ww.p_value < 0.05
    assert ww.passed is False

    # Overall audit flags failure and retains honest disclaimers:
    assert report.passed_count < report.total_tests
    assert "does not prove" in report.scientific_disclaimer.lower()
    assert "p-value > 0.05" in report.scientific_disclaimer.lower()


def test_comparison_reports_and_charts_generation(tmp_path: Path) -> None:
    """Verify end-to-end report and Matplotlib chart generation on genuine runs."""
    configs = (
        QRNGRunConfig(
            experiment_id="test_qrng_1q_256",
            num_qubits=1,
            shots=256,
            seed_simulator=7,
        ),
        QRNGRunConfig(
            experiment_id="test_qrng_8q_256",
            num_qubits=8,
            shots=256,
            seed_simulator=7,
        ),
    )
    artifacts = run_all_qrng_experiments(
        configs=configs,
        raw_dir=tmp_path / "raw",
        reports_dir=tmp_path / "reports",
        charts_dir=tmp_path / "charts",
        classical_num_bits=2048,
        include_noise_debiasing=False,
    )

    assert len(artifacts["raw"]) == 3
    assert len(artifacts["reports"]) == 2
    assert len(artifacts["charts"]) == 3
    for category_paths in artifacts.values():
        for p in category_paths:
            assert p.exists()
            assert p.stat().st_size > 0
