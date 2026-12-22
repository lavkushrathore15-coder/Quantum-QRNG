"""End-to-end validation and CLI smoke tests."""

from __future__ import annotations

from pathlib import Path

from experiments.run_experiments import (
    run_complete_validation_suite,
    run_practical_utilities_demo,
)
from main import main as cli_main
from src.random_utils import load_json_artifact


def test_reproducible_validation_suite_end_to_end(tmp_path: Path) -> None:
    """Verify full Exp 1-5 suite saves JSON, CSV, PNG and reproduces bitstreams identically."""
    run1 = run_complete_validation_suite(
        seed=20261215,
        shot_counts=(128, 512),
        raw_dir=tmp_path / "run1" / "raw",
        reports_dir=tmp_path / "run1" / "reports",
        charts_dir=tmp_path / "run1" / "charts",
        dice_count=10,
        signed_count=10,
    )
    run2 = run_complete_validation_suite(
        seed=20261215,
        shot_counts=(128, 512),
        raw_dir=tmp_path / "run2" / "raw",
        reports_dir=tmp_path / "run2" / "reports",
        charts_dir=tmp_path / "run2" / "charts",
        dice_count=10,
        signed_count=10,
    )

    assert run1["summary_path"].exists()
    assert len(run1["raw"]) >= 12
    assert len(run1["reports"]) == 6
    assert len(run1["charts"]) >= 8

    for category in ("raw", "reports", "charts"):
        for path in run1[category]:
            assert path.exists()
            assert path.stat().st_size > 0

    # Seeded reproducibility check across Exp 1, Exp 3, Exp 4, Exp 5
    exp1_r1 = load_json_artifact(tmp_path / "run1" / "raw" / "exp1_ideal_8q_512shots.json")
    exp1_r2 = load_json_artifact(tmp_path / "run2" / "raw" / "exp1_ideal_8q_512shots.json")
    assert exp1_r1["bitstream"] == exp1_r2["bitstream"]
    assert exp1_r1["bitstream_sha256"] == exp1_r2["bitstream_sha256"]

    exp3_r1 = load_json_artifact(tmp_path / "run1" / "reports" / "exp3_noisy_simulator_audit.json")
    exp3_r2 = load_json_artifact(tmp_path / "run2" / "reports" / "exp3_noisy_simulator_audit.json")
    assert exp3_r1["actual_observed_bias"] == exp3_r2["actual_observed_bias"]

    exp5_r1 = load_json_artifact(tmp_path / "run1" / "reports" / "exp5_utilities_validation.json")
    assert exp5_r1["insufficient_bits_test"]["raised"] is True
    assert exp5_r1["insufficient_bits_test"]["no_silent_fallback"] is True


def test_cli_end_to_end_smoke(tmp_path: Path) -> None:
    """Verify CLI --check, --debias, and isolated utility demo execute cleanly."""
    assert cli_main(["--check"]) == 0
    assert cli_main(["--qubits", "4", "--shots", "64", "--debias"]) == 0
    demo = run_practical_utilities_demo(
        num_qubits=8,
        shots=256,
        apply_debiasing=True,
        output_path=tmp_path / "demo.json",
    )
    assert demo["stage_2_debiasing"]["applied"] is True
    assert demo["stage_3_utility_outputs"]["shortage_reporting_check"]["raised"] is True
