"""Reproducible experimental validation suite (Experiments 1-5) for Quantum-QRNG.

Executes genuine simulations, classical PRNG baselines, asymmetric readout
noise tests, Von Neumann debiasing, and practical utility formatting, persisting
machine-readable JSON reports, chronological CSV bitstreams, and PNG charts.
"""

from __future__ import annotations

import argparse
import csv
import os
import platform
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np
import pandas as pd
import plotly
import qiskit
import qiskit_aer
import scipy
import streamlit
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

# Support running either as `python -m experiments.run_experiments` or directly.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

if os.environ.get("QRNG_TEMP_STEVEDORE") == "1":
    import stevedore._cache as _stevedore_cache

    _sc_dir = os.path.join(tempfile.gettempdir(), "quantum_qrng_stevedore_cache")
    os.makedirs(_sc_dir, exist_ok=True)
    _stevedore_cache._c._dir = _sc_dir

from experiments.experiment_config import (  # noqa: E402
    CHARTS_DIR,
    DEFAULT_ALTERNATING_CONTROL_BITS,
    DEFAULT_CLASSICAL_COMPARISON_BITS,
    DEFAULT_NOISY_READOUT_CONFIG,
    DEFAULT_QRNG_EXPERIMENTS,
    DEFAULT_REPRODUCIBLE_SEED,
    DEFAULT_VALIDATION_SHOTS,
    RAW_RESULTS_DIR,
    REPORTS_DIR,
    QRNGRunConfig,
)
from src.classical_rng import ClassicalRNGResult, generate_classical_bits  # noqa: E402
from src.noise_simulator import (  # noqa: E402
    DEFAULT_EXCITED_TO_GROUND_READOUT_ERROR,
    build_noise_model,
    run_noisy_qrng_simulation,
    save_noisy_measurement_data,
)
from src.post_processor import (  # noqa: E402
    VON_NEUMANN_LIMITATIONS,
    PostProcessingResult,
    von_neumann_extract,
)
from src.qrng_circuit import (  # noqa: E402
    build_qrng_circuit,
    export_circuit_diagram,
    summarize_circuit,
)
from src.quantum_backend import (  # noqa: E402
    SIMULATOR_SCIENTIFIC_DISCLAIMER,
    QRNGExecutionResult,
    execute_qrng_circuit,
)
from src.random_utils import (  # noqa: E402
    InsufficientBitsError,
    RandomBitstreamConsumer,
    compute_sha256_digest,
    save_json_artifact,
    utc_timestamp_iso,
)
from src.stats_validator import (  # noqa: E402
    DEFAULT_SIGNIFICANCE_LEVEL,
    STATISTICAL_AUDIT_DISCLAIMER,
    RandomnessReport,
    evaluate_bitstream,
)


def collect_dependency_versions() -> dict[str, str]:
    """Return exact runtime package versions for experiment provenance."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "qiskit": qiskit.__version__,
        "qiskit_aer": qiskit_aer.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
        "plotly": plotly.__version__,
        "streamlit": streamlit.__version__,
    }


def write_shots_csv(bitstrings: Sequence[str], output_path: Path) -> Path:
    """Persist chronological per-shot bitstrings and decimal values as CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["shot_index", "bitstring", "decimal_value"])
        for idx, bs in enumerate(bitstrings):
            writer.writerow([idx, bs, int(bs, 2)])
    return output_path


def write_bitstream_chunks_csv(
    bitstream: str,
    output_path: Path,
    *,
    chunk_bits: int = 8,
) -> Path:
    """Persist a bitstream in fixed-width bit chunks as CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    usable = (len(bitstream) // chunk_bits) * chunk_bits
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["chunk_index", "bit_offset", f"bits_{chunk_bits}b", "decimal_value"])
        for chunk_idx, offset in enumerate(range(0, usable, chunk_bits)):
            chunk = bitstream[offset : offset + chunk_bits]
            writer.writerow([chunk_idx, offset, chunk, int(chunk, 2)])
    return output_path


def interpret_audit_report(report: RandomnessReport, context_note: str = "") -> str:
    """Build a factual interpretation directly from measured statistical outcomes."""
    bd = report.bit_distribution
    chi = report.chi_square_test
    ww = report.wald_wolfowitz_runs_test
    chi_status = "PASS (p > alpha)" if chi.passed else "FAIL (reject H0)"
    ww_status = "PASS (p > alpha)" if ww.passed else "FAIL (reject H0)"
    msg = (
        f"Measured {report.num_bits} bits: {bd.zeros_percentage:.3f}% zeros / "
        f"{bd.ones_percentage:.3f}% ones (|diff from 50%| = {bd.abs_pct_deviation_from_50:.3f}%), "
        f"Shannon H = {report.shannon_entropy_per_bit:.6f} bits/bit. "
        f"Chi-Square = {chi.statistic:.4f} (p = {chi.p_value:.4g}, {chi_status}); "
        f"Wald-Wolfowitz Runs = {ww.details['observed_runs']}/{ww.details['expected_runs']:.1f} "
        f"(Z = {ww.statistic:.4f}, p = {ww.p_value:.4g}, {ww_status}). "
        f"Overall {report.passed_count}/{report.total_tests} checks had p > {report.significance_level:.2f}."
    )
    if context_note:
        return f"{msg} {context_note}"
    return msg


def run_single_qrng_experiment(
    config: QRNGRunConfig,
    *,
    output_dir: Path = RAW_RESULTS_DIR,
) -> tuple[Path, QRNGExecutionResult]:
    """Build circuit, run AerSimulator with memory=True, and save raw JSON output."""
    circuit = build_qrng_circuit(num_qubits=config.num_qubits)
    noise_model = build_noise_model(config.noise_profile)

    execution = execute_qrng_circuit(
        circuit,
        shots=config.shots,
        noise_model=noise_model,
        noise_profile=config.noise_profile,
        seed_simulator=config.seed_simulator,
        bit_order=config.bit_order,
    )

    payload = execution.to_dict(include_raw_bitstrings=True, include_bitstream=True)
    payload["experiment_id"] = config.experiment_id
    payload["description"] = config.description
    payload["circuit_summary"] = summarize_circuit(circuit)
    payload["bitstream_sha256"] = compute_sha256_digest(execution.bitstream)
    payload["dependency_versions"] = collect_dependency_versions()

    output_path = output_dir / f"{config.experiment_id}.json"
    saved_path = save_json_artifact(payload, output_path)
    return saved_path, execution


def run_classical_baseline_experiment(
    num_bits: int = DEFAULT_CLASSICAL_COMPARISON_BITS,
    *,
    experiment_id: str = "classical_random_16384bits",
    seed: int | None = None,
    output_dir: Path = RAW_RESULTS_DIR,
) -> tuple[Path, dict[str, Any]]:
    """Run Python ``random`` PRNG baseline and persist genuine raw output."""
    res = generate_classical_bits(num_bits=num_bits, seed=seed)
    payload = res.to_dict(include_bitstream=True)
    payload["experiment_id"] = experiment_id
    payload["bitstream_sha256"] = compute_sha256_digest(res.bitstream)
    payload["dependency_versions"] = collect_dependency_versions()
    output_path = output_dir / f"{experiment_id}.json"
    saved_path = save_json_artifact(payload, output_path)
    return saved_path, payload


def _save_figure(fig: Figure, path: Path, dpi: int = 180) -> Path:
    """Render an OOP Matplotlib Figure via Agg canvas without touching global GUI state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def generate_comparison_charts(
    reports: Sequence[tuple[str, RandomnessReport]],
    *,
    charts_dir: Path = CHARTS_DIR,
) -> list[Path]:
    """Create clear Matplotlib comparison charts under ``results/charts/``."""
    labels = [label for label, _ in reports]
    short_labels = [lbl.replace(" (", "\n(") for lbl in labels]
    x_pos = list(range(len(reports)))

    # 1. Bit Distribution Comparison Chart (0% vs 1% against 50% ideal baseline)
    fig_dist = Figure(figsize=(10.5, 5.5))
    ax = fig_dist.add_subplot(1, 1, 1)
    width = 0.36
    zeros_pct = [rep.bit_distribution.zeros_percentage for _, rep in reports]
    ones_pct = [rep.bit_distribution.ones_percentage for _, rep in reports]

    bars_0 = ax.bar([x - width / 2 for x in x_pos], zeros_pct, width, label="0 bits (%)", color="#2b5c8f")
    bars_1 = ax.bar([x + width / 2 for x in x_pos], ones_pct, width, label="1 bits (%)", color="#e07a38")
    ax.axhline(50.0, color="#333333", linestyle="--", linewidth=1.2, label="Expected 50.0%")
    ax.set_ylim(0, 64)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Bit Distribution Comparison: Ideal Quantum Simulator vs. Classical PRNG", pad=28)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_labels, fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    for bar in list(bars_0) + list(bars_1):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.2f}%", ha="center", va="bottom", fontsize=8)

    chart_dist = _save_figure(fig_dist, charts_dir / "bit_distribution_comparison.png")

    # 2. Statistical Hypothesis Test p-Values
    fig_pval = Figure(figsize=(10.5, 5.6))
    ax_p = fig_pval.add_subplot(1, 1, 1)
    chi_pvals = [rep.chi_square_test.p_value for _, rep in reports]
    runs_pvals = [rep.wald_wolfowitz_runs_test.p_value for _, rep in reports]

    bars_chi = ax_p.bar([x - width / 2 for x in x_pos], chi_pvals, width, label="Pearson Chi-Square p-value", color="#2e8b57")
    bars_runs = ax_p.bar([x + width / 2 for x in x_pos], runs_pvals, width, label="Wald-Wolfowitz Runs p-value", color="#6a5acd")
    ax_p.axhline(DEFAULT_SIGNIFICANCE_LEVEL, color="#c0392b", linestyle="--", linewidth=1.5, label=f"alpha = {DEFAULT_SIGNIFICANCE_LEVEL:.2f}")
    ax_p.set_ylim(0, 1.14)
    ax_p.set_ylabel("p-value")
    ax_p.set_title("Statistical Randomness Audit p-Values (p > 0.05 = Insufficient Evidence to Reject H0)", pad=28)
    ax_p.set_xticks(x_pos)
    ax_p.set_xticklabels(short_labels, fontsize=9)
    ax_p.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=True, fontsize=8.5)
    ax_p.grid(axis="y", alpha=0.25)

    for bar in list(bars_chi) + list(bars_runs):
        h = bar.get_height()
        label_txt = f"{h:.3f}" if h >= 0.001 or h == 0.0 else f"{h:.1e}"
        ax_p.text(bar.get_x() + bar.get_width() / 2, h + 0.025, label_txt, ha="center", va="bottom", fontsize=8)

    chart_pval = _save_figure(fig_pval, charts_dir / "statistical_tests_pvalues.png")

    # 3. Entropy & Runs Ratio
    compact_labels = [
        lbl.replace("Ideal Quantum Sim ", "Quantum Sim\n")
        .replace("Classical PRNG ", "Classical PRNG\n")
        .replace("Alternating Control ", "Alternating\n")
        for lbl in labels
    ]
    fig_er = Figure(figsize=(13, 5.2))
    ax_e = fig_er.add_subplot(1, 2, 1)
    entropies = [rep.shannon_entropy_per_bit for _, rep in reports]
    bars_e = ax_e.bar(x_pos, entropies, width=0.48, color="#1f77b4")
    ax_e.axhline(1.0, color="#333333", linestyle="--", linewidth=1.2, label="Theoretical Max (1.0)")
    ax_e.set_ylim(0, 1.14)
    ax_e.set_ylabel("Shannon Entropy (bits / bit)")
    ax_e.set_title("Shannon Entropy H(X)")
    ax_e.set_xticks(x_pos)
    ax_e.set_xticklabels(compact_labels, fontsize=8.5)
    ax_e.legend(loc="lower right", frameon=True)
    ax_e.grid(axis="y", alpha=0.25)
    for bar in bars_e:
        h = bar.get_height()
        ax_e.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.5f}", ha="center", fontsize=8)

    ax_r = fig_er.add_subplot(1, 2, 2)
    run_ratios = [
        rep.wald_wolfowitz_runs_test.details["observed_runs"]
        / rep.wald_wolfowitz_runs_test.details["expected_runs"]
        for _, rep in reports
    ]
    colors_r = ["#2e8b57" if rep.wald_wolfowitz_runs_test.passed else "#c0392b" for _, rep in reports]
    bars_r = ax_r.bar(x_pos, run_ratios, width=0.48, color=colors_r)
    ax_r.axhline(1.0, color="#333333", linestyle="--", linewidth=1.2, label="Expected Ratio (1.0)")
    ax_r.set_ylim(0, max(run_ratios) * 1.2)
    ax_r.set_ylabel("Observed Runs / Expected Runs")
    ax_r.set_title("Wald-Wolfowitz Runs Ratio (Green = p > 0.05, Red = Rejected)")
    ax_r.set_xticks(x_pos)
    ax_r.set_xticklabels(compact_labels, fontsize=8.5)
    ax_r.legend(loc="upper left", frameon=True)
    ax_r.grid(axis="y", alpha=0.25)
    for bar in bars_r:
        h = bar.get_height()
        ax_r.text(bar.get_x() + bar.get_width() / 2, h + 0.04, f"{h:.3f}", ha="center", fontsize=8)

    fig_er.suptitle("Why Frequency Balance Alone Is Insufficient: Entropy vs. Chronological Runs", fontsize=11.5, y=0.98)
    fig_er.subplots_adjust(wspace=0.26, top=0.84)
    chart_er = _save_figure(fig_er, charts_dir / "entropy_and_runs_comparison.png")

    return [chart_dist, chart_pval, chart_er]


def generate_noise_debiasing_charts(
    reports: Sequence[tuple[str, RandomnessReport]],
    extraction: PostProcessingResult,
    *,
    charts_dir: Path = CHARTS_DIR,
    dist_filename: str = "noise_debiasing_distribution_and_entropy.png",
    audit_filename: str = "noise_debiasing_audit_pvalues.png",
) -> list[Path]:
    """Generate Matplotlib charts comparing Ideal vs. Noisy vs. Von Neumann Extracted."""
    labels = [label for label, _ in reports]
    x_pos = list(range(len(reports)))
    width = 0.36

    fig_de = Figure(figsize=(13, 5.4))
    ax_b = fig_de.add_subplot(1, 2, 1)
    zeros_pct = [rep.bit_distribution.zeros_percentage for _, rep in reports]
    ones_pct = [rep.bit_distribution.ones_percentage for _, rep in reports]
    bars_0 = ax_b.bar([x - width / 2 for x in x_pos], zeros_pct, width, label="0 bits (%)", color="#2b5c8f")
    bars_1 = ax_b.bar([x + width / 2 for x in x_pos], ones_pct, width, label="1 bits (%)", color="#e07a38")
    ax_b.axhline(50.0, color="#333333", linestyle="--", linewidth=1.2, label="Ideal 50.0%")
    ax_b.set_ylim(0, 68)
    ax_b.set_ylabel("Percentage (%)")
    ax_b.set_title("Bit Distribution (0s vs. 1s)", pad=26)
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(labels, fontsize=8.8)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=True, fontsize=8.2)
    ax_b.grid(axis="y", alpha=0.25)
    for bar in list(bars_0) + list(bars_1):
        h = bar.get_height()
        ax_b.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.2f}%", ha="center", va="bottom", fontsize=8)

    ax_h = fig_de.add_subplot(1, 2, 2)
    entropies = [rep.shannon_entropy_per_bit for _, rep in reports]
    bar_colors = ["#2e8b57", "#c0392b", "#1f77b4"]
    bars_h = ax_h.bar(x_pos, entropies, width=0.48, color=bar_colors[: len(reports)])
    ax_h.axhline(1.0, color="#333333", linestyle="--", linewidth=1.2, label="Max Entropy (1.0)")
    ax_h.set_ylim(0.95, 1.012)
    ax_h.set_ylabel("Shannon Entropy (bits / bit)")
    ax_h.set_title("Shannon Entropy H(X) — Zoomed [0.95, 1.01]", pad=26)
    ax_h.set_xticks(x_pos)
    ax_h.set_xticklabels(labels, fontsize=8.8)
    ax_h.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax_h.grid(axis="y", alpha=0.25)
    for bar in bars_h:
        h = bar.get_height()
        ax_h.text(bar.get_x() + bar.get_width() / 2, h + 0.0012, f"{h:.5f}", ha="center", va="bottom", fontsize=8)

    fig_de.suptitle("Impact of 10% Asymmetric Readout Decay P(0|1)=0.10 & Von Neumann Debiasing", fontsize=11.5, y=0.99)
    fig_de.subplots_adjust(wspace=0.25, top=0.82)
    chart_de = _save_figure(fig_de, charts_dir / dist_filename)

    fig_pa = Figure(figsize=(13, 5.4))
    ax_pv = fig_pa.add_subplot(1, 2, 1)
    chi_pvals = [rep.chi_square_test.p_value for _, rep in reports]
    runs_pvals = [rep.wald_wolfowitz_runs_test.p_value for _, rep in reports]
    bars_chi = ax_pv.bar([x - width / 2 for x in x_pos], chi_pvals, width, label="Pearson Chi-Square p-value", color="#2e8b57")
    bars_runs = ax_pv.bar([x + width / 2 for x in x_pos], runs_pvals, width, label="Wald-Wolfowitz Runs p-value", color="#6a5acd")
    ax_pv.axhline(DEFAULT_SIGNIFICANCE_LEVEL, color="#c0392b", linestyle="--", linewidth=1.4, label=f"alpha = {DEFAULT_SIGNIFICANCE_LEVEL:.2f}")
    ax_pv.set_ylim(0, 1.15)
    ax_pv.set_ylabel("p-value")
    ax_pv.set_title("Chi-Square & Runs Audit p-Values", pad=26)
    ax_pv.set_xticks(x_pos)
    ax_pv.set_xticklabels(labels, fontsize=8.8)
    ax_pv.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=True, fontsize=7.8)
    ax_pv.grid(axis="y", alpha=0.25)
    for bar in list(bars_chi) + list(bars_runs):
        h = bar.get_height()
        txt = f"{h:.3f}" if h >= 0.001 or h == 0.0 else f"{h:.1e}"
        ax_pv.text(bar.get_x() + bar.get_width() / 2, h + 0.025, txt, ha="center", fontsize=8)

    ax_vn = fig_pa.add_subplot(1, 2, 2)
    pair_counts = extraction.metadata["pair_counts"]
    pair_labels = ["01 -> emit 0", "10 -> emit 1", "00 (discard)", "11 (discard)"]
    pair_vals = [pair_counts["01"], pair_counts["10"], pair_counts["00"], pair_counts["11"]]
    pair_colors = ["#2b5c8f", "#e07a38", "#95a5a6", "#7f8c8d"]
    bars_vn = ax_vn.bar(range(4), pair_vals, width=0.55, color=pair_colors)
    ax_vn.set_ylim(0, max(pair_vals) * 1.22)
    ax_vn.set_ylabel("Pair Count")
    ax_vn.set_title(f"Von Neumann Pair Breakdown (eff={extraction.extraction_efficiency:.2%})", pad=26)
    ax_vn.set_xticks(range(4))
    ax_vn.set_xticklabels(pair_labels, fontsize=8.5)
    ax_vn.grid(axis="y", alpha=0.25)
    for bar in bars_vn:
        h = int(bar.get_height())
        ax_vn.text(bar.get_x() + bar.get_width() / 2, h + max(pair_vals) * 0.025, f"{h}", ha="center", fontsize=8.5)

    fig_pa.suptitle("Statistical Audit Recovery & Extraction Yield Under 10% Asymmetric Readout Error", fontsize=11.5, y=0.99)
    fig_pa.subplots_adjust(wspace=0.25, top=0.82)
    chart_pa = _save_figure(fig_pa, charts_dir / audit_filename)

    return [chart_de, chart_pa]


def write_comparison_reports(
    entries: Sequence[tuple[str, str, RandomnessReport]],
    *,
    reports_dir: Path = REPORTS_DIR,
    filename_stem: str = "qrng_vs_classical_comparison",
    title: str = "Quantum Simulator QRNG vs. Classical PRNG Statistical Comparison",
    extra_notes: Sequence[str] = (),
    extraction_summary: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Generate JSON and Markdown comparison reports in ``results/reports/``."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    json_payload: dict[str, Any] = {
        "generated_utc": utc_timestamp_iso(),
        "significance_level": DEFAULT_SIGNIFICANCE_LEVEL,
        "dependency_versions": collect_dependency_versions(),
        "simulator_disclaimer": SIMULATOR_SCIENTIFIC_DISCLAIMER,
        "statistical_audit_disclaimer": STATISTICAL_AUDIT_DISCLAIMER,
        "sources": [
            {
                "short_name": short_name,
                "scientific_label": sci_label,
                "report": report.to_dict(),
            }
            for short_name, sci_label, report in entries
        ],
    }
    if extraction_summary is not None:
        json_payload["von_neumann_extraction"] = extraction_summary

    json_path = save_json_artifact(json_payload, reports_dir / f"{filename_stem}.json")

    lines: list[str] = [
        f"# {title}",
        "",
        f"Generated (UTC): `{json_payload['generated_utc']}`  ",
        f"Significance level: `alpha = {DEFAULT_SIGNIFICANCE_LEVEL:.2f}`",
        "",
        "## Scientific & Statistical Disclaimers",
        "",
        f"- **Simulator Provenance:** {SIMULATOR_SCIENTIFIC_DISCLAIMER}",
        f"- **Statistical Interpretation:** {STATISTICAL_AUDIT_DISCLAIMER}",
    ]
    for note in extra_notes:
        lines.append(f"- {note}")

    if extraction_summary is not None:
        lines.extend(
            [
                "",
                "## Von Neumann Extractor Yield Summary",
                "",
                f"- **Input bits:** {extraction_summary['input_bits']}",
                f"- **Pairs examined:** {extraction_summary['pairs_examined']}",
                f"- **Pairs discarded (00 / 11):** {extraction_summary['pairs_discarded']}",
                f"- **Output bits (01 -> 0, 10 -> 1):** {extraction_summary['output_bits']}",
                f"- **Extraction efficiency (`output_bits / input_bits`):** {extraction_summary['extraction_efficiency']:.4%}",
                f"- **Pair acceptance rate (`output_bits / pairs_examined`):** {extraction_summary['pair_acceptance_rate']:.4%}",
                f"- **Important Limitations:** {extraction_summary['limitations']}",
            ]
        )

    lines.extend(
        [
            "",
            "## Summary Table",
            "",
            "| Source | Bits | 0s (%) | 1s (%) | \\|Diff from 50%\\| | Shannon H (bits/bit) | Chi-Square Stat | Chi-Square p-value | Runs Obs / Exp | Runs Z | Runs p-value |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
        ]
    )

    for short_name, _, rep in entries:
        bd = rep.bit_distribution
        chi = rep.chi_square_test
        ww = rep.wald_wolfowitz_runs_test
        obs_runs = ww.details["observed_runs"]
        exp_runs = ww.details["expected_runs"]
        clean_name = short_name.replace("\n", " ")
        lines.append(
            f"| {clean_name} | {rep.num_bits} | {bd.zeros_percentage:.3f}% | "
            f"{bd.ones_percentage:.3f}% | {bd.abs_pct_deviation_from_50:.3f}% | "
            f"{rep.shannon_entropy_per_bit:.6f} | {chi.statistic:.4f} | "
            f"{chi.p_value:.4g} | {obs_runs} / {exp_runs:.1f} | "
            f"{ww.statistic:.4f} | {ww.p_value:.4g} |"
        )

    lines.extend(["", "## Detailed Per-Source Audit", ""])
    for short_name, sci_label, rep in entries:
        clean_name = short_name.replace("\n", " ")
        lines.extend(
            [
                f"### {clean_name}",
                f"- **Classification:** {sci_label}",
                f"- **Bit Distribution:** {rep.zeros_count} zeros ({rep.bit_distribution.zeros_percentage:.3f}%), "
                f"{rep.ones_count} ones ({rep.bit_distribution.ones_percentage:.3f}%), "
                f"deviation from 50/50 = {rep.bit_distribution.abs_pct_deviation_from_50:.3f}%",
                f"- **Shannon Entropy:** {rep.shannon_entropy_per_bit:.6f} bits/bit (max 1.0)",
                f"- **Overall Audit:** {rep.audit_summary}",
            ]
        )
        for test in rep.tests:
            status = "PASS (p > 0.05)" if test.passed else "REJECT H0 (p <= 0.05)"
            lines.append(
                f"  - **{test.name}**: `{status}` | stat=`{test.statistic:.4f}`, "
                f"p-value=`{test.p_value:.6g}` — {test.interpretation}"
            )
        lines.append("")

    md_path = reports_dir / f"{filename_stem}.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def run_noise_and_debiasing_experiment(
    *,
    ideal_execution: QRNGExecutionResult | None = None,
    num_qubits: int = 8,
    shots: int = 2048,
    p_readout_0_given_1: float = DEFAULT_EXCITED_TO_GROUND_READOUT_ERROR,
    p_readout_1_given_0: float = 0.0,
    t1_ns: float | None = None,
    t2_ns: float | None = None,
    gate_time_ns: float | None = None,
    seed_simulator: int | None = None,
    raw_dir: Path = RAW_RESULTS_DIR,
    reports_dir: Path = REPORTS_DIR,
    charts_dir: Path = CHARTS_DIR,
) -> dict[str, list[Path]]:
    """Run Ideal vs. Noisy (default 10% |1>->|0> readout bias) vs. Von Neumann audit."""
    if ideal_execution is None:
        ideal_circuit = build_qrng_circuit(num_qubits=num_qubits)
        ideal_execution = execute_qrng_circuit(
            ideal_circuit,
            shots=shots,
            noise_model=None,
            noise_profile="ideal",
            seed_simulator=seed_simulator,
        )

    noisy_circuit = build_qrng_circuit(num_qubits=num_qubits)
    noisy_execution = run_noisy_qrng_simulation(
        num_qubits=num_qubits,
        shots=shots,
        p_readout_0_given_1=p_readout_0_given_1,
        p_readout_1_given_0=p_readout_1_given_0,
        t1_ns=t1_ns,
        t2_ns=t2_ns,
        gate_time_ns=gate_time_ns,
        noise_profile_label=DEFAULT_NOISY_READOUT_CONFIG.noise_profile,
        seed_simulator=seed_simulator,
        circuit=noisy_circuit,
    )
    noisy_raw_path = save_noisy_measurement_data(
        noisy_execution,
        raw_dir / f"{DEFAULT_NOISY_READOUT_CONFIG.experiment_id}.json",
        experiment_id=DEFAULT_NOISY_READOUT_CONFIG.experiment_id,
        circuit=noisy_circuit,
    )

    vn_result = von_neumann_extract(noisy_execution.bitstream)
    vn_payload = vn_result.to_dict(include_bitstream=True)
    vn_payload["experiment_id"] = f"{DEFAULT_NOISY_READOUT_CONFIG.experiment_id}_von_neumann"
    vn_payload["source_raw_experiment_id"] = DEFAULT_NOISY_READOUT_CONFIG.experiment_id
    vn_payload["source_raw_bitstream_sha256"] = compute_sha256_digest(noisy_execution.bitstream)
    vn_payload["extracted_bitstream_sha256"] = compute_sha256_digest(vn_result.bitstream)
    vn_payload["is_simulated"] = True
    vn_payload["scientific_label"] = "Von Neumann Extracted Output from Simulated Noisy Quantum Measurements"
    vn_raw_path = save_json_artifact(
        vn_payload,
        raw_dir / f"{DEFAULT_NOISY_READOUT_CONFIG.experiment_id}_von_neumann.json",
    )

    ideal_report = evaluate_bitstream(ideal_execution.bitstream, source_label=f"Ideal Simulator ({num_qubits}q, {shots} shots)", alpha=DEFAULT_SIGNIFICANCE_LEVEL)
    noisy_report = evaluate_bitstream(noisy_execution.bitstream, source_label=f"Noisy Simulator P(0|1)={p_readout_0_given_1:.0%}", alpha=DEFAULT_SIGNIFICANCE_LEVEL)
    vn_report = evaluate_bitstream(vn_result.bitstream, source_label="Von Neumann Extracted Output", alpha=DEFAULT_SIGNIFICANCE_LEVEL)

    entries: list[tuple[str, str, RandomnessReport]] = [
        (f"Ideal Simulator\n({num_qubits}q, {shots} shots)", ideal_execution.scientific_label, ideal_report),
        (f"Noisy Simulator\n(P(0|1)={p_readout_0_given_1:.0%})", f"{noisy_execution.scientific_label} [Asymmetric readout P(0|1)={p_readout_0_given_1:.0%}]", noisy_report),
        (f"Von Neumann\n({vn_result.output_bits} bits)", f"Von Neumann Pair-Extracted Bitstream ({vn_result.extraction_efficiency:.2%} yield)", vn_report),
    ]

    report_paths = list(
        write_comparison_reports(
            entries,
            reports_dir=reports_dir,
            filename_stem="ideal_vs_noisy_vs_von_neumann_comparison",
            title="Ideal Simulator vs. Noisy Simulator (10% Readout Bias) vs. Von Neumann Extraction",
            extra_notes=(f"**Von Neumann Limitations:** {VON_NEUMANN_LIMITATIONS}",),
            extraction_summary=vn_result.to_dict(include_bitstream=False),
        )
    )
    chart_paths = generate_noise_debiasing_charts(
        [(short_name, rep) for short_name, _, rep in entries],
        extraction=vn_result,
        charts_dir=charts_dir,
    )

    return {
        "raw": [noisy_raw_path, vn_raw_path],
        "reports": report_paths,
        "charts": chart_paths,
    }


def _generate_exp1_chart(
    ideal_runs: Sequence[tuple[str, QRNGExecutionResult, RandomnessReport]],
    output_path: Path,
) -> Path:
    """Create shot-scaling & distribution PNG chart for Experiment 1."""
    fig = Figure(figsize=(13.2, 5.2))
    labels = [lbl for lbl, _, _ in ideal_runs]
    x_pos = list(range(len(ideal_runs)))
    width = 0.34

    ax1 = fig.add_subplot(1, 2, 1)
    z_pct = [rep.bit_distribution.zeros_percentage for _, _, rep in ideal_runs]
    o_pct = [rep.bit_distribution.ones_percentage for _, _, rep in ideal_runs]
    b0 = ax1.bar([x - width / 2 for x in x_pos], z_pct, width, label="0s (%)", color="#2b5c8f")
    b1 = ax1.bar([x + width / 2 for x in x_pos], o_pct, width, label="1s (%)", color="#e07a38")
    ax1.axhline(50.0, color="#333333", linestyle="--", linewidth=1.2, label="Expected 50%")
    ax1.set_ylim(0, 64)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("Exp 1: Ideal Simulator Bit Balance Across Shot Counts", pad=24)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=True, fontsize=8.2)
    ax1.grid(axis="y", alpha=0.25)
    for bar in list(b0) + list(b1):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.2f}%", ha="center", fontsize=8)

    ax2 = fig.add_subplot(1, 2, 2)
    chi_p = [rep.chi_square_test.p_value for _, _, rep in ideal_runs]
    run_p = [rep.wald_wolfowitz_runs_test.p_value for _, _, rep in ideal_runs]
    bc = ax2.bar([x - width / 2 for x in x_pos], chi_p, width, label="Chi-Square p", color="#2e8b57")
    br = ax2.bar([x + width / 2 for x in x_pos], run_p, width, label="Runs Test p", color="#6a5acd")
    ax2.axhline(DEFAULT_SIGNIFICANCE_LEVEL, color="#c0392b", linestyle="--", linewidth=1.4, label=f"alpha = {DEFAULT_SIGNIFICANCE_LEVEL:.2f}")
    ax2.set_ylim(0, 1.16)
    ax2.set_ylabel("p-value")
    ax2.set_title("Exp 1: Statistical p-Values (AerSimulator)", pad=24)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=True, fontsize=8.2)
    ax2.grid(axis="y", alpha=0.25)
    for bar in list(bc) + list(br):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.025, f"{h:.3f}", ha="center", fontsize=8)

    fig.suptitle("Experiment 1: Ideal Quantum Simulator Validation (Multiple Shots)", fontsize=11.5, y=0.99)
    fig.subplots_adjust(wspace=0.25, top=0.82)
    return _save_figure(fig, output_path)


def _generate_exp3_chart(
    ideal_pair: tuple[str, RandomnessReport],
    noisy_pair: tuple[str, RandomnessReport],
    output_path: Path,
) -> Path:
    """Create PNG chart illustrating Experiment 3 asymmetric readout bias impact."""
    entries = [ideal_pair, noisy_pair]
    labels = [lbl for lbl, _ in entries]
    x_pos = [0, 1]
    width = 0.34
    fig = Figure(figsize=(12.2, 5.0))

    ax1 = fig.add_subplot(1, 2, 1)
    z_pct = [r.bit_distribution.zeros_percentage for _, r in entries]
    o_pct = [r.bit_distribution.ones_percentage for _, r in entries]
    b0 = ax1.bar([x - width / 2 for x in x_pos], z_pct, width, label="0s (%)", color="#2b5c8f")
    b1 = ax1.bar([x + width / 2 for x in x_pos], o_pct, width, label="1s (%)", color="#e07a38")
    ax1.axhline(50.0, color="#333333", linestyle="--", linewidth=1.2, label="Ideal 50%")
    ax1.axhline(55.0, color="#2b5c8f", linestyle=":", linewidth=1.1, label="Expected Noisy 0s (55%)")
    ax1.axhline(45.0, color="#e07a38", linestyle=":", linewidth=1.1, label="Expected Noisy 1s (45%)")
    ax1.set_ylim(0, 68)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("Exp 3: Observed Readout Bias Shift", pad=26)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=2, frameon=True, fontsize=7.6)
    ax1.grid(axis="y", alpha=0.25)
    for bar in list(b0) + list(b1):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.2f}%", ha="center", fontsize=8)

    ax2 = fig.add_subplot(1, 2, 2)
    entropies = [r.shannon_entropy_per_bit for _, r in entries]
    be = ax2.bar(x_pos, entropies, width=0.45, color=["#2e8b57", "#c0392b"])
    ax2.axhline(1.0, color="#333333", linestyle="--", linewidth=1.2, label="Max Entropy (1.0)")
    ax2.set_ylim(0.96, 1.008)
    ax2.set_ylabel("Shannon Entropy (bits / bit)")
    ax2.set_title("Exp 3: Shannon Entropy Drop Under Noise", pad=26)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.2)
    ax2.grid(axis="y", alpha=0.25)
    for bar in be:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.001, f"{h:.5f}", ha="center", fontsize=8.5)

    fig.suptitle("Experiment 3: Noisy Simulator Validation (P(read 0 | |1>) = 10%)", fontsize=11.5, y=0.99)
    fig.subplots_adjust(wspace=0.25, top=0.80)
    return _save_figure(fig, output_path)


def _generate_exp5_chart(
    dice_values: Sequence[int],
    signed_values: Sequence[int],
    consumer_status: dict[str, Any],
    output_path: Path,
) -> Path:
    """Create PNG chart summarizing Experiment 5 utility draws & bit accounting."""
    fig = Figure(figsize=(13, 4.8))

    ax1 = fig.add_subplot(1, 3, 1)
    counts = [dice_values.count(face) for face in range(1, 7)]
    b1 = ax1.bar(range(1, 7), counts, color="#2b5c8f", width=0.6)
    ax1.axhline(len(dice_values) / 6.0, color="#333333", linestyle="--", linewidth=1.1, label="Uniform Exp")
    ax1.set_xticks(range(1, 7))
    ax1.set_xlabel("Bounded Int [1, 6]")
    ax1.set_ylabel("Frequency")
    ax1.set_title(f"Exp 5: [1, 6] Draws (n={len(dice_values)})")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(axis="y", alpha=0.25)
    for bar in b1:
        h = int(bar.get_height())
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.5, str(h), ha="center", fontsize=8)

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.hist(signed_values, bins=10, range=(-50, 51), color="#2e8b57", edgecolor="white")
    ax2.set_xlabel("Bounded Int [-50, 50]")
    ax2.set_ylabel("Frequency")
    ax2.set_title(f"Exp 5: [-50, 50] Draws (n={len(signed_values)})")
    ax2.grid(axis="y", alpha=0.25)

    ax3 = fig.add_subplot(1, 3, 3)
    accepted_bits = consumer_status["bits_consumed"] - consumer_status["total_rejected_bits"]
    rejected_bits = consumer_status["total_rejected_bits"]
    remaining_bits = consumer_status["remaining_bits"]
    b3 = ax3.bar(
        ["Accepted", "Rejected", "Remaining"],
        [accepted_bits, rejected_bits, remaining_bits],
        color=["#1f77b4", "#e07a38", "#7f8c8d"],
        width=0.55,
    )
    ax3.set_ylabel("Bits")
    ax3.set_title("Rejection-Sampling Bit Accounting")
    ax3.grid(axis="y", alpha=0.25)
    for bar in b3:
        h = int(bar.get_height())
        ax3.text(bar.get_x() + bar.get_width() / 2, h + max(1, consumer_status["total_bits"] * 0.015), str(h), ha="center", fontsize=8)

    fig.suptitle("Experiment 5: Practical Random Utility Validation (No Modulo, No Classical Fallback)", fontsize=11.5, y=0.99)
    fig.subplots_adjust(wspace=0.28, top=0.83)
    return _save_figure(fig, output_path)


def run_complete_validation_suite(
    *,
    seed: int | None = DEFAULT_REPRODUCIBLE_SEED,
    shot_counts: tuple[int, int] = DEFAULT_VALIDATION_SHOTS,
    raw_dir: Path = RAW_RESULTS_DIR,
    reports_dir: Path = REPORTS_DIR,
    charts_dir: Path = CHARTS_DIR,
    dice_count: int = 200,
    signed_count: int = 100,
) -> dict[str, Any]:
    """Execute reproducible Experiments 1-5 and persist all JSON, CSV, and PNG outputs."""
    deps = collect_dependency_versions()
    low_shots, high_shots = shot_counts
    alpha = DEFAULT_SIGNIFICANCE_LEVEL
    repro_cmd = (
        f"python -m experiments.run_experiments --seed {seed}"
        if seed is not None
        else "python -m experiments.run_experiments --unseeded"
    )

    raw_files: list[Path] = []
    report_files: list[Path] = []
    chart_files: list[Path] = []

    # ------------------------------------------------------------------
    # EXPERIMENT 1: Ideal Quantum Simulator (1q@low, 8q@low, 8q@high)
    # ------------------------------------------------------------------
    exp1_specs = (
        (f"exp1_ideal_1q_{low_shots}shots", 1, low_shots),
        (f"exp1_ideal_8q_{low_shots}shots", 8, low_shots),
        (f"exp1_ideal_8q_{high_shots}shots", 8, high_shots),
    )
    exp1_runs: list[tuple[str, QRNGExecutionResult, RandomnessReport]] = []
    exp1_audit_entries: list[dict[str, Any]] = []

    for exp_id, nq, sh in exp1_specs:
        qc = build_qrng_circuit(num_qubits=nq)
        exec_res = execute_qrng_circuit(
            qc,
            shots=sh,
            noise_model=None,
            noise_profile="ideal",
            seed_simulator=seed,
        )
        rep = evaluate_bitstream(exec_res.bitstream, source_label=exec_res.scientific_label, alpha=alpha)

        raw_json = save_json_artifact(
            {
                **exec_res.to_dict(include_raw_bitstrings=True, include_bitstream=True),
                "experiment_id": exp_id,
                "configuration": {"num_qubits": nq, "shots": sh, "noise_profile": "ideal", "seed_simulator": seed},
                "dependency_versions": deps,
                "circuit_summary": summarize_circuit(qc),
                "bitstream_sha256": compute_sha256_digest(exec_res.bitstream),
                "interpretation": interpret_audit_report(rep, "Ideal simulated Hadamard superposition run."),
            },
            raw_dir / f"{exp_id}.json",
        )
        raw_csv = write_shots_csv(exec_res.raw_bitstrings, raw_dir / f"{exp_id}_shots.csv")
        raw_files.extend([raw_json, raw_csv])

        exp1_runs.append((f"{nq}q ({sh} shots)", exec_res, rep))
        exp1_audit_entries.append(
            {
                "experiment_id": exp_id,
                "configuration": {"num_qubits": nq, "shots": sh, "noise_profile": "ideal", "seed_simulator": seed, "alpha": alpha},
                "backend": exec_res.backend_name,
                "shots": sh,
                "timestamp_utc": exec_res.metadata["timestamp_utc"],
                "random_source": exec_res.entropy_source_type,
                "is_simulated": exec_res.is_simulated,
                "scientific_label": exec_res.scientific_label,
                "dependency_versions": deps,
                "audit": rep.to_dict(),
                "interpretation": interpret_audit_report(rep, "Ideal AerSimulator baseline."),
            }
        )

    # Save 1q and 8q circuit diagrams
    circ_1q_png = export_circuit_diagram(build_qrng_circuit(1), charts_dir / "exp1_circuit_1q.png")
    circ_8q_png = export_circuit_diagram(build_qrng_circuit(8), charts_dir / "exp1_circuit_8q.png")
    exp1_chart = _generate_exp1_chart(exp1_runs, charts_dir / "exp1_ideal_shot_scaling.png")
    chart_files.extend([circ_1q_png, circ_8q_png, exp1_chart])

    exp1_report_path = save_json_artifact(
        {
            "experiment": "Experiment 1 — Ideal Quantum Simulator",
            "generated_utc": utc_timestamp_iso(),
            "reproducibility_command": repro_cmd,
            "dependency_versions": deps,
            "simulator_disclaimer": SIMULATOR_SCIENTIFIC_DISCLAIMER,
            "statistical_disclaimer": STATISTICAL_AUDIT_DISCLAIMER,
            "runs": exp1_audit_entries,
        },
        reports_dir / "exp1_ideal_quantum_audit.json",
    )
    report_files.append(exp1_report_path)

    # ------------------------------------------------------------------
    # EXPERIMENT 2: Matched-Length Classical PRNG Baselines (MT19937)
    # ------------------------------------------------------------------
    _, q_8_low, rep_q_8_low = exp1_runs[1]
    _, q_8_high, rep_q_8_high = exp1_runs[2]
    exp2_targets = (
        ("exp2_classical_mt19937_low", len(q_8_low.bitstream), q_8_low, rep_q_8_low),
        ("exp2_classical_mt19937_high", len(q_8_high.bitstream), q_8_high, rep_q_8_high),
    )
    exp2_audit_entries: list[dict[str, Any]] = []
    exp2_chart_pairs: list[tuple[str, RandomnessReport]] = []

    for exp_id, n_bits, matched_q, matched_q_rep in exp2_targets:
        cls_res: ClassicalRNGResult = generate_classical_bits(num_bits=n_bits, seed=seed)
        cls_rep = evaluate_bitstream(cls_res.bitstream, source_label=cls_res.scientific_label, alpha=alpha)

        cls_json = save_json_artifact(
            {
                **cls_res.to_dict(include_bitstream=True),
                "experiment_id": f"{exp_id}_{n_bits}bits",
                "configuration": {"num_bits": n_bits, "seed": seed, "algorithm": "MT19937"},
                "dependency_versions": deps,
                "bitstream_sha256": compute_sha256_digest(cls_res.bitstream),
                "interpretation": interpret_audit_report(cls_rep, "Deterministic classical PRNG baseline (NOT cryptographically secure)."),
            },
            raw_dir / f"{exp_id}_{n_bits}bits.json",
        )
        cls_csv = write_bitstream_chunks_csv(cls_res.bitstream, raw_dir / f"{exp_id}_{n_bits}bits_bytes.csv")
        raw_files.extend([cls_json, cls_csv])

        exp2_chart_pairs.append((f"Quantum Sim\n({n_bits}b)", matched_q_rep))
        exp2_chart_pairs.append((f"Classical PRNG\n({n_bits}b)", cls_rep))

        exp2_audit_entries.append(
            {
                "experiment_id": f"{exp_id}_{n_bits}bits",
                "matched_quantum_shots": matched_q.shots,
                "configuration": {"num_bits": n_bits, "seed": seed, "alpha": alpha},
                "backend": cls_res.generator_name,
                "shots": None,
                "timestamp_utc": cls_res.metadata["timestamp_utc"],
                "random_source": cls_res.metadata["entropy_source_type"],
                "is_cryptographic": cls_res.is_cryptographic,
                "scientific_label": cls_res.scientific_label,
                "dependency_versions": deps,
                "classical_audit": cls_rep.to_dict(),
                "matched_quantum_audit": matched_q_rep.to_dict(),
                "interpretation": interpret_audit_report(
                    cls_rep,
                    "Matched against ideal AerSimulator of equal bit length; statistical pass does not imply cryptographic unpredictability.",
                ),
            }
        )

    exp2_report_path = save_json_artifact(
        {
            "experiment": "Experiment 2 — Classical PRNG vs. Ideal Quantum Simulator",
            "generated_utc": utc_timestamp_iso(),
            "reproducibility_command": repro_cmd,
            "dependency_versions": deps,
            "statistical_disclaimer": STATISTICAL_AUDIT_DISCLAIMER,
            "comparisons": exp2_audit_entries,
        },
        reports_dir / "exp2_classical_vs_ideal_audit.json",
    )
    report_files.append(exp2_report_path)

    # Also build legacy/standard comparison chart & reports for completeness
    exp2_chart = generate_comparison_charts(exp2_chart_pairs, charts_dir=charts_dir)
    # Copy/export dedicated named chart for Exp 2 cleanly via generate_comparison_charts
    chart_files.extend(exp2_chart)

    # ------------------------------------------------------------------
    # EXPERIMENT 3: Noisy Simulator (Asymmetric Readout P(0|1) = 10%)
    # ------------------------------------------------------------------
    noisy_shots = high_shots
    noisy_qubits = 8
    noisy_qc = build_qrng_circuit(num_qubits=noisy_qubits)
    noisy_res = run_noisy_qrng_simulation(
        num_qubits=noisy_qubits,
        shots=noisy_shots,
        p_readout_0_given_1=DEFAULT_EXCITED_TO_GROUND_READOUT_ERROR,
        p_readout_1_given_0=0.0,
        noise_profile_label="asymmetric_readout_10pct",
        seed_simulator=seed,
        circuit=noisy_qc,
    )
    noisy_rep = evaluate_bitstream(noisy_res.bitstream, source_label="Noisy Simulator (P(0|1)=10%)", alpha=alpha)
    observed_bias_pct = noisy_rep.bit_distribution.zeros_percentage - 50.0

    noisy_json = save_noisy_measurement_data(
        noisy_res,
        raw_dir / f"exp3_noisy_{noisy_qubits}q_{noisy_shots}shots_p01_10pct.json",
        experiment_id=f"exp3_noisy_{noisy_qubits}q_{noisy_shots}shots_p01_10pct",
        circuit=noisy_qc,
    )
    noisy_csv = write_shots_csv(
        noisy_res.raw_bitstrings,
        raw_dir / f"exp3_noisy_{noisy_qubits}q_{noisy_shots}shots_p01_10pct_shots.csv",
    )
    raw_files.extend([noisy_json, noisy_csv])

    exp3_report_path = save_json_artifact(
        {
            "experiment": "Experiment 3 — Noisy Simulator (Asymmetric Readout Error)",
            "generated_utc": utc_timestamp_iso(),
            "reproducibility_command": repro_cmd,
            "configuration": {
                "num_qubits": noisy_qubits,
                "shots": noisy_shots,
                "p_readout_0_given_1": DEFAULT_EXCITED_TO_GROUND_READOUT_ERROR,
                "p_readout_1_given_0": 0.0,
                "seed_simulator": seed,
                "alpha": alpha,
            },
            "dependency_versions": deps,
            "backend": noisy_res.backend_name,
            "shots": noisy_shots,
            "timestamp_utc": noisy_res.metadata["timestamp_utc"],
            "random_source": noisy_res.entropy_source_type,
            "is_simulated": noisy_res.is_simulated,
            "theoretical_expected_bias": {"zeros_pct": 55.0, "ones_pct": 45.0},
            "actual_observed_bias": {
                "zeros_pct": noisy_rep.bit_distribution.zeros_percentage,
                "ones_pct": noisy_rep.bit_distribution.ones_percentage,
                "zeros_shift_above_50_pct": observed_bias_pct,
            },
            "audit": noisy_rep.to_dict(),
            "interpretation": interpret_audit_report(
                noisy_rep,
                f"Observed +{observed_bias_pct:.3f}% excess zeros (theoretical +5.000% from 10% |1>->|0> readout decay).",
            ),
        },
        reports_dir / "exp3_noisy_simulator_audit.json",
    )
    report_files.append(exp3_report_path)

    exp3_chart = _generate_exp3_chart(
        (f"Ideal Sim\n({noisy_qubits}q, {noisy_shots} shots)", rep_q_8_high),
        (f"Noisy Sim\n(P(0|1)=10%)", noisy_rep),
        charts_dir / "exp3_noisy_bias_impact.png",
    )
    chart_files.append(exp3_chart)

    # ------------------------------------------------------------------
    # EXPERIMENT 4: Post-Processing (Von Neumann Extraction on Noisy)
    # ------------------------------------------------------------------
    vn_res = von_neumann_extract(noisy_res.bitstream)
    vn_rep = evaluate_bitstream(vn_res.bitstream, source_label="Von Neumann Extracted Output", alpha=alpha)

    vn_json = save_json_artifact(
        {
            **vn_res.to_dict(include_bitstream=True),
            "experiment_id": "exp4_von_neumann_extracted",
            "source_experiment_id": f"exp3_noisy_{noisy_qubits}q_{noisy_shots}shots_p01_10pct",
            "source_bitstream_sha256": compute_sha256_digest(noisy_res.bitstream),
            "extracted_bitstream_sha256": compute_sha256_digest(vn_res.bitstream),
            "dependency_versions": deps,
            "timestamp_utc": utc_timestamp_iso(),
            "random_source": "von_neumann_post_processed_simulated_quantum",
            "is_simulated": True,
        },
        raw_dir / "exp4_von_neumann_extracted.json",
    )
    vn_csv = write_bitstream_chunks_csv(vn_res.bitstream, raw_dir / "exp4_von_neumann_extracted_bytes.csv")
    raw_files.extend([vn_json, vn_csv])

    exp4_report_path = save_json_artifact(
        {
            "experiment": "Experiment 4 — Von Neumann Post-Processing",
            "generated_utc": utc_timestamp_iso(),
            "reproducibility_command": repro_cmd,
            "configuration": {
                "method": "von_neumann_non_overlapping_pairs",
                "source_qubits": noisy_qubits,
                "source_shots": noisy_shots,
                "alpha": alpha,
            },
            "dependency_versions": deps,
            "backend": "src.post_processor.von_neumann_extract",
            "shots": noisy_shots,
            "timestamp_utc": utc_timestamp_iso(),
            "random_source": "von_neumann_post_processed_simulated_quantum",
            "extraction_metrics": {
                "input_bits": vn_res.input_bits,
                "pairs_examined": vn_res.pairs_examined,
                "pairs_discarded": vn_res.pairs_discarded,
                "output_bits": vn_res.output_bits,
                "extraction_efficiency": vn_res.extraction_efficiency,
                "pair_acceptance_rate": vn_res.pair_acceptance_rate,
                "pair_counts": vn_res.metadata["pair_counts"],
            },
            "limitations": VON_NEUMANN_LIMITATIONS,
            "audit": vn_rep.to_dict(),
            "interpretation": interpret_audit_report(
                vn_rep,
                f"Extracted {vn_res.output_bits} bits from {vn_res.pairs_examined} pairs ({vn_res.extraction_efficiency:.2%} efficiency, {vn_res.pairs_discarded} discarded).",
            ),
        },
        reports_dir / "exp4_post_processing_audit.json",
    )
    report_files.append(exp4_report_path)

    exp4_charts = generate_noise_debiasing_charts(
        [
            (f"Ideal Sim\n({noisy_qubits}q, {noisy_shots} shots)", rep_q_8_high),
            ("Noisy Sim\n(P(0|1)=10%)", noisy_rep),
            (f"Von Neumann\n({vn_res.output_bits} bits)", vn_rep),
        ],
        extraction=vn_res,
        charts_dir=charts_dir,
        dist_filename="exp4_ideal_noisy_von_neumann_dist.png",
        audit_filename="exp4_ideal_noisy_von_neumann_audit.png",
    )
    chart_files.extend(exp4_charts)

    # ------------------------------------------------------------------
    # EXPERIMENT 5: Utility Tests (Bounded Ints, Hex Tokens, Shortage)
    # ------------------------------------------------------------------
    consumer = RandomBitstreamConsumer(
        vn_res.bitstream,
        source_type="simulator",
        source_label="Simulated Noisy QRNG -> Von Neumann Extracted",
        was_debiased=True,
    )

    dice_draws = [consumer.next_int_detailed(1, 6).to_dict() for _ in range(dice_count)]
    signed_draws = [consumer.next_int_detailed(-50, 50).to_dict() for _ in range(signed_count)]
    equal_draw = consumer.next_int_detailed(42, 42).to_dict()

    hex_tokens = []
    for tok_len in (8, 16, 32):
        for _ in range(3):
            hex_tokens.append(consumer.next_hex_token(token_length=tok_len).to_dict())

    oversized_chars = (consumer.remaining_bits // 4) + 16
    try:
        consumer.next_hex_token(token_length=oversized_chars)
        shortage_result: dict[str, Any] = {"raised": False}
    except InsufficientBitsError as exc:
        shortage_result = {
            "raised": True,
            "error_type": type(exc).__name__,
            "message": str(exc),
            "bits_required": exc.bits_required,
            "bits_remaining": exc.bits_remaining,
            "no_silent_fallback": True,
        }

    # Save utility CSVs
    int_csv_path = raw_dir / "exp5_utility_integers.csv"
    int_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with int_csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["draw_index", "range_min", "range_max", "value", "bits_per_attempt", "attempts", "rejected_candidates", "bits_consumed"])
        for idx, d in enumerate([*dice_draws, *signed_draws, equal_draw]):
            writer.writerow([idx, d["minimum"], d["maximum"], d["value"], d["bits_per_attempt"], d["attempts"], d["rejected_candidates"], d["bits_consumed"]])

    tok_csv_path = raw_dir / "exp5_utility_tokens.csv"
    with tok_csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["token_index", "token_length", "bits_consumed", "token", "source_kind", "is_simulated", "is_physically_quantum_secure"])
        for idx, t in enumerate(hex_tokens):
            writer.writerow([idx, t["token_length"], t["bits_consumed"], t["token"], t["source_kind"], t["is_simulated"], t["is_physically_quantum_secure"]])
    raw_files.extend([int_csv_path, tok_csv_path])

    consumer_status = consumer.status()
    dice_vals = [d["value"] for d in dice_draws]
    signed_vals = [d["value"] for d in signed_draws]
    exp5_report_path = save_json_artifact(
        {
            "experiment": "Experiment 5 — Practical Random Utilities",
            "generated_utc": utc_timestamp_iso(),
            "reproducibility_command": repro_cmd,
            "configuration": {
                "dice_range": [1, 6],
                "dice_count": dice_count,
                "signed_range": [-50, 50],
                "signed_count": signed_count,
                "equal_range": [42, 42],
                "hex_token_lengths": [8, 16, 32],
                "tokens_per_length": 3,
            },
            "dependency_versions": deps,
            "backend": "src.random_utils.RandomBitstreamConsumer",
            "shots": noisy_shots,
            "timestamp_utc": utc_timestamp_iso(),
            "random_source": "von_neumann_post_processed_simulated_quantum",
            "is_simulated": True,
            "consumer_status": consumer_status,
            "bounded_integer_summary": {
                "dice_1_to_6": {
                    "count": len(dice_vals),
                    "min_observed": min(dice_vals),
                    "max_observed": max(dice_vals),
                    "mean_observed": float(np.mean(dice_vals)),
                    "total_rejected_candidates": sum(d["rejected_candidates"] for d in dice_draws),
                    "sample_first_10": dice_vals[:10],
                },
                "signed_neg50_to_pos50": {
                    "count": len(signed_vals),
                    "min_observed": min(signed_vals),
                    "max_observed": max(signed_vals),
                    "mean_observed": float(np.mean(signed_vals)),
                    "total_rejected_candidates": sum(d["rejected_candidates"] for d in signed_draws),
                    "sample_first_10": signed_vals[:10],
                },
                "equal_42_to_42": equal_draw,
            },
            "hex_tokens": hex_tokens,
            "insufficient_bits_test": shortage_result,
            "interpretation": (
                f"Consumed {consumer_status['bits_consumed']} of {consumer_status['total_bits']} debiased bits across "
                f"{dice_count + signed_count + 1} rejection-sampled integers ({consumer_status['total_rejected_candidates']} rejected "
                f"out-of-range candidates, {consumer_status['total_rejected_bits']} discarded bits) and {len(hex_tokens)} hex tokens; "
                f"oversized {oversized_chars}-char token request cleanly raised {shortage_result.get('error_type')} with zero classical fallback."
            ),
        },
        reports_dir / "exp5_utilities_validation.json",
    )
    report_files.append(exp5_report_path)

    exp5_chart = _generate_exp5_chart(
        dice_vals,
        signed_vals,
        consumer_status,
        charts_dir / "exp5_utility_distributions.png",
    )
    chart_files.append(exp5_chart)

    # ------------------------------------------------------------------
    # Master summary JSON & standard comparison markdown reports
    # ------------------------------------------------------------------
    master_summary = {
        "suite": "Quantum-QRNG Complete Experimental Validation",
        "generated_utc": utc_timestamp_iso(),
        "reproducibility_command": repro_cmd,
        "seed": seed,
        "shot_counts": list(shot_counts),
        "dependency_versions": deps,
        "reports": [str(p) for p in report_files],
        "raw_files": [str(p) for p in raw_files],
        "charts": [str(p) for p in chart_files],
    }
    master_path = save_json_artifact(master_summary, reports_dir / "full_validation_summary.json")
    report_files.append(master_path)

    return {
        "raw": raw_files,
        "reports": report_files,
        "charts": chart_files,
        "summary_path": master_path,
    }


def run_all_qrng_experiments(
    configs: Sequence[QRNGRunConfig] = DEFAULT_QRNG_EXPERIMENTS,
    *,
    raw_dir: Path = RAW_RESULTS_DIR,
    reports_dir: Path = REPORTS_DIR,
    charts_dir: Path = CHARTS_DIR,
    classical_num_bits: int = DEFAULT_CLASSICAL_COMPARISON_BITS,
    include_noise_debiasing: bool = True,
) -> dict[str, list[Path]]:
    """Execute standard comparison suite (preserved for backward compatibility)."""
    raw_paths: list[Path] = []
    audit_entries: list[tuple[str, str, RandomnessReport]] = []
    ideal_8q_exec: QRNGExecutionResult | None = None

    for cfg in configs:
        saved_path, exec_res = run_single_qrng_experiment(cfg, output_dir=raw_dir)
        raw_paths.append(saved_path)
        if cfg.num_qubits == 8 and cfg.noise_profile == "ideal":
            ideal_8q_exec = exec_res
        label = f"Ideal Quantum Sim ({cfg.num_qubits}q, {cfg.shots} shots)"
        rep = evaluate_bitstream(exec_res.bitstream, source_label=exec_res.scientific_label, alpha=DEFAULT_SIGNIFICANCE_LEVEL)
        audit_entries.append((label, exec_res.scientific_label, rep))

    classical_path, classical_payload = run_classical_baseline_experiment(
        num_bits=classical_num_bits,
        experiment_id=f"classical_random_{classical_num_bits}bits",
        output_dir=raw_dir,
    )
    raw_paths.append(classical_path)
    classical_report = evaluate_bitstream(classical_payload["bitstream"], source_label=classical_payload["scientific_label"], alpha=DEFAULT_SIGNIFICANCE_LEVEL)
    audit_entries.append((f"Classical PRNG (random, {classical_num_bits}b)", classical_payload["scientific_label"], classical_report))

    alt_bits = "01" * (DEFAULT_ALTERNATING_CONTROL_BITS // 2)
    alt_label = "Deterministic Alternating Control (010101..., non-random)"
    alt_report = evaluate_bitstream(alt_bits, source_label=alt_label, alpha=DEFAULT_SIGNIFICANCE_LEVEL)
    audit_entries.append((f"Alternating Control ({len(alt_bits)}b)", alt_label, alt_report))

    report_paths = list(
        write_comparison_reports(
            audit_entries,
            reports_dir=reports_dir,
            extra_notes=("**Classical PRNG Baseline:** Python's `random` module uses Mersenne Twister (MT19937), which is deterministic and **not** cryptographically secure.",),
        )
    )
    chart_paths = generate_comparison_charts([(short_name, rep) for short_name, _, rep in audit_entries], charts_dir=charts_dir)

    if include_noise_debiasing:
        nd_artifacts = run_noise_and_debiasing_experiment(
            ideal_execution=ideal_8q_exec,
            num_qubits=8,
            shots=2048,
            p_readout_0_given_1=DEFAULT_EXCITED_TO_GROUND_READOUT_ERROR,
            p_readout_1_given_0=0.0,
            raw_dir=raw_dir,
            reports_dir=reports_dir,
            charts_dir=charts_dir,
        )
        raw_paths.extend(nd_artifacts["raw"])
        report_paths.extend(nd_artifacts["reports"])
        chart_paths.extend(nd_artifacts["charts"])

    return {
        "raw": raw_paths,
        "reports": report_paths,
        "charts": chart_paths,
    }


def run_practical_utilities_demo(
    *,
    num_qubits: int = 8,
    shots: int = 256,
    p_readout_0_given_1: float = DEFAULT_EXCITED_TO_GROUND_READOUT_ERROR,
    apply_debiasing: bool = True,
    output_path: Path | None = REPORTS_DIR / "practical_utilities_demo.json",
) -> dict[str, Any]:
    """Demonstrate the separated flow: quantum generation -> debiasing -> formatting."""
    if p_readout_0_given_1 > 0.0:
        quantum_res = run_noisy_qrng_simulation(
            num_qubits=num_qubits,
            shots=shots,
            p_readout_0_given_1=p_readout_0_given_1,
            p_readout_1_given_0=0.0,
        )
    else:
        circuit = build_qrng_circuit(num_qubits=num_qubits)
        quantum_res = execute_qrng_circuit(circuit, shots=shots, noise_profile="ideal")

    if apply_debiasing:
        debias_res = von_neumann_extract(quantum_res.bitstream)
        formatted_bits = debias_res.bitstream
        stage2_summary: dict[str, Any] = {
            "applied": True,
            "method": debias_res.method,
            "input_bits": debias_res.input_bits,
            "pairs_examined": debias_res.pairs_examined,
            "pairs_discarded": debias_res.pairs_discarded,
            "output_bits": debias_res.output_bits,
            "extraction_efficiency": debias_res.extraction_efficiency,
        }
    else:
        formatted_bits = quantum_res.bitstream
        stage2_summary = {"applied": False, "method": "none", "output_bits": len(formatted_bits)}

    consumer = RandomBitstreamConsumer(
        formatted_bits,
        source_type="simulator" if quantum_res.is_simulated else "real_qpu",
        source_label=quantum_res.scientific_label,
        was_debiased=apply_debiasing,
    )

    dice_rolls = [consumer.next_int_detailed(1, 6).to_dict() for _ in range(5)]
    signed_range_draws = [consumer.next_int_detailed(-50, 50).to_dict() for _ in range(5)]
    equal_bounds_draw = consumer.next_int_detailed(42, 42).to_dict()
    hex_tokens = [
        consumer.next_hex_token(token_length=8).to_dict(),
        consumer.next_hex_token(token_length=16).to_dict(),
        consumer.next_hex_token(token_length=32).to_dict(),
    ]

    oversized_hex_len = (consumer.remaining_bits // 4) + 10
    try:
        consumer.next_hex_token(token_length=oversized_hex_len)
        shortage_report: dict[str, Any] = {"raised": False}
    except InsufficientBitsError as exc:
        shortage_report = {
            "raised": True,
            "error_type": type(exc).__name__,
            "message": str(exc),
            "bits_required": exc.bits_required,
            "bits_remaining": exc.bits_remaining,
        }

    demo_payload: dict[str, Any] = {
        "generated_utc": utc_timestamp_iso(),
        "pipeline_stages": ["1_quantum_generation", "2_optional_debiasing", "3_utility_formatting"],
        "stage_1_quantum_generation": {
            "backend": quantum_res.backend_name,
            "num_qubits": quantum_res.num_qubits,
            "shots": quantum_res.shots,
            "raw_bits": len(quantum_res.bitstream),
            "is_simulated": quantum_res.is_simulated,
            "entropy_source_type": quantum_res.entropy_source_type,
            "scientific_label": quantum_res.scientific_label,
        },
        "stage_2_debiasing": stage2_summary,
        "stage_3_utility_outputs": {
            "bounded_integers_1_to_6": dice_rolls,
            "bounded_integers_neg50_to_pos50": signed_range_draws,
            "bounded_integer_equal_42_to_42": equal_bounds_draw,
            "hex_tokens": hex_tokens,
            "consumer_status": consumer.status(),
            "shortage_reporting_check": shortage_report,
        },
    }

    if output_path is not None:
        save_json_artifact(demo_payload, output_path)
    return demo_payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for reproducible experimental validation."""
    parser = argparse.ArgumentParser(description="Run Quantum-QRNG experimental validation suite (Exp 1-5).")
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_REPRODUCIBLE_SEED,
        help=f"Reproducible seed for simulator and PRNG (default: {DEFAULT_REPRODUCIBLE_SEED}).",
    )
    parser.add_argument(
        "--unseeded",
        action="store_true",
        help="Run without fixing random seeds.",
    )
    parser.add_argument(
        "--shots",
        type=int,
        nargs=2,
        default=list(DEFAULT_VALIDATION_SHOTS),
        metavar=("LOW_SHOTS", "HIGH_SHOTS"),
        help="Two shot counts for Experiment 1 scaling (default: 2048 8192).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint executing the full reproducible validation suite."""
    args = parse_args(argv)
    effective_seed = None if args.unseeded else int(args.seed)
    shot_pair = (int(args.shots[0]), int(args.shots[1]))

    results = run_complete_validation_suite(seed=effective_seed, shot_counts=shot_pair)
    print(f"Reproducible validation completed (seed={effective_seed}, shots={shot_pair}).")
    print(f"Master summary : {results['summary_path']}")
    print(f"Raw files ({len(results['raw'])})   : results/raw/")
    print(f"Reports ({len(results['reports'])})    : results/reports/")
    print(f"Charts ({len(results['charts'])})     : results/charts/")


if __name__ == "__main__":
    main()
