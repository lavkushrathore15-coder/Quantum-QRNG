"""Command-line entrypoint for the Quantum-QRNG project."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from experiments.experiment_config import RAW_RESULTS_DIR, QRNGRunConfig
from experiments.run_experiments import (
    run_practical_utilities_demo,
    run_single_qrng_experiment,
)
from src.noise_simulator import SUPPORTED_NOISE_PROFILES, build_noise_model
from src.post_processor import von_neumann_extract
from src.qrng_circuit import build_qrng_circuit, render_circuit_text
from src.quantum_backend import DEFAULT_SHOTS, execute_qrng_circuit
from src.random_utils import RandomBitstreamConsumer


def run_import_and_env_check() -> int:
    """Verify core third-party and project module imports cleanly."""
    import matplotlib
    import numpy
    import pandas
    import plotly
    import pytest
    import qiskit
    import qiskit_aer
    import scipy
    import streamlit

    import src.classical_rng
    import src.noise_simulator
    import src.post_processor
    import src.qrng_circuit
    import src.quantum_backend
    import src.random_utils
    import src.stats_validator

    print("Import check succeeded:")
    print(f"  Python      : {sys.version.split()[0]}")
    print(f"  Qiskit      : {qiskit.__version__}")
    print(f"  Qiskit Aer  : {qiskit_aer.__version__}")
    print(f"  Streamlit   : {streamlit.__version__}")
    print(f"  NumPy       : {numpy.__version__}")
    print(f"  SciPy       : {scipy.__version__}")
    print(f"  Pandas      : {pandas.__version__}")
    print(f"  Matplotlib  : {matplotlib.__version__}")
    print(f"  Plotly      : {plotly.__version__}")
    print(f"  Pytest      : {pytest.__version__}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options."""
    parser = argparse.ArgumentParser(
        description="True Quantum Random Number Generator (QRNG) & Statistical Tester CLI"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify environment packages and modular imports.",
    )
    parser.add_argument(
        "--qubits",
        type=int,
        default=8,
        help="Number of qubits for QRNG circuit generation (default: 8).",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=DEFAULT_SHOTS,
        help=f"Number of AerSimulator shots (default: {DEFAULT_SHOTS}).",
    )
    parser.add_argument(
        "--noise",
        choices=SUPPORTED_NOISE_PROFILES,
        default="ideal",
        help="Noise simulation profile (default: ideal).",
    )
    parser.add_argument(
        "--bit-order",
        choices=("qiskit_little_endian", "qubit_order"),
        default="qiskit_little_endian",
        help="Output bitstring ordering convention.",
    )
    parser.add_argument(
        "--save-raw",
        action="store_true",
        help="Save genuine simulation output JSON into results/raw/.",
    )
    parser.add_argument(
        "--debias",
        action="store_true",
        help="Apply Von Neumann debiasing before formatting practical outputs.",
    )
    parser.add_argument(
        "--demo-utils",
        action="store_true",
        help="Run separated quantum -> debiasing -> practical utility formatting demo.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI execution dispatcher."""
    args = parse_args(argv)
    if args.check:
        return run_import_and_env_check()

    if args.demo_utils:
        demo = run_practical_utilities_demo(
            num_qubits=args.qubits,
            shots=args.shots,
            apply_debiasing=args.debias,
        )
        print(f"Quantum source : {demo['stage_1_quantum_generation']['scientific_label']}")
        print(f"Debiasing      : {demo['stage_2_debiasing']}")
        print(
            "Sample [1, 6]  :",
            [d["value"] for d in demo["stage_3_utility_outputs"]["bounded_integers_1_to_6"]],
        )
        print(
            "Sample [-50,50]:",
            [d["value"] for d in demo["stage_3_utility_outputs"]["bounded_integers_neg50_to_pos50"]],
        )
        print(
            "Hex tokens     :",
            [(t["token"], t["provenance_label"]) for t in demo["stage_3_utility_outputs"]["hex_tokens"]],
        )
        print(f"Shortage check : {demo['stage_3_utility_outputs']['shortage_reporting_check']}")
        return 0

    circuit = build_qrng_circuit(num_qubits=args.qubits)
    noise_model = build_noise_model(args.noise)
    result = execute_qrng_circuit(
        circuit,
        shots=args.shots,
        noise_model=noise_model,
        noise_profile=args.noise,
        bit_order=args.bit_order,
    )

    active_bits = result.bitstream
    if args.debias:
        vn = von_neumann_extract(active_bits)
        active_bits = vn.bitstream

    consumer = RandomBitstreamConsumer(
        active_bits,
        source_type="simulator" if result.is_simulated else "real_qpu",
        source_label=result.scientific_label,
        was_debiased=args.debias,
    )
    sample_hex_chars = min(16, consumer.remaining_bits // 4)
    sample_token = (
        consumer.next_hex_token(token_length=sample_hex_chars)
        if sample_hex_chars >= 1
        else None
    )

    print(render_circuit_text(circuit))
    print("-" * 60)
    print(f"Label          : {result.scientific_label}")
    print(f"Backend        : {result.backend_name} (is_simulated={result.is_simulated})")
    print(f"Qubits x Shots : {result.num_qubits} x {result.shots} = {len(result.bitstream)} bits")
    print(f"First 5 shots  : {result.raw_bitstrings[:5]}")
    print(f"Unique patterns: {len(result.counts)}")
    print(f"Debiased       : {args.debias} (available bits={consumer.total_bits})")
    if sample_token is not None:
        print(f"Sample Hex({sample_token.token_length}) : {sample_token.token} [{sample_token.provenance_label}]")
    else:
        print("Sample Hex     : insufficient bits (< 4 bits available; no classical fallback)")

    if args.save_raw:
        cfg = QRNGRunConfig(
            experiment_id=f"qrng_{args.qubits}q_{args.shots}shots_{args.noise}",
            num_qubits=args.qubits,
            shots=args.shots,
            noise_profile=args.noise,
            bit_order=args.bit_order,
        )
        saved_path, _ = run_single_qrng_experiment(cfg, output_dir=RAW_RESULTS_DIR)
        print(f"Saved raw output: {saved_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
