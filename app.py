"""Interactive Streamlit research dashboard for Quantum-QRNG & Statistical Tester.

All quantum circuit construction, Aer simulation, noise modeling, statistical
auditing, classical PRNG baselines, Von Neumann extraction, and random utility
formatting live inside ``src/``. This module manages UI layout, visualization,
session state persistence, and artifact downloads.
"""

from __future__ import annotations

import io
import json
import textwrap
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import qiskit
import qiskit_aer
import scipy
import streamlit as st
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from src.classical_rng import ClassicalRNGResult, generate_classical_bits
from src.noise_simulator import (
    DEFAULT_EXCITED_TO_GROUND_READOUT_ERROR,
    run_noisy_qrng_simulation,
)
from src.post_processor import (
    VON_NEUMANN_LIMITATIONS,
    PostProcessingResult,
    von_neumann_extract,
)
from src.qrng_circuit import (
    build_qrng_circuit,
    render_circuit_figure,
    render_circuit_text,
)
from src.quantum_backend import (
    DEFAULT_SHOTS,
    SIMULATOR_SCIENTIFIC_DISCLAIMER,
    QRNGExecutionResult,
    execute_qrng_circuit,
)
from src.random_utils import (
    InsufficientBitsError,
    RandomBitstreamConsumer,
    utc_timestamp_iso,
)
from src.stats_validator import (
    STATISTICAL_AUDIT_DISCLAIMER,
    RandomnessReport,
    analyze_bit_distribution,
    evaluate_bitstream,
)

# Palette aligned with .streamlit/config.toml
BG_NAVY = "#0b1220"
SURFACE_NAVY = "#111a2e"
BORDER_SLATE = "#1e293b"
TEXT_PRIMARY = "#e2e8f0"
TEXT_MUTED = "#94a3b8"
ACCENT_TEAL = "#14b8a6"
ACCENT_CYAN = "#22d3ee"
COLOR_AMBER = "#f59e0b"
COLOR_CORAL = "#f43f5e"
COLOR_EMERALD = "#10b981"


def _apply_custom_css() -> None:
    """Apply a glossy dark-navy glassmorphic scientific research finish."""
    raw_css = textwrap.dedent(
        f"""
        <style>
        .stApp {{
            background:
                radial-gradient(circle at 12% 8%, rgba(20, 184, 166, 0.16), transparent 36%),
                radial-gradient(circle at 88% 12%, rgba(34, 211, 238, 0.13), transparent 34%),
                radial-gradient(circle at 50% 95%, rgba(14, 165, 233, 0.08), transparent 42%),
                linear-gradient(180deg, #060b16 0%, {BG_NAVY} 52%, #070d1a 100%);
            color: {TEXT_PRIMARY};
        }}
        header[data-testid="stHeader"] {{
            background: rgba(6, 11, 22, 0.62);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border-bottom: 1px solid rgba(148, 163, 184, 0.12);
        }}
        section[data-testid="stSidebar"] {{
            background: linear-gradient(
                180deg,
                rgba(17, 27, 48, 0.84) 0%,
                rgba(9, 15, 29, 0.88) 100%
            );
            backdrop-filter: blur(18px) saturate(145%);
            -webkit-backdrop-filter: blur(18px) saturate(145%);
            border-right: 1px solid rgba(148, 163, 184, 0.16);
            box-shadow: 6px 0 28px rgba(2, 6, 23, 0.45);
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
            background: rgba(15, 23, 42, 0.48);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 10px;
            padding: 8px 12px;
            margin-bottom: 6px;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06);
            transition: border-color 0.18s ease, background 0.18s ease;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
            border-color: rgba(34, 211, 238, 0.40);
            background: rgba(20, 34, 61, 0.72);
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
            background: linear-gradient(
                135deg,
                rgba(20, 184, 166, 0.24) 0%,
                rgba(14, 116, 144, 0.20) 100%
            );
            border-color: rgba(45, 212, 191, 0.55);
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.22),
                0 4px 14px rgba(20, 184, 166, 0.18);
        }}
        .qrng-hero {{
            position: relative;
            background: linear-gradient(
                145deg,
                rgba(255, 255, 255, 0.08) 0%,
                rgba(17, 27, 49, 0.76) 38%,
                rgba(10, 17, 32, 0.86) 100%
            );
            backdrop-filter: blur(18px) saturate(145%);
            -webkit-backdrop-filter: blur(18px) saturate(145%);
            border: 1px solid rgba(56, 189, 248, 0.22);
            border-radius: 14px;
            padding: 20px 24px 18px 24px;
            margin-bottom: 1.0rem;
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.20),
                0 14px 34px rgba(2, 6, 23, 0.52);
            overflow: hidden;
        }}
        .qrng-hero::before {{
            content: "";
            position: absolute;
            top: 0;
            left: 12%;
            right: 12%;
            height: 1px;
            background: linear-gradient(
                90deg,
                transparent,
                rgba(34, 211, 238, 0.75),
                rgba(20, 184, 166, 0.75),
                transparent
            );
        }}
        .qrng-hero-title {{
            font-size: 1.7rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #f8fafc;
            margin: 0 0 6px 0;
            line-height: 1.25;
        }}
        .qrng-hero-sub {{
            font-size: 0.92rem;
            color: {TEXT_MUTED};
            margin: 0 0 12px 0;
        }}
        .qrng-pill-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }}
        .qrng-pill {{
            display: inline-block;
            font-size: 0.76rem;
            font-weight: 600;
            color: #cffafe;
            background: linear-gradient(
                180deg,
                rgba(34, 211, 238, 0.18) 0%,
                rgba(20, 184, 166, 0.10) 100%
            );
            border: 1px solid rgba(34, 211, 238, 0.30);
            border-radius: 999px;
            padding: 3px 11px;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.16);
        }}
        div[data-testid="stMetric"] {{
            background: linear-gradient(
                155deg,
                rgba(255, 255, 255, 0.085) 0%,
                rgba(17, 27, 48, 0.72) 45%,
                rgba(9, 15, 29, 0.86) 100%
            );
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(56, 189, 248, 0.20);
            border-radius: 12px;
            padding: 14px 16px;
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.18),
                0 8px 24px rgba(2, 6, 23, 0.45);
        }}
        div[data-testid="stMetric"] label {{
            color: {TEXT_MUTED};
            font-size: 0.82rem;
        }}
        div[data-testid="stMetricValue"] {{
            color: #f1f5f9;
        }}
        div[data-testid="stPlotlyChart"],
        div[data-testid="stDataFrame"],
        div[data-testid="stExpander"],
        div[data-testid="stImage"] {{
            background: linear-gradient(
                160deg,
                rgba(255, 255, 255, 0.05) 0%,
                rgba(15, 24, 44, 0.72) 45%,
                rgba(9, 15, 29, 0.82) 100%
            );
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            padding: 8px;
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.12),
                0 10px 28px rgba(2, 6, 23, 0.42);
        }}
        div[data-testid="stAlert"] {{
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border-radius: 10px;
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.10),
                0 8px 20px rgba(2, 6, 23, 0.35);
        }}
        .qrng-banner {{
            background: linear-gradient(
                145deg,
                rgba(255, 255, 255, 0.065) 0%,
                rgba(17, 28, 50, 0.76) 50%,
                rgba(10, 17, 32, 0.86) 100%
            );
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border-left: 3px solid {ACCENT_CYAN};
            border-top: 1px solid rgba(56, 189, 248, 0.22);
            border-right: 1px solid rgba(148, 163, 184, 0.16);
            border-bottom: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 10px;
            padding: 12px 16px;
            margin-bottom: 1rem;
            font-size: 0.9rem;
            color: {TEXT_PRIMARY};
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.14),
                0 8px 22px rgba(2, 6, 23, 0.38);
        }}
        .qrng-banner strong {{
            color: {ACCENT_CYAN};
        }}
        .qrng-glass-list {{
            background: linear-gradient(
                155deg,
                rgba(255, 255, 255, 0.06) 0%,
                rgba(13, 21, 38, 0.74) 100%
            );
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 10px;
            padding: 10px 12px;
            font-size: 0.84rem;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.12);
        }}
        .qrng-buffer-row {{
            display: flex;
            justify-content: space-between;
            padding: 4px 0;
            border-bottom: 1px solid rgba(148, 163, 184, 0.10);
        }}
        .qrng-buffer-row:last-child {{
            border-bottom: none;
        }}
        .qrng-buffer-val {{
            color: {ACCENT_CYAN};
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-weight: 600;
        }}
        div.stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #14b8a6 0%, #0ea5e9 100%);
            color: #04131c;
            font-weight: 700;
            border: 1px solid rgba(103, 232, 249, 0.55);
            border-radius: 10px;
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.42),
                0 6px 20px rgba(20, 184, 166, 0.30);
            transition: transform 0.12s ease, box-shadow 0.15s ease, filter 0.15s ease;
        }}
        div.stButton > button[kind="primary"]:hover {{
            filter: brightness(1.08);
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.52),
                0 8px 24px rgba(34, 211, 238, 0.38);
        }}
        div.stButton > button[kind="secondary"],
        div.stDownloadButton > button {{
            background: linear-gradient(
                155deg,
                rgba(255, 255, 255, 0.08) 0%,
                rgba(19, 30, 54, 0.78) 60%,
                rgba(12, 20, 38, 0.88) 100%
            );
            color: {TEXT_PRIMARY};
            border: 1px solid rgba(56, 189, 248, 0.24);
            border-radius: 10px;
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.16),
                0 4px 14px rgba(2, 6, 23, 0.35);
            transition: border-color 0.15s ease, background 0.15s ease;
        }}
        div.stButton > button[kind="secondary"]:hover,
        div.stDownloadButton > button:hover {{
            border-color: rgba(34, 211, 238, 0.55);
            background: linear-gradient(
                155deg,
                rgba(34, 211, 238, 0.16) 0%,
                rgba(21, 35, 64, 0.85) 100%
            );
        }}
        .qrng-muted {{
            color: {TEXT_MUTED};
            font-size: 0.85rem;
        }}
        </style>
        """
    ).strip()
    compact_css = "\n".join(line for line in raw_css.splitlines() if line.strip())
    st.markdown(compact_css, unsafe_allow_html=True)


def _init_session_state() -> None:
    """Initialize persistent session keys cleanly across Streamlit reruns."""
    defaults: dict[str, Any] = {
        "cfg_qubits": 8,
        "cfg_shots": DEFAULT_SHOTS,
        "cfg_alpha": 0.05,
        "cfg_bit_order": "qiskit_little_endian",
        "cfg_use_seed": False,
        "cfg_seed": 42,
        "ideal_qrng_result": None,
        "ideal_circuit": None,
        "classical_prng_result": None,
        "noisy_qrng_result": None,
        "von_neumann_result": None,
        "utility_consumer": None,
        "utility_consumer_sig": None,
        "utility_int_history": [],
        "utility_hex_history": [],
        "utility_last_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _figure_to_png_bytes(fig: Figure, dpi: int = 180) -> bytes:
    """Render an OOP Matplotlib Figure to PNG bytes without touching global pyplot."""
    buf = io.BytesIO()
    FigureCanvasAgg(fig)
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    buf.seek(0)
    return buf.getvalue()


def _style_plotly_dark(fig: go.Figure, title: str, height: int = 360) -> go.Figure:
    """Apply translucent dark-navy layout styling to blend Plotly inside glass cards."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=TEXT_PRIMARY)),
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(7, 13, 25, 0.55)",
        font=dict(color=TEXT_PRIMARY, size=12),
        height=height,
        margin=dict(l=45, r=24, t=52, b=45),
        legend=dict(
            bgcolor="rgba(13, 21, 38, 0.72)",
            bordercolor="rgba(148, 163, 184, 0.22)",
            borderwidth=1,
        ),
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.14)", zerolinecolor="rgba(148, 163, 184, 0.20)")
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.14)", zerolinecolor="rgba(148, 163, 184, 0.20)")
    return fig


def _build_histogram_png(counts: dict[str, int], num_qubits: int, title: str) -> bytes:
    """Create a downloadable Matplotlib PNG histogram for measurement outcomes."""
    fig = Figure(figsize=(8.5, 4.2), facecolor=SURFACE_NAVY)
    ax = fig.add_subplot(1, 1, 1, facecolor=BG_NAVY)

    if num_qubits <= 5:
        sorted_items = sorted(counts.items())
        labels = [k for k, _ in sorted_items]
        vals = [v for _, v in sorted_items]
        ax.bar(labels, vals, color=ACCENT_TEAL, edgecolor=ACCENT_CYAN, linewidth=0.6)
        ax.set_xlabel("Bitstring State", color=TEXT_PRIMARY)
        if len(labels) > 8:
            ax.tick_params(axis="x", rotation=45)
    else:
        int_vals = [int(k, 2) for k, c in counts.items() for _ in range(c)]
        ax.hist(int_vals, bins=min(32, 1 << num_qubits), color=ACCENT_TEAL, edgecolor=BG_NAVY)
        ax.set_xlabel(f"Measurement Integer Value (0 .. {(1 << num_qubits) - 1})", color=TEXT_PRIMARY)

    ax.set_ylabel("Shot Count", color=TEXT_PRIMARY)
    ax.set_title(title, color=TEXT_PRIMARY, pad=10)
    ax.tick_params(colors=TEXT_PRIMARY)
    for spine in ax.spines.values():
        spine.set_color(BORDER_SLATE)
    ax.grid(axis="y", color=BORDER_SLATE, alpha=0.6)
    return _figure_to_png_bytes(fig)


def _build_audit_comparison_png(
    entries: list[tuple[str, RandomnessReport]],
    alpha: float,
    title: str,
) -> bytes:
    """Create a downloadable two-panel Matplotlib PNG comparing distribution & p-values."""
    fig = Figure(figsize=(10.8, 4.5), facecolor=SURFACE_NAVY)
    labels = [lbl for lbl, _ in entries]
    x_pos = list(range(len(entries)))
    width = 0.34

    ax1 = fig.add_subplot(1, 2, 1, facecolor=BG_NAVY)
    z_pct = [r.bit_distribution.zeros_percentage for _, r in entries]
    o_pct = [r.bit_distribution.ones_percentage for _, r in entries]
    ax1.bar([x - width / 2 for x in x_pos], z_pct, width, label="0s (%)", color="#38bdf8")
    ax1.bar([x + width / 2 for x in x_pos], o_pct, width, label="1s (%)", color=ACCENT_TEAL)
    ax1.axhline(50.0, color="#cbd5e1", linestyle="--", linewidth=1.1, label="50% Ideal")
    ax1.set_ylim(0, 72)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels, fontsize=8.2, color=TEXT_PRIMARY)
    ax1.set_ylabel("Percentage (%)", color=TEXT_PRIMARY)
    ax1.set_title("Bit Distribution (0s vs 1s)", color=TEXT_PRIMARY)
    ax1.tick_params(colors=TEXT_PRIMARY)
    ax1.legend(facecolor=SURFACE_NAVY, edgecolor=BORDER_SLATE, labelcolor=TEXT_PRIMARY, fontsize=8)
    ax1.grid(axis="y", color=BORDER_SLATE, alpha=0.5)
    for spine in ax1.spines.values():
        spine.set_color(BORDER_SLATE)

    ax2 = fig.add_subplot(1, 2, 2, facecolor=BG_NAVY)
    chi_p = [r.chi_square_test.p_value for _, r in entries]
    run_p = [r.wald_wolfowitz_runs_test.p_value for _, r in entries]
    ax2.bar([x - width / 2 for x in x_pos], chi_p, width, label="Chi-Square p", color=COLOR_EMERALD)
    ax2.bar([x + width / 2 for x in x_pos], run_p, width, label="Runs Test p", color="#38bdf8")
    ax2.axhline(alpha, color=COLOR_CORAL, linestyle="--", linewidth=1.3, label=f"alpha = {alpha:.2f}")
    ax2.set_ylim(0, 1.24)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontsize=8.2, color=TEXT_PRIMARY)
    ax2.set_ylabel("p-value", color=TEXT_PRIMARY)
    ax2.set_title("Hypothesis Test p-Values", color=TEXT_PRIMARY)
    ax2.tick_params(colors=TEXT_PRIMARY)
    ax2.legend(facecolor=SURFACE_NAVY, edgecolor=BORDER_SLATE, labelcolor=TEXT_PRIMARY, fontsize=8)
    ax2.grid(axis="y", color=BORDER_SLATE, alpha=0.5)
    for spine in ax2.spines.values():
        spine.set_color(BORDER_SLATE)

    fig.suptitle(title, color=TEXT_PRIMARY, fontsize=11.5, y=0.99)
    fig.subplots_adjust(wspace=0.25, top=0.84)
    return _figure_to_png_bytes(fig)


def _render_sidebar() -> str:
    """Render sidebar navigation, global experiment controls, and session status."""
    with st.sidebar:
        st.markdown("### ⚛️ Quantum-QRNG Lab")
        st.caption("Qiskit SDK v2.x + AerSimulator")

        page = st.radio(
            "Navigation",
            options=[
                "1. Quantum Generator",
                "2. Statistical Analysis",
                "3. Noise & Debiasing Lab",
                "4. Random Utilities",
                "5. About & Methodology",
            ],
            index=0,
        )

        st.divider()
        st.markdown("#### Experiment Settings")

        def _sync_sb_qubits() -> None:
            st.session_state["cfg_qubits"] = st.session_state["sb_qubits"]

        def _sync_sb_shots() -> None:
            st.session_state["cfg_shots"] = st.session_state["sb_shots"]

        st.slider(
            "Qubits (n)",
            min_value=1,
            max_value=12,
            value=int(st.session_state["cfg_qubits"]),
            key="sb_qubits",
            on_change=_sync_sb_qubits,
        )
        st.select_slider(
            "Shots",
            options=[256, 512, 1024, 2048, 4096, 8192],
            value=int(st.session_state["cfg_shots"]),
            key="sb_shots",
            on_change=_sync_sb_shots,
        )
        st.session_state["cfg_alpha"] = st.selectbox(
            "Significance Level (alpha)",
            options=[0.01, 0.05, 0.10],
            index=[0.01, 0.05, 0.10].index(float(st.session_state["cfg_alpha"])),
            format_func=lambda v: f"{v:.2f}",
        )
        st.session_state["cfg_bit_order"] = st.selectbox(
            "Bit Ordering",
            options=["qiskit_little_endian", "qubit_order"],
            index=["qiskit_little_endian", "qubit_order"].index(
                str(st.session_state["cfg_bit_order"])
            ),
            help="qiskit_little_endian = c[n-1]...c[0]; qubit_order = c[0]...c[n-1].",
        )
        st.session_state["cfg_use_seed"] = st.checkbox(
            "Fix Simulator Seed (Reproducible)",
            value=bool(st.session_state["cfg_use_seed"]),
        )
        if st.session_state["cfg_use_seed"]:
            st.session_state["cfg_seed"] = int(
                st.number_input(
                    "Simulator Seed",
                    min_value=0,
                    max_value=2_147_483_647,
                    value=int(st.session_state["cfg_seed"]),
                    step=1,
                )
            )

        st.divider()
        st.markdown("#### Session Buffers")
        ideal_res: QRNGExecutionResult | None = st.session_state["ideal_qrng_result"]
        classical_res: ClassicalRNGResult | None = st.session_state["classical_prng_result"]
        noisy_res: QRNGExecutionResult | None = st.session_state["noisy_qrng_result"]
        vn_res: PostProcessingResult | None = st.session_state["von_neumann_result"]

        st.markdown(
            f'<div class="qrng-glass-list">'
            f'<div class="qrng-buffer-row"><span>Ideal Sim</span><span class="qrng-buffer-val">{len(ideal_res.bitstream) if ideal_res else 0:,} bits</span></div>'
            f'<div class="qrng-buffer-row"><span>Classical PRNG</span><span class="qrng-buffer-val">{len(classical_res.bitstream) if classical_res else 0:,} bits</span></div>'
            f'<div class="qrng-buffer-row"><span>Noisy Sim</span><span class="qrng-buffer-val">{len(noisy_res.bitstream) if noisy_res else 0:,} bits</span></div>'
            f'<div class="qrng-buffer-row"><span>Von Neumann</span><span class="qrng-buffer-val">{vn_res.output_bits if vn_res else 0:,} bits</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    return str(page)


def _active_seed() -> int | None:
    """Return configured seed if fixed-seed mode is enabled, else None."""
    if st.session_state["cfg_use_seed"]:
        return int(st.session_state["cfg_seed"])
    return None


def _run_ideal_simulation(num_qubits: int, shots: int) -> None:
    """Build QRNG circuit, run ideal AerSimulator, and store results in session state."""
    circuit = build_qrng_circuit(num_qubits=num_qubits)
    result = execute_qrng_circuit(
        circuit,
        shots=shots,
        noise_model=None,
        noise_profile="ideal",
        seed_simulator=_active_seed(),
        bit_order=str(st.session_state["cfg_bit_order"]),
    )
    st.session_state["ideal_circuit"] = circuit
    st.session_state["ideal_qrng_result"] = result


def _render_quantum_generator() -> None:
    """Section 1: Quantum circuit construction, AerSimulator execution, and outputs."""
    st.header("1. Quantum Generator")
    st.markdown(
        f'<div class="qrng-banner"><strong>Scientific Provenance:</strong> '
        f"{SIMULATOR_SCIENTIFIC_DISCLAIMER}</div>",
        unsafe_allow_html=True,
    )

    ctrl1, ctrl2, ctrl3 = st.columns([2, 2, 2])
    with ctrl1:
        def _sync_sec1_qubits() -> None:
            st.session_state["cfg_qubits"] = st.session_state["sec1_qubits"]

        num_qubits = int(
            st.slider(
                "Number of Qubits",
                min_value=1,
                max_value=12,
                value=int(st.session_state["cfg_qubits"]),
                key="sec1_qubits",
                on_change=_sync_sec1_qubits,
            )
        )
    with ctrl2:
        def _sync_sec1_shots() -> None:
            st.session_state["cfg_shots"] = st.session_state["sec1_shots"]

        shots = int(
            st.select_slider(
                "Number of Shots",
                options=[256, 512, 1024, 2048, 4096, 8192],
                value=int(st.session_state["cfg_shots"]),
                key="sec1_shots",
                on_change=_sync_sec1_shots,
            )
        )
    with ctrl3:
        st.write("")
        st.write("")
        if st.button("Run Ideal Quantum Simulation", type="primary", width="stretch"):
            _run_ideal_simulation(num_qubits=num_qubits, shots=shots)

    ideal_res: QRNGExecutionResult | None = st.session_state["ideal_qrng_result"]
    ideal_circuit = st.session_state["ideal_circuit"]

    if ideal_res is None or ideal_circuit is None:
        st.info(
            "Configure qubits and shots above, then click **Run Ideal Quantum Simulation** "
            "to execute Hadamard superposition sampling on `AerSimulator`."
        )
        preview_qc = build_qrng_circuit(num_qubits=num_qubits)
        st.code(render_circuit_text(preview_qc), language="text")
        return

    dist = analyze_bit_distribution(ideal_res.bitstream)
    elapsed_ms = float(ideal_res.metadata.get("elapsed_seconds", 0.0)) * 1000.0

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Qubits x Shots", f"{ideal_res.num_qubits} x {ideal_res.shots}")
    m2.metric("Total Bits", f"{len(ideal_res.bitstream):,}")
    m3.metric("0s / 1s", f"{dist.zeros_percentage:.2f}% / {dist.ones_percentage:.2f}%")
    m4.metric("|Diff from 50%|", f"{dist.abs_pct_deviation_from_50:.3f}%")
    m5.metric("Sim Runtime", f"{elapsed_ms:.1f} ms")

    st.caption(
        f"**Label:** {ideal_res.scientific_label} | **Backend:** `{ideal_res.backend_name}` | "
        f"**Bit Order:** `{ideal_res.bit_order}` | **Extraction:** `get_memory()`"
    )

    col_circ, col_hist = st.columns([1, 1.25])
    circuit_fig = render_circuit_figure(ideal_circuit, style="iqp-dark")
    circuit_png = _figure_to_png_bytes(circuit_fig)

    with col_circ:
        st.subheader("Quantum Circuit Diagram")
        st.image(circuit_png, width="stretch")
        with st.expander("ASCII / Text Circuit Representation"):
            st.code(render_circuit_text(ideal_circuit), language="text")

    with col_hist:
        st.subheader("Measurement Histogram & Bit Balance")
        if ideal_res.num_qubits <= 5:
            sorted_states = sorted(ideal_res.counts.keys())
            fig_hist = go.Figure(
                data=[
                    go.Bar(
                        x=sorted_states,
                        y=[ideal_res.counts[s] for s in sorted_states],
                        marker_color=ACCENT_TEAL,
                        name="Shot Counts",
                    )
                ]
            )
            fig_hist.update_xaxes(title_text="Bitstring Outcome")
        else:
            int_values = [int(bs, 2) for bs in ideal_res.raw_bitstrings]
            fig_hist = go.Figure(
                data=[
                    go.Histogram(
                        x=int_values,
                        nbinsx=min(32, 1 << ideal_res.num_qubits),
                        marker_color=ACCENT_TEAL,
                        name="Shot Value Distribution",
                    )
                ]
            )
            fig_hist.update_xaxes(
                title_text=f"Shot Decimal Value (0 to {(1 << ideal_res.num_qubits) - 1})"
            )
        fig_hist.update_yaxes(title_text="Frequency")
        st.plotly_chart(
            _style_plotly_dark(fig_hist, "Measured Outcome Distribution", height=320),
            width="stretch",
        )

        fig_bits = go.Figure(
            data=[
                go.Bar(
                    x=["0 Bits", "1 Bits"],
                    y=[dist.zeros_percentage, dist.ones_percentage],
                    marker_color=["#38bdf8", ACCENT_TEAL],
                    text=[f"{dist.zeros_percentage:.2f}%", f"{dist.ones_percentage:.2f}%"],
                    textposition="outside",
                )
            ]
        )
        fig_bits.add_hline(y=50.0, line_dash="dash", line_color="#cbd5e1")
        fig_bits.update_yaxes(range=[0, 62], title_text="Percentage (%)")
        st.plotly_chart(
            _style_plotly_dark(fig_bits, "Aggregated 0 vs 1 Bit Distribution", height=240),
            width="stretch",
        )

    tab_chrono, tab_counts = st.columns(2)
    with tab_chrono:
        st.subheader("Chronological Shot Sample (`get_memory()`)")
        sample_n = min(25, len(ideal_res.raw_bitstrings))
        df_shots = pd.DataFrame(
            {
                "Shot #": list(range(sample_n)),
                "Bitstring": ideal_res.raw_bitstrings[:sample_n],
                "Integer Value": [int(bs, 2) for bs in ideal_res.raw_bitstrings[:sample_n]],
            }
        )
        st.dataframe(df_shots, width="stretch", hide_index=True, height=260)

    with tab_counts:
        st.subheader("Measurement Counts")
        sorted_counts = sorted(
            ideal_res.counts.items(), key=lambda item: (-item[1], item[0])
        )
        df_counts = pd.DataFrame(
            {
                "Bitstring": [k for k, _ in sorted_counts[:50]],
                "Count": [v for _, v in sorted_counts[:50]],
                "Share (%)": [round((v / ideal_res.shots) * 100.0, 3) for _, v in sorted_counts[:50]],
            }
        )
        st.dataframe(df_counts, width="stretch", hide_index=True, height=260)

    st.subheader("Exports & Downloads")
    hist_png = _build_histogram_png(
        ideal_res.counts,
        ideal_res.num_qubits,
        f"QRNG Ideal Simulator Histogram ({ideal_res.num_qubits}q, {ideal_res.shots} shots)",
    )
    d1, d2, d3, d4 = st.columns(4)
    d1.download_button(
        "Download Raw JSON",
        data=json.dumps(ideal_res.to_dict(), indent=2),
        file_name=f"qrng_ideal_{ideal_res.num_qubits}q_{ideal_res.shots}shots.json",
        mime="application/json",
        width="stretch",
    )
    d2.download_button(
        "Download Bitstream (.txt)",
        data=ideal_res.bitstream,
        file_name=f"qrng_ideal_{ideal_res.num_qubits}q_{ideal_res.shots}shots.txt",
        mime="text/plain",
        width="stretch",
    )
    d3.download_button(
        "Download Circuit (.png)",
        data=circuit_png,
        file_name=f"qrng_circuit_{ideal_res.num_qubits}q.png",
        mime="image/png",
        width="stretch",
    )
    d4.download_button(
        "Download Histogram (.png)",
        data=hist_png,
        file_name=f"qrng_histogram_{ideal_res.num_qubits}q.png",
        mime="image/png",
        width="stretch",
    )


def _render_statistical_analysis() -> None:
    """Section 2: Classical PRNG baseline vs Ideal Quantum Simulator statistical audit."""
    st.header("2. Statistical Analysis")
    alpha = float(st.session_state["cfg_alpha"])

    st.markdown(
        f'<div class="qrng-banner"><strong>Statistical Audit Standard (alpha = {alpha:.2f}):</strong> '
        f"{STATISTICAL_AUDIT_DISCLAIMER}</div>",
        unsafe_allow_html=True,
    )

    ideal_res: QRNGExecutionResult | None = st.session_state["ideal_qrng_result"]
    target_bits = (
        len(ideal_res.bitstream)
        if ideal_res is not None
        else int(st.session_state["cfg_qubits"]) * int(st.session_state["cfg_shots"])
    )

    c1, c2, c3 = st.columns([2, 2, 2])
    with c1:
        classical_bits = int(
            st.number_input(
                "Classical PRNG Bit Length",
                min_value=128,
                max_value=100_000,
                value=target_bits,
                step=256,
            )
        )
    with c2:
        st.write("")
        st.write("")
        if st.button("Generate Classical PRNG Baseline", type="primary", width="stretch"):
            st.session_state["classical_prng_result"] = generate_classical_bits(
                num_bits=classical_bits,
                seed=_active_seed(),
            )
    with c3:
        st.write("")
        st.write("")
        if st.button("Run Quantum + Classical Comparison", width="stretch"):
            _run_ideal_simulation(
                num_qubits=int(st.session_state["cfg_qubits"]),
                shots=int(st.session_state["cfg_shots"]),
            )
            q_len = len(st.session_state["ideal_qrng_result"].bitstream)
            st.session_state["classical_prng_result"] = generate_classical_bits(
                num_bits=q_len,
                seed=_active_seed(),
            )

    ideal_res = st.session_state["ideal_qrng_result"]
    classical_res: ClassicalRNGResult | None = st.session_state["classical_prng_result"]

    if ideal_res is None and classical_res is None:
        st.info(
            "Click **Run Quantum + Classical Comparison** (or generate the classical baseline "
            "after running Section 1) to run the statistical battery."
        )
        return

    audit_entries: list[tuple[str, str, RandomnessReport]] = []
    if ideal_res is not None:
        rep_q = evaluate_bitstream(
            ideal_res.bitstream,
            source_label=ideal_res.scientific_label,
            alpha=alpha,
        )
        audit_entries.append(("Ideal Quantum Sim", ideal_res.scientific_label, rep_q))

    if classical_res is not None:
        rep_c = evaluate_bitstream(
            classical_res.bitstream,
            source_label=classical_res.scientific_label,
            alpha=alpha,
        )
        audit_entries.append(("Classical PRNG (MT19937)", classical_res.scientific_label, rep_c))

    rows: list[dict[str, Any]] = []
    for short_name, sci_label, rep in audit_entries:
        bd = rep.bit_distribution
        chi = rep.chi_square_test
        ww = rep.wald_wolfowitz_runs_test
        rows.append(
            {
                "Source": short_name,
                "Bits": rep.num_bits,
                "0s (%)": round(bd.zeros_percentage, 3),
                "1s (%)": round(bd.ones_percentage, 3),
                "|Diff from 50%|": round(bd.abs_pct_deviation_from_50, 3),
                "Shannon H (bits/bit)": round(rep.shannon_entropy_per_bit, 6),
                "Chi-Square Stat": round(chi.statistic, 4),
                "Chi-Square p": float(f"{chi.p_value:.4g}"),
                "Chi-Square Verdict": "PASS" if chi.passed else "FAIL (Reject H0)",
                "Runs Obs / Exp": f"{ww.details['observed_runs']} / {ww.details['expected_runs']:.1f}",
                "Runs Z": round(ww.statistic, 4),
                "Runs p": float(f"{ww.p_value:.4g}"),
                "Runs Verdict": "PASS" if ww.passed else "FAIL (Reject H0)",
                "Provenance": sci_label,
            }
        )

    st.subheader("Comparison Summary")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    col_l, col_r = st.columns(2)
    with col_l:
        fig_dist = go.Figure()
        fig_dist.add_trace(
            go.Bar(
                name="0 Bits (%)",
                x=[lbl for lbl, _, _ in audit_entries],
                y=[r.bit_distribution.zeros_percentage for _, _, r in audit_entries],
                marker_color="#38bdf8",
            )
        )
        fig_dist.add_trace(
            go.Bar(
                name="1 Bits (%)",
                x=[lbl for lbl, _, _ in audit_entries],
                y=[r.bit_distribution.ones_percentage for _, _, r in audit_entries],
                marker_color=ACCENT_TEAL,
            )
        )
        fig_dist.add_hline(y=50.0, line_dash="dash", line_color="#cbd5e1")
        fig_dist.update_layout(barmode="group")
        fig_dist.update_yaxes(range=[0, 64], title_text="Percentage (%)")
        st.plotly_chart(
            _style_plotly_dark(fig_dist, "Zero / One Bit Proportions", height=330),
            width="stretch",
        )

    with col_r:
        fig_p = go.Figure()
        fig_p.add_trace(
            go.Bar(
                name="Pearson Chi-Square p",
                x=[lbl for lbl, _, _ in audit_entries],
                y=[r.chi_square_test.p_value for _, _, r in audit_entries],
                marker_color=COLOR_EMERALD,
            )
        )
        fig_p.add_trace(
            go.Bar(
                name="Wald-Wolfowitz Runs p",
                x=[lbl for lbl, _, _ in audit_entries],
                y=[r.wald_wolfowitz_runs_test.p_value for _, _, r in audit_entries],
                marker_color="#38bdf8",
            )
        )
        fig_p.add_hline(
            y=alpha,
            line_dash="dash",
            line_color=COLOR_CORAL,
            annotation_text=f"alpha = {alpha:.2f}",
        )
        fig_p.update_layout(barmode="group")
        fig_p.update_yaxes(range=[0, 1.1], title_text="p-value")
        st.plotly_chart(
            _style_plotly_dark(fig_p, "Hypothesis Test p-Values", height=330),
            width="stretch",
        )

    st.subheader("Per-Test PASS / FAIL Interpretation")
    for short_name, sci_label, rep in audit_entries:
        with st.expander(f"{short_name} — {rep.passed_count}/{rep.total_tests} checks with p > {alpha:.2f}", expanded=True):
            st.caption(sci_label)
            for t in rep.tests:
                verdict = "PASS" if t.passed else "FAIL (Reject H0)"
                st.markdown(
                    f"- **{t.name}**: `{verdict}` | stat=`{t.statistic:.4f}`, "
                    f"p-value=`{t.p_value:.6g}` — {t.interpretation}"
                )

    with st.expander("Metric Guide (Concise Explanations)"):
        st.markdown(
            "- **Zero / One Balance:** Measures global symbol proportions against the ideal 50/50 split.\n"
            "- **Shannon Entropy $H(X)$:** Binary uncertainty $-\\sum p_i \\log_2 p_i$ in bits/bit (maximum `1.0` when $p_0=p_1=0.5$).\n"
            "- **Pearson Chi-Square Test:** Tests whether observed zero/one counts significantly deviate from equal expected frequencies (`[n/2, n/2]`).\n"
            "- **Wald-Wolfowitz Runs Test:** Evaluates chronological bit alternation/clustering (`runs`) directly from sequence order; exposes deterministic patterns like `010101...` that fool frequency-only checks.\n"
            f"- **Threshold Rule (`alpha = {alpha:.2f}`):** `p > alpha` indicates insufficient evidence to reject $H_0$; it never proves true physical randomness or cryptographic security."
        )

    report_payload = {
        "generated_utc": utc_timestamp_iso(),
        "significance_level": alpha,
        "disclaimer": STATISTICAL_AUDIT_DISCLAIMER,
        "sources": [
            {"name": lbl, "classification": sci, "audit": rep.to_dict()}
            for lbl, sci, rep in audit_entries
        ],
    }
    chart_png = _build_audit_comparison_png(
        [(lbl, rep) for lbl, _, rep in audit_entries],
        alpha=alpha,
        title="Statistical Randomness Audit Comparison",
    )
    dl1, dl2 = st.columns(2)
    dl1.download_button(
        "Download Statistical Audit Report (.json)",
        data=json.dumps(report_payload, indent=2),
        file_name="statistical_audit_comparison.json",
        mime="application/json",
        width="stretch",
    )
    dl2.download_button(
        "Download Comparison Chart (.png)",
        data=chart_png,
        file_name="statistical_comparison_chart.png",
        mime="image/png",
        width="stretch",
    )


def _render_noise_and_debiasing_lab() -> None:
    """Section 3: Configurable asymmetric readout & thermal noise + Von Neumann extraction."""
    st.header("3. Noise & Debiasing Lab")
    alpha = float(st.session_state["cfg_alpha"])
    num_qubits = int(st.session_state["cfg_qubits"])
    shots = int(st.session_state["cfg_shots"])

    c1, c2 = st.columns(2)
    with c1:
        p01 = float(
            st.slider(
                "Asymmetric Readout Error P(read 0 | state |1>)",
                min_value=0.0,
                max_value=0.40,
                value=DEFAULT_EXCITED_TO_GROUND_READOUT_ERROR,
                step=0.01,
                help="Models excited-state |1> relaxation to |0> during measurement.",
            )
        )
    with c2:
        p10 = float(
            st.slider(
                "Asymmetric Readout Error P(read 1 | state |0>)",
                min_value=0.0,
                max_value=0.40,
                value=0.0,
                step=0.01,
            )
        )

    use_thermal = st.checkbox("Include Thermal Relaxation Noise (T1 / T2)", value=False)
    t1_ns: float | None = None
    t2_ns: float | None = None
    gate_time_ns: float | None = None
    thermal_valid = True
    if use_thermal:
        tc1, tc2, tc3 = st.columns(3)
        with tc1:
            t1_ns = float(st.number_input("T1 (ns)", min_value=100.0, max_value=1_000_000.0, value=50_000.0, step=1000.0))
        with tc2:
            t2_ns = float(st.number_input("T2 (ns, <= 2*T1)", min_value=100.0, max_value=2_000_000.0, value=40_000.0, step=1000.0))
        with tc3:
            gate_time_ns = float(st.number_input("Gate Time (ns)", min_value=1.0, max_value=50_000.0, value=100.0, step=10.0))
        if t2_ns > 2.0 * t1_ns:
            thermal_valid = False
            st.error(f"Invalid thermal relaxation parameters: T2 ({t2_ns:.0f} ns) cannot exceed 2 * T1 ({2.0 * t1_ns:.0f} ns).")

    b1, b2 = st.columns(2)
    with b1:
        if st.button("Run Noisy Simulation", type="primary", disabled=not thermal_valid, width="stretch"):
            noisy_res = run_noisy_qrng_simulation(
                num_qubits=num_qubits,
                shots=shots,
                p_readout_0_given_1=p01,
                p_readout_1_given_0=p10,
                t1_ns=t1_ns,
                t2_ns=t2_ns,
                gate_time_ns=gate_time_ns,
                seed_simulator=_active_seed(),
                bit_order=str(st.session_state["cfg_bit_order"]),
            )
            st.session_state["noisy_qrng_result"] = noisy_res
            st.session_state["von_neumann_result"] = None
    with b2:
        noisy_res_curr: QRNGExecutionResult | None = st.session_state["noisy_qrng_result"]
        if st.button(
            "Apply Von Neumann Extraction",
            disabled=noisy_res_curr is None,
            width="stretch",
        ) and noisy_res_curr is not None:
            st.session_state["von_neumann_result"] = von_neumann_extract(noisy_res_curr.bitstream)

    noisy_res: QRNGExecutionResult | None = st.session_state["noisy_qrng_result"]
    vn_res: PostProcessingResult | None = st.session_state["von_neumann_result"]

    if noisy_res is None:
        st.info(
            "Adjust asymmetric readout or thermal relaxation parameters above and click "
            "**Run Noisy Simulation**, then apply **Von Neumann Extraction**."
        )
        return

    noisy_rep = evaluate_bitstream(noisy_res.bitstream, source_label="Noisy Simulator", alpha=alpha)
    st.subheader("Raw Noisy Simulation Results")
    nm1, nm2, nm3, nm4 = st.columns(4)
    nm1.metric("Noisy Bits", f"{noisy_rep.num_bits:,}")
    nm2.metric("0s / 1s", f"{noisy_rep.bit_distribution.zeros_percentage:.2f}% / {noisy_rep.bit_distribution.ones_percentage:.2f}%")
    nm3.metric("Shannon Entropy", f"{noisy_rep.shannon_entropy_per_bit:.6f}")
    nm4.metric("Chi-Square Verdict", "PASS" if noisy_rep.chi_square_test.passed else "FAIL (Bias Detected)")

    with st.expander("Sample Raw Noisy Chronological Shots (`get_memory()`)"):
        st.code(" ".join(noisy_res.raw_bitstrings[:16]), language="text")

    if vn_res is not None:
        if vn_res.output_bits == 0:
            st.warning(
                "Von Neumann extraction discarded all examined pairs (`00`/`11`), yielding 0 output bits. "
                "Increase shots or reduce extreme readout bias."
            )
            return
        vn_rep = evaluate_bitstream(vn_res.bitstream, source_label="Von Neumann Extracted", alpha=alpha)
        st.subheader("Von Neumann Extraction Results")
        vm1, vm2, vm3, vm4, vm5 = st.columns(5)
        vm1.metric("Pairs Examined", f"{vn_res.pairs_examined:,}")
        vm2.metric("Pairs Discarded", f"{vn_res.pairs_discarded:,}")
        vm3.metric("Output Bits", f"{vn_res.output_bits:,}")
        vm4.metric("Extraction Efficiency", f"{vn_res.extraction_efficiency:.2%}")
        vm5.metric("Pair Yield", f"{vn_res.pair_acceptance_rate:.2%}")

        st.subheader("Raw Noisy vs. Von Neumann Extracted Audit")
        compare_entries: list[tuple[str, RandomnessReport]] = [
            ("Raw Noisy Sim", noisy_rep),
            ("Von Neumann Extracted", vn_rep),
        ]
        ideal_res: QRNGExecutionResult | None = st.session_state["ideal_qrng_result"]
        if ideal_res is not None:
            ideal_rep = evaluate_bitstream(ideal_res.bitstream, source_label="Ideal Sim", alpha=alpha)
            compare_entries.insert(0, ("Ideal Sim", ideal_rep))

        comp_rows = []
        for name, rep in compare_entries:
            comp_rows.append(
                {
                    "Stage": name,
                    "Bits": rep.num_bits,
                    "0s (%)": round(rep.bit_distribution.zeros_percentage, 3),
                    "1s (%)": round(rep.bit_distribution.ones_percentage, 3),
                    "|Diff from 50%|": round(rep.bit_distribution.abs_pct_deviation_from_50, 3),
                    "Shannon H": round(rep.shannon_entropy_per_bit, 6),
                    "Chi-Square Stat": round(rep.chi_square_test.statistic, 4),
                    "Chi-Square p": float(f"{rep.chi_square_test.p_value:.4g}"),
                    "Chi-Square": "PASS" if rep.chi_square_test.passed else "FAIL",
                    "Runs Z": round(rep.wald_wolfowitz_runs_test.statistic, 4),
                    "Runs p": float(f"{rep.wald_wolfowitz_runs_test.p_value:.4g}"),
                    "Runs Test": "PASS" if rep.wald_wolfowitz_runs_test.passed else "FAIL",
                }
            )
        st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

        pc1, pc2 = st.columns(2)
        with pc1:
            fig_nb = go.Figure(
                data=[
                    go.Bar(
                        name="0s (%)",
                        x=[n for n, _ in compare_entries],
                        y=[r.bit_distribution.zeros_percentage for _, r in compare_entries],
                        marker_color="#38bdf8",
                    ),
                    go.Bar(
                        name="1s (%)",
                        x=[n for n, _ in compare_entries],
                        y=[r.bit_distribution.ones_percentage for _, r in compare_entries],
                        marker_color=ACCENT_TEAL,
                    ),
                ]
            )
            fig_nb.add_hline(y=50.0, line_dash="dash", line_color="#cbd5e1")
            fig_nb.update_layout(barmode="group")
            fig_nb.update_yaxes(range=[0, 66], title_text="Percentage (%)")
            st.plotly_chart(
                _style_plotly_dark(fig_nb, "Bit Balance Recovery", height=320),
                width="stretch",
            )
        with pc2:
            pair_counts = vn_res.metadata.get("pair_counts", {})
            fig_pairs = go.Figure(
                data=[
                    go.Bar(
                        x=["01 -> 0", "10 -> 1", "00 (discard)", "11 (discard)"],
                        y=[
                            pair_counts.get("01", 0),
                            pair_counts.get("10", 0),
                            pair_counts.get("00", 0),
                            pair_counts.get("11", 0),
                        ],
                        marker_color=[ACCENT_TEAL, "#38bdf8", "#64748b", "#475569"],
                    )
                ]
            )
            fig_pairs.update_yaxes(title_text="Pair Count")
            st.plotly_chart(
                _style_plotly_dark(fig_pairs, "Von Neumann Pair Mapping Breakdown", height=320),
                width="stretch",
            )

        st.warning(f"**Limitations of Von Neumann Debiasing:** {VON_NEUMANN_LIMITATIONS}")

        debias_chart_png = _build_audit_comparison_png(
            compare_entries,
            alpha=alpha,
            title="Noise vs. Von Neumann Debiasing Comparison",
        )
        audit_report = {
            "generated_utc": utc_timestamp_iso(),
            "alpha": alpha,
            "limitations": VON_NEUMANN_LIMITATIONS,
            "von_neumann_yield": vn_res.to_dict(include_bitstream=False),
            "comparisons": {name: rep.to_dict() for name, rep in compare_entries},
        }

        dl1, dl2, dl3, dl4 = st.columns(4)
        dl1.download_button(
            "Download Raw Noisy (.json)",
            data=json.dumps(noisy_res.to_dict(), indent=2),
            file_name="qrng_noisy_raw.json",
            mime="application/json",
            width="stretch",
        )
        dl2.download_button(
            "Download Extracted (.json)",
            data=json.dumps(vn_res.to_dict(), indent=2),
            file_name="qrng_von_neumann_extracted.json",
            mime="application/json",
            width="stretch",
        )
        dl3.download_button(
            "Download Audit Report (.json)",
            data=json.dumps(audit_report, indent=2),
            file_name="noise_debiasing_audit.json",
            mime="application/json",
            width="stretch",
        )
        dl4.download_button(
            "Download Chart (.png)",
            data=debias_chart_png,
            file_name="noise_debiasing_chart.png",
            mime="image/png",
            width="stretch",
        )
    else:
        st.info("Click **Apply Von Neumann Extraction** above to debias the noisy bitstream and compare statistical audits.")
        st.download_button(
            "Download Raw Noisy (.json)",
            data=json.dumps(noisy_res.to_dict(), indent=2),
            file_name="qrng_noisy_raw.json",
            mime="application/json",
        )


def _get_available_bit_sources() -> dict[str, dict[str, Any]]:
    """Collect active bitstreams currently available in session state."""
    sources: dict[str, dict[str, Any]] = {}

    vn_res: PostProcessingResult | None = st.session_state["von_neumann_result"]
    if vn_res is not None and vn_res.output_bits > 0:
        sources["Von Neumann Extracted (from Noisy Sim)"] = {
            "bitstream": vn_res.bitstream,
            "source_type": "simulator",
            "was_debiased": True,
            "label": "Simulated Quantum Measurements -> Von Neumann Debiased",
        }

    ideal_res: QRNGExecutionResult | None = st.session_state["ideal_qrng_result"]
    if ideal_res is not None:
        sources["Ideal Quantum Simulator (Raw)"] = {
            "bitstream": ideal_res.bitstream,
            "source_type": "simulator" if ideal_res.is_simulated else "real_qpu",
            "was_debiased": False,
            "label": ideal_res.scientific_label,
        }

    noisy_res: QRNGExecutionResult | None = st.session_state["noisy_qrng_result"]
    if noisy_res is not None:
        sources["Noisy Quantum Simulator (Raw)"] = {
            "bitstream": noisy_res.bitstream,
            "source_type": "simulator" if noisy_res.is_simulated else "real_qpu",
            "was_debiased": False,
            "label": f"{noisy_res.scientific_label} ({noisy_res.metadata.get('noise_profile')})",
        }

    return sources


def _ensure_utility_consumer(source_key: str, source_meta: dict[str, Any]) -> RandomBitstreamConsumer:
    """Return persistent sequential consumer for the selected bitstream."""
    sig = f"{source_key}:{len(source_meta['bitstream'])}:{hash(source_meta['bitstream'])}"
    consumer: RandomBitstreamConsumer | None = st.session_state["utility_consumer"]
    if consumer is None or st.session_state["utility_consumer_sig"] != sig:
        consumer = RandomBitstreamConsumer(
            source_meta["bitstream"],
            source_type=source_meta["source_type"],
            source_label=source_meta["label"],
            was_debiased=source_meta["was_debiased"],
        )
        st.session_state["utility_consumer"] = consumer
        st.session_state["utility_consumer_sig"] = sig
        st.session_state["utility_int_history"] = []
        st.session_state["utility_hex_history"] = []
        st.session_state["utility_last_error"] = None
    return consumer


def _render_random_utilities() -> None:
    """Section 4: Bounded rejection-sampled integers and hex tokens from active bits."""
    st.header("4. Random Utilities")
    sources = _get_available_bit_sources()

    if not sources:
        st.info(
            "No quantum simulator or debiased bitstream is active yet. Generate one now or visit "
            "**1. Quantum Generator** / **3. Noise & Debiasing Lab**."
        )
        if st.button("Run Quick Ideal 8-Qubit Simulation (2048 Shots)", type="primary"):
            _run_ideal_simulation(
                num_qubits=int(st.session_state["cfg_qubits"]),
                shots=int(st.session_state["cfg_shots"]),
            )
            st.rerun()
        return

    src_col, reset_col = st.columns([3, 1])
    with src_col:
        selected_source = st.selectbox("Entropy Bitstream Source", options=list(sources.keys()))
    source_meta = sources[selected_source]
    consumer = _ensure_utility_consumer(selected_source, source_meta)

    with reset_col:
        st.write("")
        st.write("")
        if st.button("Reset Bitstream Buffer", width="stretch"):
            st.session_state["utility_consumer"] = None
            consumer = _ensure_utility_consumer(selected_source, source_meta)

    status = consumer.status()
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total Bits", f"{status['total_bits']:,}")
    s2.metric("Bits Consumed", f"{status['bits_consumed']:,}")
    s3.metric("Remaining Bits", f"{status['remaining_bits']:,}")
    s4.metric("Rejected Candidates", f"{status['total_rejected_candidates']:,}")

    st.markdown(
        f'<div class="qrng-banner"><strong>Source Status:</strong> {status["source_label"]} | '
        f'<strong>Origin:</strong> <code>{status["source_kind"]}</code> '
        f'(<code>is_simulated={status["is_simulated"]}</code>) | '
        f'<strong>Debiased:</strong> <code>{status["was_debiased"]}</code> — '
        f"Sequential consumption with zero classical fallback.</div>",
        unsafe_allow_html=True,
    )

    if st.session_state["utility_last_error"]:
        st.error(st.session_state["utility_last_error"])

    col_int, col_hex = st.columns(2)
    with col_int:
        st.subheader("Bounded Integer Generator (Rejection Sampling)")
        ic1, ic2, ic3 = st.columns(3)
        with ic1:
            min_bound = int(st.number_input("Min (a)", value=1, step=1))
        with ic2:
            max_bound = int(st.number_input("Max (b)", value=6, step=1))
        with ic3:
            int_count = int(st.number_input("Count", min_value=1, max_value=500, value=10, step=1))

        if st.button("Generate Bounded Integers", type="primary", width="stretch"):
            st.session_state["utility_last_error"] = None
            try:
                draws = [consumer.next_int_detailed(min_bound, max_bound).to_dict() for _ in range(int_count)]
                st.session_state["utility_int_history"] = draws
            except (InsufficientBitsError, ValueError, TypeError) as exc:
                st.session_state["utility_last_error"] = f"{type(exc).__name__}: {exc}"
            st.rerun()

        if st.session_state["utility_int_history"]:
            draws = st.session_state["utility_int_history"]
            st.success(f"Generated values: {[d['value'] for d in draws]}")
            st.dataframe(pd.DataFrame(draws), width="stretch", hide_index=True, height=220)

    with col_hex:
        st.subheader("Hexadecimal Token Generator")
        hc1, hc2, hc3 = st.columns([2, 2, 1.5])
        with hc1:
            token_len = int(st.number_input("Hex Chars", min_value=1, max_value=256, value=16, step=4))
        with hc2:
            token_count = int(st.number_input("Tokens", min_value=1, max_value=50, value=3, step=1))
        with hc3:
            st.write("")
            st.write("")
            uppercase_hex = st.checkbox("Uppercase", value=False)

        if st.button("Generate Hex Tokens", type="primary", width="stretch"):
            st.session_state["utility_last_error"] = None
            try:
                tokens = [
                    tok.to_dict()
                    for tok in consumer.generate_hex_tokens(
                        token_length=token_len,
                        count=token_count,
                        uppercase=uppercase_hex,
                    )
                ]
                st.session_state["utility_hex_history"] = tokens
            except (InsufficientBitsError, ValueError, TypeError) as exc:
                st.session_state["utility_last_error"] = f"{type(exc).__name__}: {exc}"
            st.rerun()

        if st.session_state["utility_hex_history"]:
            tokens = st.session_state["utility_hex_history"]
            for idx, tok in enumerate(tokens, start=1):
                st.code(f"[{idx}] {tok['token']}", language="text")
            st.caption(
                f"{tokens[0]['provenance_label']} — {tokens[0]['security_notice']}"
            )

    export_payload = {
        "generated_utc": utc_timestamp_iso(),
        "consumer_status": consumer.status(),
        "bounded_integers": st.session_state["utility_int_history"],
        "hex_tokens": st.session_state["utility_hex_history"],
    }
    st.download_button(
        "Download Utility Outputs (.json)",
        data=json.dumps(export_payload, indent=2),
        file_name="qrng_utility_outputs.json",
        mime="application/json",
    )


def _render_about_section() -> None:
    """Section 5: Project objectives, quantum/statistical concepts, stack, and limitations."""
    st.header("5. About & Methodology")
    st.markdown(
        "### Project Objective\n"
        "Build a modular, scientifically transparent **Quantum Random Number Generator (QRNG) & Statistical Tester** "
        "that demonstrates quantum superposition measurement, classical PRNG comparison, NISQ readout/thermal "
        "noise bias, classical Von Neumann extraction, and unbiased downstream random formatting.\n\n"
        "### Core Concepts\n"
        "1. **Hadamard Superposition & Born Rule:** Each qubit is initialized in $|0\\rangle$ and transformed via "
        "$H|0\\rangle = \\frac{1}{\\sqrt{2}}(|0\\rangle + |1\\rangle)$, yielding equal ideal outcome probabilities "
        "across $2^n$ basis states upon $Z$-basis measurement.\n"
        "2. **Chronological Memory (`get_memory()`):** Individual shots are extracted in chronological order using "
        "`AerSimulator.run(..., memory=True)` and never reconstructed from aggregated histogram counts.\n"
        "3. **Qiskit Little-Endian Convention:** Qiskit places classical bit `c[0]` (from `q[0]`) at the rightmost "
        "bitstring character (`c[n-1]...c[0]`); normalization keeps counts and bitstreams consistent.\n"
        "4. **Statistical Auditing (`alpha = 0.05`):** Combines zero/one balance, Shannon entropy, Pearson Chi-Square, "
        "and chronological Wald-Wolfowitz Runs tests.\n"
        "5. **Noise & Von Neumann Extraction:** Asymmetric measurement decay $P(0|1)$ shifts 0/1 frequencies; "
        "non-overlapping pair extraction (`01 -> 0`, `10 -> 1`, discard `00`/`11`) removes stationary i.i.d. bias.\n"
        "6. **Unbiased Practical Formatting:** Power-of-two rejection sampling maps bit chunks to bounded integers "
        "`[a, b]` without modulo bias and never falls back to Python `random` on exhaustion.\n\n"
        "### Tools & Environment\n"
        f"- **Quantum SDK:** Qiskit `{qiskit.__version__}` + Qiskit Aer `{qiskit_aer.__version__}`\n"
        f"- **Statistical Engine:** SciPy `{scipy.__version__}`, NumPy, Pandas\n"
        "- **Interface & Charts:** Streamlit, Plotly, Matplotlib\n\n"
        "### Critical Scientific Limitations\n"
        "- **Simulated vs. Real QPU Entropy:** Local `AerSimulator` runs sample theoretical probabilities using "
        "classical pseudo-random algorithms and do **not** generate true physical quantum entropy.\n"
        "- **Statistical Hypothesis Scope:** A `p-value > alpha` means insufficient evidence to reject $H_0$; "
        "deterministic PRNGs like MT19937 also pass these tests despite being predictable.\n"
        "- **Von Neumann Limitations:** Removes static bias only for stationary independent trials; it does not "
        "repair temporal correlations or drifting hardware error rates."
    )


def main() -> None:
    """Application entrypoint for the Streamlit Quantum-QRNG dashboard."""
    st.set_page_config(
        page_title="True Quantum Random Number Generator (QRNG) & Statistical Tester",
        page_icon="⚛️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _apply_custom_css()
    _init_session_state()

    st.html(
        textwrap.dedent(
            f"""
            <div class="qrng-hero">
                <div class="qrng-hero-title">⚛️ True Quantum Random Number Generator (QRNG) &amp; Statistical Tester</div>
                <div class="qrng-hero-sub">
                    Intermediate-Level Quantum Computing Dashboard — Modular Qiskit v2.x, AerSimulator,
                    Statistical Audit &amp; Debiasing Lab
                </div>
                <div class="qrng-pill-row">
                    <span class="qrng-pill">Qiskit {qiskit.__version__}</span>
                    <span class="qrng-pill">Qiskit Aer {qiskit_aer.__version__}</span>
                    <span class="qrng-pill">SciPy {scipy.__version__}</span>
                    <span class="qrng-pill">Chronological get_memory()</span>
                    <span class="qrng-pill">Simulated Quantum Lab</span>
                </div>
            </div>
            """
        )
    )

    active_page = _render_sidebar()

    if active_page.startswith("1."):
        _render_quantum_generator()
    elif active_page.startswith("2."):
        _render_statistical_analysis()
    elif active_page.startswith("3."):
        _render_noise_and_debiasing_lab()
    elif active_page.startswith("4."):
        _render_random_utilities()
    else:
        _render_about_section()


if __name__ == "__main__":
    main()
