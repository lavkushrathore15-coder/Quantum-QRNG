# Presentation Outline — True Quantum Random Number Generator (QRNG) & Statistical Tester

This outline defines the structure and verified evidence for [`QRNG_Project_Presentation.pptx`](../QRNG_Project_Presentation.pptx), covering all **12 required Project Submission Guidelines sections**. All numbers and artifacts correspond exclusively to genuine execution outputs (`seed=20261215`, $\alpha = 0.05$) on local `qiskit_aer.AerSimulator` (`qiskit 2.6.3`, `qiskit-aer 0.18.4`).

---

## Slide 1 — 1. Project Title
- **Title:** True Quantum Random Number Generator (QRNG) & Statistical Tester
- **Subtitle:** Individual Quantum Computing Internship Project — Simulation, Statistical Auditing, Debiasing & Unbiased Formatting
- **Stack Badges:** Python `3.13.5` | Qiskit SDK `2.6.3` | Qiskit Aer `0.18.4` | SciPy `1.18.1` | Streamlit `1.68.0`
- **Scientific Notice:** Local `AerSimulator` runs generate simulated quantum-circuit measurements (`is_simulated=True`), not true physical QPU entropy.

## Slide 2 — 2. Project Level: Intermediate
- **Why Intermediate Level:** Goes beyond a single-qubit Hadamard demo to implement a full-stack, cleanly separated software & validation pipeline:
  - Parameterized $1$-to-$n$-qubit circuit generator & modern Qiskit v2 transpiler pass manager.
  - Chronological shot extraction (`memory=True`, `get_memory()`), explicitly preventing count-reconstruction order bugs.
  - Multi-test hypothesis validation vs. deterministic classical PRNG baseline (`MT19937`).
  - Realistic NISQ noise injection (asymmetric readout $P(0 \mid 1) = 10\%$ and $T_1/T_2$ thermal relaxation) + classical Von Neumann extraction.
  - Unbiased rejection-sampled utilities & glossy interactive Streamlit research dashboard.

## Slide 3 — 3. Problem Statement
- **Classical PRNG Predictability:** Standard software generators (e.g., Python `random` / `MT19937`) are deterministic state machines — predictable once internal state is observed, even though they pass basic statistical frequency tests.
- **Imperfect Physical / Noisy Quantum Readout:** Real NISQ qubits suffer measurement decay and thermal decoherence (biasing outcomes toward $|0\rangle$), degrading raw randomness unless debiasing extractors are applied and quantified.
- **Downstream & Epistemic Pitfalls:** Naive modulo mapping (`val % range`) introduces uniform integer bias, aggregated counts erase chronological correlations, and mislabeling local simulators as "true quantum hardware entropy" misrepresents physical provenance.

## Slide 4 — 4. Project Overview
- **Modular Pipeline:** `src/qrng_circuit.py` $\rightarrow$ `src/quantum_backend.py` $\rightarrow$ `src/stats_validator.py` $\rightarrow$ (`src/noise_simulator.py` $\rightarrow$ `src/post_processor.py`) $\rightarrow$ `src/random_utils.py` + `app.py`.
- **Interactive Dashboard Preview:** Embeds live screenshot of **1. Quantum Generator** (`results/charts/dashboard_sec1_generator.png`).
- **Repository Access & Execution:** Local folder `Quantum-QRNG/` (or uploaded repository URL), fresh `venv` setup, `streamlit run app.py`, `python -m experiments.run_experiments --seed 20261215`, `pytest -v`.

## Slide 5 — 5. Quantum Computing Concepts Used
- **|0⟩ State Preparation & Hadamard Gate:** $H|0\rangle = |+\rangle = \frac{1}{\sqrt{2}}(|0\rangle + |1\rangle)$, creating an $n$-qubit equal superposition $H^{\otimes n}|0\rangle^{\otimes n} = \frac{1}{\sqrt{2^n}}\sum_{x}|x\rangle$.
- **Born-Rule Z-Basis Measurement:** Collapses state onto $x$ with probability $|\alpha_x|^2 = 2^{-n}$ per shot.
- **Qiskit Little-Endian Convention:** Classical registers read `c[n-1]...c[0]`; normalized explicitly across shots and counts (`qiskit_little_endian` vs. `qubit_order`).
- **NISQ Noise & Decoherence:** Asymmetric readout assignment matrix $P(0 \mid 1) = 0.10$ and $T_1/T_2$ thermal relaxation (`thermal_relaxation_error`).
- **Visual Artifact:** Embeds actual 8-qubit circuit diagram (`results/charts/exp1_circuit_8q.png`).

## Slide 6 — 6. Tools and Technologies
- **Quantum Stack:** Qiskit `2.6.3` (`generate_preset_pass_manager`, `QuantumCircuit`), Qiskit Aer `0.18.4` (`AerSimulator`, `NoiseModel`, `ReadoutError`, `thermal_relaxation_error`). No legacy `execute` or `BasicAer`.
- **Statistics & Data:** NumPy `2.5.5`, SciPy `1.18.1` (`scipy.stats.chisquare`, `scipy.special`), Pandas `3.1.2`.
- **UI, Plotting & Verification:** Streamlit `1.68.0`, Plotly `7.2.0`, Matplotlib `3.11.2`, `pylatexenc 2.11`, Pytest `9.2.0`, `python-pptx 1.0.2`.
- **Simulator vs. Real QPU Comparison Table:** Explicitly contrasts local classical-PRNG Born sampling (`is_simulated=True`) against real hardware execution (`real_quantum_hardware_measurement`).

## Slide 7 — 7. Methodology / Implementation
- **Statistical Suite (`alpha = 0.05`):**
  - Bit distribution balance & Shannon entropy $H = -\sum p_i \log_2 p_i$ (max `1.0`).
  - Pearson Chi-Square goodness-of-fit (`[n/2, n/2]`).
  - Chronological Wald-Wolfowitz Runs test ($E[R]$, $\text{Var}(R)$, two-sided $Z$ p-value).
- **Post-Processing & Formatting:**
  - Non-overlapping Von Neumann extractor: `01 -> 0`, `10 -> 1`, discard `00`/`11`.
  - Bit-level rejection sampling for `[a, b]` using $k = (\text{span}-1).\text{bit\_length}()$ bits; rejects `candidate >= span` with zero modulo bias and raises `InsufficientBitsError` cleanly.
- **Visual Artifact:** Live dashboard screenshot of Statistical Analysis / Utilities (`results/charts/dashboard_sec2_statistics.png`).

## Slide 8 — 8. Code
- **Core Implementation Highlights (verified verbatim from `src/`):**
  - `build_qrng_circuit()` (`src/qrng_circuit.py`): Hadamard loop + `measure`.
  - `execute_qrng_circuit()` (`src/quantum_backend.py`): `generate_preset_pass_manager`, `simulator.run(..., memory=True)`, `result.get_memory(...)`.
  - `von_neumann_extract()` (`src/post_processor.py`): Non-overlapping pair loop.
  - `RandomBitstreamConsumer.next_int_detailed()` (`src/random_utils.py`): Power-of-two rejection loop without silent fallback.
- **Exact CLI & Repository Commands:** Fresh install, Streamlit run, reproducible batch experiments, and pytest verification (`61` tests).

## Slide 9 — 9. Results and Outputs (Part A: Ideal Simulator & Classical PRNG Baseline)
- **Experiment 1 (`AerSimulator`, `seed=20261215`):**
  - `1q x 2048` (`2,048` bits): `50.439%` zeros, $H=0.999944$, Chi-Sq `p=0.6908`, Runs `p=0.2518` (`5/5 PASS`).
  - `8q x 2048` (`16,384` bits): `49.872%` zeros, $H=0.999995$, Chi-Sq `p=0.7428`, Runs `p=0.8384` (`5/5 PASS`).
  - `8q x 8192` (`65,536` bits): `50.038%` zeros, $H=1.000000$, Chi-Sq `p=0.8451`, Runs `p=0.5790` (`5/5 PASS`).
- **Experiment 2 (`MT19937`, `seed=20261215`):** `16,384` (`5/5 PASS`) and `65,536` (`5/5 PASS`, `Chi-Sq p=0.3405`, `Runs p=0.8546`).
- **Charts:** `results/charts/exp1_ideal_shot_scaling.png`, `results/charts/bit_distribution_comparison.png`, `results/charts/statistical_tests_pvalues.png`.

## Slide 10 — 9. Results and Outputs (Part B: Noisy Readout, Von Neumann Extraction & Utilities)
- **Experiment 3 (Noisy `8q x 8192`, $P(0 \mid 1) = 10\%$):** Shifted to `55.069%` zeros (`44.931%` ones), $H=0.992573$, Chi-Sq `673.56` (`p=1.676e-148`, FAIL), yet Runs `p=0.2982` (`PASS`) — only `2/5` checks passed.
- **Experiment 4 (Von Neumann Extraction):** `32,768` pairs $\rightarrow$ `16,552` discarded $\rightarrow$ `16,216` bits (`24.7437%` efficiency); restored balance `50.179% / 49.821%`, $H=0.999991$, Chi-Sq `p=0.6488`, Runs `p=0.4519` (`5/5 PASS`).
- **Experiment 5 (`RandomBitstreamConsumer`):** `200` draws `[1,6]` (`mean=3.70`, `74` rejections), `100` draws `[-50,50]` (`mean=-6.15`, `22` rejections), `[42,42] -> 42` (`0` bits), hex tokens (`8/16/32` chars, `is_physically_quantum_secure=False`), and explicit `InsufficientBitsError` on `13,932` requested vs `13,868` remaining bits.
- **Charts:** `results/charts/exp4_ideal_noisy_von_neumann_audit.png`, `results/charts/exp5_utility_distributions.png`.

## Slide 11 — 9. Results and Outputs (Part C: Live Dashboard Verification Showcase)
- **Side-by-Side Live Streamlit Screenshots:** `results/charts/dashboard_sec3_noise_debias.png` (asymmetric readout bias recovery & pair distribution) and `results/charts/dashboard_sec4_utilities.png` (sequential bounded integers, hex tokens, and active provenance meter).

## Slide 12 — 10. Observations and Learnings
- Statistical suites are **necessary falsification checks, not randomness proofs**: `MT19937` passed `5/5`, and Frequency vs. Runs tests catch complementary failure modes (`"01" * 1024` fooled Chi-Square `p=1.0`, while `10%` static bias fooled Runs `p=0.2982`).
- Empirical ideal error scales with shot count (`0.439% -> 0.128% -> 0.038%` as $O(1/\sqrt{N})$).
- Debiasing extracts high symmetry (`0.179%` deviation) at a steep `75.26%` throughput penalty.
- Real finite-sample uniform draws exhibit expected sampling variance (`mean=-6.15` on $n=100$ draws in `[-50, 50]`), and rejection sampling discarded `376` extra bits (`16.0%` of consumed budget) to prevent modulo skew.

## Slide 13 — 11. Challenges and Limitations
- **Simulator Boundary:** `AerSimulator` runs are classically simulated Born sampling (`is_simulated=True`), not true physical entropy.
- **Von Neumann Fragility:** Removes static bias only for i.i.d. bits; correlated patterns (`"01" * 100`) collapse to `"0" * 100`, and time-varying drift is not repaired.
- **Finite Samples & Buffer Limits:** ~5% Type-I fluctuations occur at $\alpha=0.05$; non-power-of-two bounds consume extra bits; exhausted buffers halt cleanly with `InsufficientBitsError`.
- **Environment Constraints:** Python `3.13` Windows `pytest` requires `-p no:faulthandler` (`pytest.ini`) and isolated `stevedore` entry-point cache in restricted shells.

## Slide 14 — 12. Conclusion and Future Scope (+ AI Assistance Acknowledgement)
- **Conclusion:** Delivered a modular, tested (`61` pytest tests passing), documented, and reproducible QRNG simulation, statistical validation, noise/debiasing, and formatting suite with an interactive Streamlit dashboard.
- **Future Scope:** Connect `execute_qrng_circuit` backend hooks to IBM Quantum Runtime hardware (`real_quantum_hardware_measurement`), implement correlation-resilient extractors (Toeplitz / Trevisan), and integrate full NIST SP 800-22 test batteries.
- **AI Assistance Acknowledgement:** Antigravity / AI was used for development, debugging, and documentation assistance during this project. All architecture choices, quantum concepts, experiment executions, tests, and submission materials must be verified, understood, and owned by the student.
