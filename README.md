# True Quantum Random Number Generator (QRNG) & Statistical Tester

An intermediate-level quantum computing project implementing a modular Quantum Random Number Generator (QRNG) using **Qiskit SDK v2.x** and **Qiskit Aer (`AerSimulator`)**, paired with a scientific **Streamlit** research dashboard, classical PRNG baselines, statistical randomness auditing, quantum noise simulation, Von Neumann debiasing, and unbiased downstream random utilities.

> **Important Scientific Note — Simulator vs. Real QPU Entropy**
>
> All results produced locally via `qiskit_aer.AerSimulator` represent **simulated quantum-circuit measurements**. Local simulators sample theoretical Born-rule probabilities using classical pseudo-random number algorithms inside `AerSimulator`, and therefore do **not** generate true physical quantum entropy. True physical quantum entropy requires executing the circuit on actual quantum hardware (QPU). Every execution result in this project explicitly labels `is_simulated=True` and `entropy_source_type="simulated_quantum_circuit_measurement"` to distinguish simulator outputs from real-QPU runs (`"real_quantum_hardware_measurement"`).

---

## Project Objectives

1. Construct reusable 1-qubit and $n$-qubit (including 8-qubit) Hadamard superposition QRNG circuits in modern Qiskit v2.x.
2. Execute circuits on `AerSimulator` using `generate_preset_pass_manager` and per-shot chronological memory extraction (`memory=True`, `get_memory()`), never reconstructing time-ordered bitstreams from aggregated counts.
3. Document and normalize Qiskit's little-endian bitstring representation (`c[n-1]...c[0]`) consistently across raw shots, flattened bitstreams, and measurement counts.
4. Benchmark ideal simulated quantum outputs against Python's `random` PRNG baseline (`MT19937`, explicitly labeled non-cryptographic) using zero/one proportions, Shannon entropy, Pearson Chi-Square, and chronological Wald-Wolfowitz Runs tests.
5. Simulate realistic NISQ asymmetric readout errors (default $P(0 \mid 1) = 10\%$) and optional $T_1/T_2$ thermal relaxation, then evaluate non-overlapping Von Neumann pair debiasing alongside its i.i.d. limitations.
6. Provide rejection-sampled bounded integer generation (`[a, b]`, without modulo bias) and provenance-labeled hexadecimal token formatting with explicit bit-shortage reporting.

---

## Dashboard Sections (`app.py`)

- **1. Quantum Generator:** Select qubits and shots, run ideal `AerSimulator`, inspect circuit diagrams, chronological `get_memory()` shot samples, counts, histograms, and export raw/chart artifacts.
- **2. Statistical Analysis:** Generate a Python `random` baseline, compare against the quantum simulator across 0/1 percentages, Shannon entropy, Chi-Square, and Wald-Wolfowitz Runs with transparent PASS/FAIL interpretations at configurable significance level $\alpha$.
- **3. Noise & Debiasing Lab:** Configure asymmetric readout bias and optional $T_1/T_2$ thermal relaxation, run noisy simulation, apply non-overlapping Von Neumann extraction, inspect pair yield/efficiency, and compare raw vs. extracted statistics.
- **4. Random Utilities:** Consume active raw or debiased bitstreams sequentially to produce rejection-sampled bounded integers and provenance-tagged hex tokens, explicitly reporting shortages via `InsufficientBitsError`.
- **5. About & Methodology:** Summarizes objectives, quantum/statistical principles, tooling versions, and scientific limitations.

---

## Architecture & Directory Structure

```text
Quantum-QRNG/
├── .streamlit/
│   └── config.toml                        # Dark navy/teal Streamlit theme
├── app.py                                 # Interactive Streamlit research dashboard
├── main.py                                # CLI entrypoint (--check, --demo-utils, QRNG runs)
├── requirements.txt                       # Python 3.10+ compatible dependencies
├── README.md
├── .gitignore
├── QRNG_Project_Presentation.pptx         # Editable 12-section academic slide deck
├── src/
│   ├── __init__.py
│   ├── qrng_circuit.py                    # Hadamard QRNG QuantumCircuit builder & diagram export
│   ├── quantum_backend.py                 # Modern AerSimulator execution & chronological memory
│   ├── classical_rng.py                   # Python random (MT19937), PCG64, secrets, weak LCG
│   ├── stats_validator.py                 # Bit balance, Shannon entropy, Chi-Square, Wald-Wolfowitz Runs
│   ├── noise_simulator.py                 # Qiskit Aer NoiseModel (asymmetric readout, T1/T2)
│   ├── post_processor.py                  # Von Neumann pair extractor, XOR folding, SHA-256
│   └── random_utils.py                    # RandomBitstreamConsumer (rejection sampling & hex tokens)
├── experiments/
│   ├── experiment_config.py               # Experiment specs & directory paths
│   └── run_experiments.py                 # Batch runner saving raw outputs, reports, and charts
├── results/
│   ├── raw/                               # Genuine raw simulation & classical JSON/CSV outputs
│   ├── reports/                           # JSON & Markdown statistical audit reports
│   └── charts/                            # Experiment charts & live Streamlit UI captures
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_imports.py                    # Import checks & deprecated Qiskit API guard
│   ├── test_qrng.py                       # Circuit, AerSimulator, bit-order & persistence tests
│   ├── test_classical_and_stats.py        # Classical baseline, stats & 010101... control tests
│   ├── test_noise_and_postprocessing.py   # Asymmetric readout, T1/T2 & Von Neumann tests
│   ├── test_random_utils.py               # Rejection sampling, hex tokens & shortage tests
│   ├── test_app_ui.py                     # Automated Streamlit UI interaction & error-path tests
│   └── test_end_to_end_validation.py      # Full-pipeline reproducible smoke tests
└── docs/
    ├── architecture.md                    # Quantum foundations, bit ordering & compatibility notes
    ├── methodology.md                     # End-to-end algorithms, formulas & Qiskit v2 design
    ├── results_and_observations.md        # Recorded experimental findings & unexpected behaviors
    ├── limitations.md                     # Simulator vs QPU boundary & statistical/extractor limits
    ├── presentation_outline.md            # 12-section internship presentation slide outline
    └── submission_checklist.md            # Pre-submission verification checklist
```

---

## Setup Instructions (Fresh Virtual Environment)

Requires **Python 3.10+** (verified on **Python 3.13.5**; see [docs/architecture.md](docs/architecture.md) for package compatibility details).

### Windows (PowerShell)

```powershell
cd Quantum-QRNG
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
cd Quantum-QRNG
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Execution Instructions

### 1. Launch the Streamlit Research Dashboard

```powershell
streamlit run app.py
```

### 2. Environment & Import Check

```powershell
python main.py --check
```

### 3. CLI QRNG & Practical Utilities Demo

```powershell
# Run 8-qubit QRNG simulation (2048 shots -> 16,384 bits)
python main.py --qubits 8 --shots 2048

# Run separated pipeline: quantum generation -> Von Neumann debiasing -> formatting
python main.py --demo-utils --debias --qubits 8 --shots 256
```

### 4. Run Full Reproducible Experimental Validation (Experiments 1–5)

Generates raw JSON/CSV artifacts (`results/raw/`), audit reports (`results/reports/`), and PNG charts (`results/charts/`) from a fresh install:

```powershell
python -m experiments.run_experiments --seed 20261215
```

See [docs/results_and_observations.md](docs/results_and_observations.md) for recorded findings and methodology observations.

### 5. Run Automated Test Suite

```powershell
pytest -v
```

*(Note: Running inside a restricted sandbox terminal requires `pytest -v` with `QRNG_TEMP_STEVEDORE=1` or using the pre-configured [`pytest.ini`](pytest.ini) / [`tests/conftest.py`](tests/conftest.py) temp entry-point isolation.)*

---

## Documentation & Internship Submission Deliverables

- **Methodology & Design:** [docs/methodology.md](docs/methodology.md)
- **Experimental Findings & Observations:** [docs/results_and_observations.md](docs/results_and_observations.md)
- **Challenges & Limitations:** [docs/limitations.md](docs/limitations.md)
- **Quantum Architecture & Compatibility:** [docs/architecture.md](docs/architecture.md)
- **Presentation Outline (12 Required Sections):** [docs/presentation_outline.md](docs/presentation_outline.md)
- **Editable Slide Deck:** [`QRNG_Project_Presentation.pptx`](QRNG_Project_Presentation.pptx)
- **Final Submission Checklist:** [docs/submission_checklist.md](docs/submission_checklist.md)

---

## AI Assistance Acknowledgement

> **Disclosure:** Antigravity / AI was used for software development assistance, modular refactoring, test authoring, experiment automation, and documentation formatting during this project. In keeping with internship academic integrity guidelines, the student must review, understand, verify locally (by executing tests, experiments, and the dashboard), and take full personal responsibility for the submitted implementation and conclusions.
