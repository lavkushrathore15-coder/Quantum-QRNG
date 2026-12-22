# Final Internship Project Submission Checklist

Verify every technical requirement, evidence artifact, and documentation deliverable before submitting **True Quantum Random Number Generator (QRNG) & Statistical Tester** (Intermediate Level).

---

## 1. Core Code & Architecture
- [x] Folder structure matches specification (`app.py`, `main.py`, `requirements.txt`, `README.md`, `.gitignore`, `src/`, `experiments/`, `results/`, `tests/`, `docs/`).
- [x] Modern Qiskit SDK v2.x & Qiskit Aer (`generate_preset_pass_manager`, `AerSimulator.run(..., memory=True)`, `result.get_memory()`) with **zero** deprecated `execute` or `BasicAer` usage (verified by `tests/test_imports.py`).
- [x] Qiskit little-endian bit ordering (`c[n-1]...c[0]`) documented and normalized consistently across raw shots and counts (`src/quantum_backend.py`, `src/random_utils.py`).
- [x] Chronological sequences preserved directly from `get_memory()` and **never** reconstructed from histogram `counts`.
- [x] Classical `random` (`MT19937`) baseline explicitly labeled deterministic & non-cryptographic (`src/classical_rng.py`).
- [x] Statistical validation suite covers zero/one distribution, Shannon entropy, Pearson Chi-Square (`scipy.stats.chisquare`, $\alpha=0.05$), chronological Wald-Wolfowitz Runs test, and supplementary checks with explicit epistemic disclaimers (`src/stats_validator.py`).
- [x] Asymmetric readout error (default $P(0 \mid 1) = 10\%$) and optional $T_1/T_2$ thermal relaxation implemented via `NoiseModel` (`src/noise_simulator.py`), paired with non-overlapping Von Neumann extraction (`src/post_processor.py`) and documented i.i.d. limitations.
- [x] Downstream practical utilities (`RandomBitstreamConsumer`) implement power-of-two rejection sampling without modulo bias, provenance-tagged hex tokens, and explicit `InsufficientBitsError` without silent classical fallback (`src/random_utils.py`).

## 2. Dashboard, Tests & Genuine Experimental Evidence
- [x] Glossy dark-navy/teal Streamlit research dashboard (`app.py`, `.streamlit/config.toml`) covers Sections 1–5 with persistent state and JSON/CSV/TXT/PNG exports.
- [x] Automated test suite (`pytest -v`) passes across circuit construction, modern imports, classical baseline, deterministic `0101...` control, asymmetric readout & $T_1/T_2$ noise, Von Neumann pairs, rejection sampling, UI controls, and end-to-end smoke checks.
- [x] Genuine reproducible Experiments 1–5 executed (`python -m experiments.run_experiments --seed 20261215`) producing raw JSON/CSV streams (`results/raw/`), statistical audit reports (`results/reports/`), and comparison charts (`results/charts/`).
- [x] Scientific integrity verified: all simulator runs tagged `is_simulated=True` / `simulated_quantum_circuit_measurement`; no hardware results fabricated; no simulator outputs claimed as true physical quantum entropy.

## 3. Documentation & Presentation Deliverables
- [x] `README.md` with setup instructions (fresh virtual environment), CLI & Streamlit commands, architecture map, and AI assistance acknowledgement.
- [x] `docs/architecture.md` (quantum foundations, bit ordering, compatibility).
- [x] `docs/methodology.md` (mathematical formulations & end-to-end engineering design).
- [x] `docs/results_and_observations.md` (actual measured metrics, unexpected findings, reproducibility command).
- [x] `docs/limitations.md` (simulator vs QPU boundary, $p$-value semantics, Von Neumann constraints, environment notes).
- [x] `docs/presentation_outline.md` (exact 12-section academic slide blueprint).
- [x] `QRNG_Project_Presentation.pptx` (editable PowerPoint presentation covering Sections 1–12 with real circuit diagram, real dashboard screenshots, real experiment charts, real statistical tables, and code snippets).

## 4. AI Assistance Acknowledgement
> **AI Assistance Acknowledgement:** Antigravity / AI was used to assist with software modularization, boilerplate coding, debugging, test authoring, experiment automation, and documentation drafting for this project. In accordance with academic and internship submission standards, the submitting student is responsible for reviewing, verifying, understanding, executing, and taking full responsibility for the final code, experimental findings, and presentation content.

## 5. Student Pre-Submission Manual Checks
1. Open [`QRNG_Project_Presentation.pptx`](../QRNG_Project_Presentation.pptx) in Microsoft PowerPoint / LibreOffice Impress, insert your full name, internship ID, supervisor/institution details, and repository URL on Slide 1 / Slide 8, and review speaker flow.
2. Activate `.venv` in a clean terminal, run `pytest -v` and `streamlit run app.py`, and confirm interactive familiarity with every section (`1`–`5`) for your project viva/demo.
3. Verify the repository upload (GitHub / submission ZIP) includes `Quantum-QRNG/` with all `src/`, `experiments/`, `results/`, `tests/`, `docs/`, `README.md`, `requirements.txt`, and `QRNG_Project_Presentation.pptx` (excluding `.venv/` and `__pycache__/` per `.gitignore`).
