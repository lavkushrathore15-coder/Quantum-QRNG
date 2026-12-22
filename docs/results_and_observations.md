# Experimental Validation Results & Observations

This report documents **actual measured outputs** executed on the `Quantum-QRNG` codebase (`seed=20261215`, significance level $\alpha = 0.05$). No external handbook reference benchmarks are presented as measurements from this software.

---

## Reproducibility Command (Fresh Installation)

From a fresh virtual environment after installing `requirements.txt`:

```powershell
cd Quantum-QRNG
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

# Run the complete reproducible validation suite (Experiments 1-5)
python -m experiments.run_experiments --seed 20261215

# Run the full unit, UI, and end-to-end smoke test suite
pytest -v
```

- **Master validation manifest:** `results/reports/full_validation_summary.json`
- **Recorded Runtime Environment (`2026-12-15T10:05:47Z` – `10:05:56Z`):**
  - Python `3.13.5` on `Windows-11-10.0.26300-SP0`
  - `qiskit` `2.6.3`, `qiskit-aer` `0.18.4` (`aer_simulator`)
  - `numpy` `2.5.5`, `scipy` `1.18.1`, `pandas` `3.1.2`
  - `matplotlib` `3.11.2`, `plotly` `7.2.0`, `streamlit` `1.68.0`

> **Scientific Provenance Note:** All quantum runs here come from `qiskit_aer.AerSimulator` (`random_source = "simulated_quantum_circuit_measurement"`, `is_simulated = True`), which samples Born-rule probabilities using classical pseudo-random sampling rather than physical quantum hardware entropy.

---

## Experiment 1 — Ideal Quantum Simulator (Multiple Shot Counts)

- **Configuration:** Hadamard superposition circuits (`1` qubit $\times$ `2048` shots; `8` qubits $\times$ `2048` shots; `8` qubits $\times$ `8192` shots), `noise_profile = "ideal"`, `seed_simulator = 20261215`, `alpha = 0.05`.
- **Saved Artifacts:**
  - Circuit diagrams: `results/charts/exp1_circuit_1q.png`, `results/charts/exp1_circuit_8q.png`
  - Chart: `results/charts/exp1_ideal_shot_scaling.png`
  - Raw JSON & chronological shot CSVs: `results/raw/exp1_ideal_1q_2048shots.{json,_shots.csv}`, `results/raw/exp1_ideal_8q_2048shots.{json,_shots.csv}`, `results/raw/exp1_ideal_8q_8192shots.{json,_shots.csv}`
  - Audit report: `results/reports/exp1_ideal_quantum_audit.json`

| Run | Bits | 0s (%) | 1s (%) | \|Diff from 50%\| | Shannon $H$ | Chi-Square ($\chi^2$, $p$) | Wald-Wolfowitz Runs (Obs / Exp, $Z$, $p$) | Checks Passed |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `1q x 2048` | 2048 | 50.439% | 49.561% | 0.439% | 0.999944 | `0.1582`, `p=0.6908` | `999 / 1024.9`, `Z=-1.1459`, `p=0.2518` | `5 / 5` |
| `8q x 2048` | 16384 | 49.872% | 50.128% | 0.128% | 0.999995 | `0.1077`, `p=0.7428` | `8206 / 8192.9`, `Z=0.2040`, `p=0.8384` | `5 / 5` |
| `8q x 8192` | 65536 | 50.038% | 49.962% | 0.038% | 1.000000 (`0.99999958`) | `0.0381`, `p=0.8451` | `32840 / 32769.0`, `Z=0.5548`, `p=0.5790` | `5 / 5` |

**Observation:** Increasing total bits from `2,048` to `16,384` to `65,536` narrowed absolute deviation from 50/50 monotonically (`0.439% -> 0.128% -> 0.038%`), consistent with $O(1/\sqrt{N})$ sampling convergence.

---

## Experiment 2 — Matched-Length Classical PRNG Baseline (`MT19937`)

- **Configuration:** Python stdlib `random.Random(seed=20261215)` (`MT19937`), matched bit counts `16,384` and `65,536`, `is_cryptographic = False`, `alpha = 0.05`.
- **Saved Artifacts:**
  - Raw JSON & CSVs: `results/raw/exp2_classical_mt19937_low_16384bits.{json,_bytes.csv}`, `results/raw/exp2_classical_mt19937_high_65536bits.{json,_bytes.csv}`
  - Audit report: `results/reports/exp2_classical_vs_ideal_audit.json`
  - Charts: `results/charts/bit_distribution_comparison.png`, `results/charts/statistical_tests_pvalues.png`, `results/charts/entropy_and_runs_comparison.png`

| Source | Bits | 0s (%) | 1s (%) | Shannon $H$ | Chi-Square ($\chi^2$, $p$) | Wald-Wolfowitz Runs (Obs / Exp, $Z$, $p$) | Checks Passed |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Classical `MT19937` | 16384 | 49.731% | 50.269% | 0.999979 | `0.4727`, `p=0.4918` | `8253 / 8192.8`, `Z=0.9412`, `p=0.3466` | `5 / 5` |
| Classical `MT19937` | 65536 | 49.814% | 50.186% | 0.999990 | `0.9084`, `p=0.3405` | `32792 / 32768.5`, `Z=0.1832`, `p=0.8546` | `5 / 5` |

**Observation:** Both deterministic `MT19937` runs scored `5/5` (`p > 0.05` across Chi-Square, Wald-Wolfowitz Runs, Lag-1 Autocorrelation, NIST Block Frequency, and 4-bit Symbol Chi-Square), demonstrating directly that statistical quality tests cannot distinguish a predictable deterministic PRNG from a uniform quantum simulation.

---

## Experiment 3 — Noisy Simulator (10% Asymmetric Readout Error)

- **Configuration:** `8` qubits $\times$ `8192` shots (`65,536` bits), `P(read 0 | |1>) = 0.10`, `P(read 1 | |0>) = 0.0`, `seed_simulator = 20261215`.
- **Saved Artifacts:**
  - Raw JSON & shot CSV: `results/raw/exp3_noisy_8q_8192shots_p01_10pct.{json,_shots.csv}`
  - Audit report: `results/reports/exp3_noisy_simulator_audit.json`
  - Chart: `results/charts/exp3_noisy_bias_impact.png`
- **Measured Results:**
  - **Observed bias:** `36,090` zeros (`55.069%`) vs `29,446` ones (`44.931%`), a `+5.069%` shift above `50%` (matching the theoretical `+5.000%` shift for $0.5 \times 0.10$ asymmetric readout decay).
  - **Shannon entropy:** dropped from `1.000000` to `0.992573` bits/bit (min-entropy dropped to `0.860688`).
  - **Statistical audit (`2/5` passed):**
    - Pearson Chi-Square: `673.5647`, `p = 1.676e-148` (**REJECTED** $H_0$)
    - NIST Block Frequency: `1175.9375`, `p = 3.586e-54` (**REJECTED** $H_0$)
    - 4-bit Symbol Chi-Square: `690.8281`, `p = 1.674e-137` (**REJECTED** $H_0$)
    - **Wald-Wolfowitz Runs:** `32,564 / 32,432.2`, `Z = 1.0402`, **`p = 0.2982` (`PASS`)**
    - **Lag-1 Autocorrelation:** `-0.0041`, **`p = 0.2964` (`PASS`)**

---

## Experiment 4 — Post-Processing (Von Neumann Extraction on Noisy Output)

- **Configuration:** Non-overlapping pair extractor (`01 -> 0`, `10 -> 1`, discard `00`/`11`) applied to Experiment 3's `65,536`-bit noisy stream.
- **Saved Artifacts:**
  - Raw JSON & byte CSV: `results/raw/exp4_von_neumann_extracted.{json,_bytes.csv}`
  - Audit report: `results/reports/exp4_post_processing_audit.json`
  - Charts: `results/charts/exp4_ideal_noisy_von_neumann_dist.png`, `results/charts/exp4_ideal_noisy_von_neumann_audit.png`
- **Measured Extraction Yield:**
  - Pairs examined: `32,768` (`00`: `9,937`, `01`: `8,137`, `10`: `8,079`, `11`: `6,615`)
  - Discarded pairs: `16,552`
  - Output bits: `16,216`
  - Extraction efficiency (`output_bits / input_bits`): `24.7437%` (pair acceptance rate `49.4873%`)
- **Measured Post-Extraction Audit (`5/5` passed):**
  - Bit distribution: `8,137` zeros (`50.179%`) / `8,079` ones (`49.821%`), `|diff from 50%| = 0.179%`
  - Shannon entropy: `0.999991` bits/bit
  - Pearson Chi-Square: `0.2074`, `p = 0.6488` (`PASS`)
  - Wald-Wolfowitz Runs: `8,061 / 8,108.9`, `Z = -0.7523`, `p = 0.4519` (`PASS`)
  - NIST Block Frequency: `148.0`, `p = 0.0879` (`PASS`)

---

## Experiment 5 — Practical Random Utilities Validation

- **Configuration:** Sequential `RandomBitstreamConsumer` consuming Experiment 4's `16,216` debiased bits (`source_type="simulator"`, `was_debiased=True`).
- **Saved Artifacts:**
  - CSVs: `results/raw/exp5_utility_integers.csv`, `results/raw/exp5_utility_tokens.csv`
  - Report: `results/reports/exp5_utilities_validation.json`
  - Chart: `results/charts/exp5_utility_distributions.png`
- **Measured Outputs:**
  - `[1, 6]` (200 draws): range `[1, 6]`, empirical mean `3.70`, `74` out-of-range candidates rejected via rejection sampling (no modulo mapping).
  - `[-50, 50]` (100 draws): observed range `[-50, 49]`, empirical mean `-6.15`, `22` rejected candidates.
  - `[42, 42]` (1 draw): value `42`, `0` bits consumed.
  - Hex tokens (`8`, `16`, `32` chars, 3 each): e.g. `9823f37c`, `59d91d275c03582b`, `9b2689396b9eff542e484d7f169f52a1` — all marked `is_simulated=True` and `is_physically_quantum_secure=False`.
  - Total bits consumed: `2,348` (`376` rejected bits across `96` rejected candidates); `13,868` bits remaining.
  - **Insufficient-bit test:** Requesting a `3,483`-char hex token (`13,932` bits required vs `13,868` remaining) cleanly raised `InsufficientBitsError` with zero classical fallback.

---

## Unexpected or Counter-Intuitive Results Observed

1. **Noisy Biased Stream Passed Runs & Autocorrelation Tests (Exp 3):** Even with a `+5.069%` static bias (`p = 1.676e-148` on Chi-Square), Wald-Wolfowitz Runs (`p = 0.2982`) and Lag-1 Autocorrelation (`p = 0.2964`) passed. Because Wald-Wolfowitz conditions on the observed `(n0, n1)` totals and tests only bit *ordering*, stationary independent asymmetric errors pass ordering tests while failing frequency tests—the exact dual of our earlier `010101...` control, which passed Chi-Square (`p = 1.0`) while failing Runs (`Z = 45.22`).
2. **Finite-Sample Skew in Bounded Integers (Exp 5):** Across `100` rejection-sampled draws in `[-50, 50]`, the observed mean was `-6.15` (and `+50` did not appear in 100 draws) rather than `0.0`, while `200` draws in `[1, 6]` had empirical counts `[24, 28, 43, 30, 39, 36]` (`mean = 3.70`). For $n=100$ uniform draws on $[-50, 50]$ ($\sigma \approx 29.16$, $\text{SE} \approx 2.92$), a `-2.11\sigma` sample mean is a genuine finite-sample fluctuation rather than a bug—and rejection sampling consumed `376` extra discarded bits (`16.0%` of total consumed bits) to remain unbiased.
3. **Unseeded Type-I Fluctuations & Near-Threshold Variance:** During unseeded comparison runs earlier in the project, a `16,384`-bit `random` (MT19937) draw produced `p = 0.0475` on Runs and a `2,048`-bit `1q` simulator draw produced `p = 0.0491` on 4-bit Symbol Chi-Square; similarly, Experiment 4's extracted `16,216` bits had NIST Block Frequency `p = 0.0879`. At $\alpha = 0.05$, approximately 5% of independent test realizations on genuinely uniform data are expected to fall below $0.05$.
4. **Heavy Throughput Penalty & Non-i.i.d. Fragility of Von Neumann:** Removing a 10% readout decay cost `75.26%` of raw throughput (`65,536 -> 16,216` bits), and unit testing confirmed that correlated balanced inputs such as `"01" * 100` collapse completely into `"0" * 100` under pair extraction.
