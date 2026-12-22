# Project Methodology & Technical Design

This document details the quantum computing principles, modern Qiskit SDK v2 architecture, statistical hypothesis testing methodology, quantum noise modeling, Von Neumann debiasing, and unbiased downstream formatting implemented in **True Quantum Random Number Generator (QRNG) & Statistical Tester**.

---

## 1. End-to-End Architecture & Data Flow

The codebase strictly separates responsibilities into modular layers under [`src/`](../src/):

```text
  Quantum Circuit        Backend Execution       Statistical Audit         Random Utilities
 (qrng_circuit.py) ───▶ (quantum_backend.py) ──▶ (stats_validator.py) ──▶  (random_utils.py)
                              │                                                   ▲
                              ▼ (optional noisy branch)                           │
                     (noise_simulator.py) ──▶ Von Neumann Extractor ──────────────┘
                                               (post_processor.py)
```

1. **Circuit Construction ([`src/qrng_circuit.py`](../src/qrng_circuit.py)):** Constructs reusable $1$-qubit and $n$-qubit (including $8$-qubit) Hadamard superposition circuits via `build_qrng_circuit()`.
2. **Backend Execution ([`src/quantum_backend.py`](../src/quantum_backend.py)):** Transpiles circuits with Qiskit v2 `generate_preset_pass_manager` and executes on `qiskit_aer.AerSimulator` with `memory=True`, extracting chronological shots directly via `result.get_memory()`.
3. **Classical Baseline ([`src/classical_rng.py`](../src/classical_rng.py)):** Generates matched-length bitstreams from Python's `random.Random` (`MT19937`) baseline, explicitly labeled deterministic and non-cryptographic.
4. **Statistical Auditing ([`src/stats_validator.py`](../src/stats_validator.py)):** Evaluates zero/one balance, Shannon entropy, min-entropy, Pearson Chi-Square goodness-of-fit, chronological Wald-Wolfowitz Runs, NIST Block Frequency, Lag-1 Autocorrelation, and 4-bit Symbol Chi-Square at configurable significance level $\alpha$ (default `0.05`).
5. **Noise Simulation ([`src/noise_simulator.py`](../src/noise_simulator.py)):** Applies configurable Qiskit Aer `NoiseModel` instances incorporating asymmetric readout error (default $P(0 \mid 1) = 0.10$), depolarizing gate errors, and $T_1 / T_2$ thermal relaxation noise.
6. **Debiasing Post-Processing ([`src/post_processor.py`](../src/post_processor.py)):** Runs non-overlapping Von Neumann pair extraction (`von_neumann_extract()`) on chronological bitstreams and records exact pair yield, discarded pairs, and extraction efficiency.
7. **Practical Formatting ([`src/random_utils.py`](../src/random_utils.py)):** `RandomBitstreamConsumer` draws sequentially from the prepared bitstream for rejection-sampled bounded integers `[a, b]` and provenance-tagged hexadecimal tokens, raising `InsufficientBitsError` without falling back to Python `random` upon exhaustion.

---

## 2. Quantum Computing Concepts Implemented

### 2.1 State Preparation, Hadamard Superposition & Born Measurement

Each qubit is allocated in the computational basis ground state $|0\rangle$. Applying the single-qubit Hadamard gate:

$$
H = \frac{1}{\sqrt{2}} \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}, \qquad H|0\rangle = |+\rangle = \frac{|0\rangle + |1\rangle}{\sqrt{2}}
$$

Across an $n$-qubit quantum register (`q[0] ... q[n-1]`), applying $H^{\otimes n}$ prepares an equal superposition over all $2^n$ computational basis states:

$$
H^{\otimes n} |0\rangle^{\otimes n} = \frac{1}{\sqrt{2^n}} \sum_{x \in \{0,1\}^n} |x\rangle
$$

Projective measurement in the computational ($Z$) basis collapses the state onto outcome $x \in \{0,1\}^n$ with theoretical Born probability:

$$
P(x) = \left| \frac{1}{\sqrt{2^n}} \right|^2 = \frac{1}{2^n}
$$

Under ideal dynamics, each shot produces $n$ independent, uniformly distributed random bits. An $n=8$-qubit circuit run for `2048` shots yields `16,384` bits; `8192` shots yields `65,536` bits.

### 2.2 Modern Qiskit v2 Execution & Bit Ordering

- **Deprecated API Avoidance:** All quantum execution uses Qiskit v2 primitives (`generate_preset_pass_manager` and `AerSimulator.run(..., memory=True)`), never legacy `qiskit.execute` or `BasicAer`. Verified via `tests/test_imports.py`.
- **Chronological Integrity (`get_memory()`):** Calling `result.get_memory(isa_circuit)` preserves shot order (`shot_0, shot_1, ..., shot_{S-1}`). Aggregated histograms (`counts`) discard temporal order and are **never** used to reconstruct bitstreams.
- **Bitstring Normalization:** Qiskit natively orders classical bits little-endian as `c[n-1] ... c[1] c[0]`. Both `raw_bitstrings` and `counts` keys pass through `normalize_qiskit_bitstring()` supporting `"qiskit_little_endian"` (default) and `"qubit_order"` (`c[0]...c[n-1]`).
- **Simulator vs. Real QPU Provenance:** Every execution attaches `is_simulated = True` and `entropy_source_type = "simulated_quantum_circuit_measurement"`. Local `AerSimulator` runs sample Born probabilities using classical PRNG state and must not be equated with physical QPU measurements (`"real_quantum_hardware_measurement"`).

---

## 3. Statistical Randomness Testing Methodology

Statistical testing evaluates whether an observed sequence displays detectable bias or structural anomalies relative to an ideal i.i.d. $\text{Bernoulli}(0.5)$ process at significance level $\alpha = 0.05$.

1. **Bit Distribution Balance (`analyze_bit_distribution`):** Computes $n_0$, $n_1$, percentages, signed deviation from `50.0%`, and absolute deviation $|p_1 - 50\%|$.
2. **Shannon Entropy (`compute_shannon_entropy`):**

$$
H(X) = -\sum_{i \in \{0,1\}} p_i \log_2(p_i) \quad \text{(bits/bit, maximum } 1.0 \text{)}
$$

   Zero-probability cases ($p_i = 0$) and empty inputs safely evaluate to `0.0` without domain errors.
3. **Pearson Chi-Square Goodness-of-Fit (`pearson_chi_square_test`):** Compares observed $[n_0, n_1]$ against expected $[N/2, N/2]$ using `scipy.stats.chisquare` ($\text{df} = 1$).
4. **Wald-Wolfowitz Runs Test (`wald_wolfowitz_runs_test`):** Counts contiguous maximal same-bit runs $R$ directly along the chronological bitstream:

$$
\mathbb{E}[R] = \frac{2 n_0 n_1}{N} + 1, \qquad
\mathrm{Var}(R) = \frac{2 n_0 n_1 (2 n_0 n_1 - N)}{N^2 (N - 1)}, \qquad
Z = \frac{R - \mathbb{E}[R]}{\sqrt{\mathrm{Var}(R)}}
$$

   Computes a two-sided asymptotic p-value $p = 2 \cdot \Phi(-|Z|) = 2 \cdot \mathrm{norm.sf}(|Z|)$. Constant (`all-0`, `all-1`) or length `< 2` sequences are flagged explicitly as degenerate edge cases with $p = 0.0$. As demonstrated by the unit-test alternating control `"010101..."`, frequency-only tests (`Chi-Square p = 1.0`) fail to detect deterministic alternation, whereas the Runs test rejects it decisively (`Z = 45.22`, `p ~ 0`).
5. **Supplementary Checks:** `evaluate_bitstream` additionally computes NIST Monobit Block Frequency (`128`-bit blocks), Lag-1 Autocorrelation, and 4-bit Symbol Chi-Square (`16` nibble states) and reports every test outcome individually alongside an explicit scientific disclaimer (`p > 0.05` is insufficient evidence to reject $H_0$, never proof of true randomness or security).

---

## 4. Quantum Noise Modeling & Von Neumann Debiasing

### 4.1 Asymmetric Readout & Thermal Noise ([`src/noise_simulator.py`](../src/noise_simulator.py))

On NISQ superconducting hardware, an excited qubit $|1\rangle$ can decay toward $|0\rangle$ during measurement, creating asymmetric readout assignment errors:

$$
M_{\text{readout}} = \begin{pmatrix} P(0 \mid 0) & P(1 \mid 0) \\ P(0 \mid 1) & P(1 \mid 1) \end{pmatrix}
= \begin{pmatrix} 1 - p_{10} & p_{10} \\ p_{01} & 1 - p_{01} \end{pmatrix}
$$

Under the default experimental noise profile ($p_{01} = 0.10$, $p_{10} = 0.0$), the expected fraction of zeros rises from `50%` to $0.5 + 0.5 \times 0.10 = 55.0\%$ (`-5.0%` shift in ones). The module also supports single-qubit depolarizing gate errors (`depolarizing_error`) and amplitude/phase damping (`thermal_relaxation_error` enforcing $T_2 \le 2T_1$).

### 4.2 Von Neumann Debiasing ([`src/post_processor.py`](../src/post_processor.py))

`von_neumann_extract()` inspects consecutive non-overlapping pairs $(b_{2i}, b_{2i+1})$:

| Input Pair | Action | Probability (if i.i.d. $P(1)=p$) |
| --- | --- | --- |
| `00` | Discard | $(1 - p)^2$ |
| `01` | Emit `0` | $(1 - p)p$ |
| `10` | Emit `1` | $p(1 - p)$ |
| `11` | Discard | $p^2$ |

Because $P(01) = P(10) = p(1 - p)$ regardless of static $p \in (0, 1)$, emitted bits are theoretically unbiased (`50/50`) under the i.i.d. stationary-bias assumption, at a cost of expected efficiency $\eta = p(1 - p) \le 25\%$ (dropping further as $p$ moves away from $0.5$). Any trailing unpaired bit is left unexamined, and the returned `PostProcessingResult` reports `pairs_examined`, `pairs_discarded`, `output_bits`, `extraction_efficiency`, and `pair_acceptance_rate`.

---

## 5. Practical Utilities: Rejection Sampling & Provenance

In [`src/random_utils.py`](../src/random_utils.py), `RandomBitstreamConsumer` converts processed bits into application values via two strictly validated operations:

- **Bounded Integers `[a, b]` without Modulo Bias:** Rather than computing `raw_int % span` (which over-weights remainder values `[0, (2^k mod span) - 1]` whenever $\text{span} = b - a + 1$ is not a power of two), `next_int_detailed()` draws $k = \lceil \log_2(\text{span}) \rceil = (\text{span} - 1).\text{bit\_length}()$ bits per candidate and **rejects and discards** any candidate $\ge \text{span}$, drawing fresh $k$-bit chunks until an unbiased sample falls in `[0, span - 1]`. When $a = b$, `0` bits are consumed.
- **Hexadecimal Tokens (`next_hex_token`):** Reads `4 * token_length` bits cleanly in nibble chunks and attaches `source_kind` (`simulator` vs. `real_qpu`), `is_simulated`, `was_debiased`, and `is_physically_quantum_secure` (`False` for all simulator runs).
- **Explicit Exhaustion Handling:** Running out of bits immediately raises `InsufficientBitsError` with exact counts (`bits_required`, `bits_remaining`), with **zero** silent fallback to `random` or OS RNGs.
