# Known Challenges & Scientific Limitations

This document records the theoretical, statistical, hardware-simulation, and engineering limitations identified during development and experimental validation of the **Quantum-QRNG** project.

---

## 1. Local Simulator Entropy vs. True Physical Quantum Entropy

- **Critical Limitation:** All quantum circuits in this project were executed locally on `qiskit_aer.AerSimulator` (`qiskit 2.6.3`, `qiskit-aer 0.18.4`).
- **How Simulation Differs from a Real QPU:** A classical simulator computes statevector/density-matrix amplitudes mathematically and samples Born-rule measurement outcomes using classical pseudo-random number algorithms. Consequently, `AerSimulator` bitstreams do **not** contain physical quantum vacuum/shot-noise entropy and must **never** be claimed as true quantum entropy or cryptographically secure physical keys.
- **Code Provenance:** Every `QRNGExecutionResult` and `HexTokenResult` marks `is_simulated = True`, `entropy_source_type = "simulated_quantum_circuit_measurement"`, and `is_physically_quantum_secure = False`. Obtaining genuine quantum hardware entropy requires executing the unchanged circuit on physical QPU hardware (e.g., via IBM Quantum Runtime) and tagging outputs with `real_quantum_hardware_measurement`.

---

## 2. Scope & Epistemic Limits of Statistical Randomness Tests

- **Null Hypothesis Semantics:** Passing Pearson Chi-Square, Wald-Wolfowitz Runs, NIST Block Frequency, Autocorrelation, or 4-bit Symbol Chi-Square with $p > \alpha = 0.05$ indicates only **insufficient statistical evidence to reject $H_0$** on that finite sample. Passing tests **never proves** true physical randomness, unpredictability, or cryptographic strength.
- **Classical PRNG Indistinguishability (Experiment 2):** Deterministic Python `random` (`MT19937`) bitstreams seeded with `seed=20261215` scored `5/5` (`p > 0.05`) at both `16,384` and `65,536` bits, visually demonstrating why statistical suites alone cannot distinguish an insecure, reconstructible Mersenne Twister generator from uniform Born sampling.
- **Individual Test Blind Spots:**
  - *Frequency tests miss ordering defects:* A deterministic `"01" * 1024` sequence achieves `50/50` balance (`Chi-Square p = 1.0`, `H = 1.0`), yet fails Wald-Wolfowitz Runs (`Z = 45.22`).
  - *Ordering tests miss static bias:* In Experiment 3 (`10%` readout bias, `55.069%` zeros), Chi-Square rejected uniformity decisively (`p = 1.676e-148`), while Wald-Wolfowitz Runs (`p = 0.2982`) and Lag-1 Autocorrelation (`p = 0.2964`) still passed because the Runs test conditions on observed $(n_0, n_1)$ totals.
- **Expected False Positives ($\alpha = 0.05$):** At significance threshold `0.05`, roughly `5%` of independent test evaluations on genuinely uniform bitstreams will produce $p \le 0.05$ by Type-I fluctuation alone (observed earlier on an unseeded `16,384`-bit `MT19937` Runs check at `p = 0.0475` and a `2,048`-bit `1q` simulator 4-bit symbol check at `p = 0.0491`).

---

## 3. Limitations of Von Neumann Debiasing & Noise Modeling

- **Strict i.i.d. Stationary-Bias Assumption:** John von Neumann's pair extractor (`01 -> 0`, `10 -> 1`, discard `00`/`11`) removes static bias **only** when consecutive input bits are statistically independent and share a stationary bias probability $p$.
- **Vulnerability to Correlations & Drift:** If two consecutive bits are correlated or error rates drift over shots (e.g., thermal heating, crosstalk across adjacent qubits, or alternating `"0101..."` patterns), $P(01) \neq P(10)$ and Von Neumann extraction **fails** to restore uniformity—in unit tests, feeding `"01" * 100` produced `"0" * 100` (`100%` zeros, `H = 0.0`). Stronger extractors (e.g., Toeplitz hashing or Trevisan/SHA conditioning seeded by min-entropy estimates) are needed on real NISQ hardware when temporal/spatial correlations are present.
- **Severe Bit-Rate Compression (~75%+ Loss):** Removing `10%` asymmetric readout bias in Experiment 4 consumed `65,536` raw noisy bits (`32,768` pairs) to yield `16,216` output bits — an extraction efficiency of `24.7437%` (`75.26%` throughput loss). Furthermore, finite extracted samples are not mathematically guaranteed to pass every empirical hypothesis test.
- **Simplified Noise Models:** Our local `NoiseModel` captures parameterized per-qubit asymmetric readout assignment matrices, single-qubit depolarizing errors, and $T_1/T_2$ thermal relaxation, omitting real hardware effects such as multi-qubit readout crosstalk, cosmic-ray/burst errors, and non-Markovian calibration drift.

---

## 4. Downstream Consumption & Engineering Constraints

- **Finite Buffer Exhaustion & Rejection Overhead:** Rejection sampling eliminates modulo bias completely (`RandomBitstreamConsumer`), but ranges whose span $b - a + 1$ just exceeds a power of two reject nearly `50%` of candidate draws in the worst case (`200` `[1, 6]` draws + `100` `[-50, 50]` draws rejected `376` extra bits out of `2,348` consumed). Requests exceeding the remaining buffer intentionally raise `InsufficientBitsError` rather than falling back silently to Python `random`.
- **Single-Host Simulation Scale:** Simulating larger qubit registers (`n >= 15..20+`) with statevector/density-matrix noise scales exponentially in memory (`O(2^n)` or `O(4^n)`), whereas our QRNG only requires single-qubit separable circuits ($H^{\otimes n}$ has no entanglement, so `n=8` executes in milliseconds).
- **Windows Test / Package Environment Notes:** Under Windows Python `3.13.5`, `pytest` requires disabling `faulthandler` (`pytest.ini`: `addopts = -p no:faulthandler`) to avoid a `qiskit_aer` C-extension initialization conflict (`0xc0000008`), and restricted-permission shells require redirecting `stevedore` entry-point temp caches (`tests/conftest.py` / `QRNG_TEMP_STEVEDORE=1`).
