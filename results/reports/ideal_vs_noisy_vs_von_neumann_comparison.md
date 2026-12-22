# Ideal Simulator vs. Noisy Simulator (10% Readout Bias) vs. Von Neumann Extraction

Generated (UTC): `2026-12-15T06:58:23.339624+00:00`  
Significance level: `alpha = 0.05`

## Scientific & Statistical Disclaimers

- **Simulator Provenance:** Simulated quantum-circuit measurements executed on local Qiskit AerSimulator. Local simulation samples theoretical Born probabilities using classical PRNG algorithms and does NOT provide true physical quantum entropy. True physical quantum entropy requires real QPU hardware measurements (entropy_source_type='real_quantum_hardware_measurement').
- **Statistical Interpretation:** A p-value > 0.05 indicates insufficient statistical evidence to reject the test's null hypothesis; it does NOT prove true physical randomness or cryptographic security. Deterministic classical PRNGs (such as Python's MT19937) routinely pass these statistical tests despite being predictable.
- **Von Neumann Limitations:** Von Neumann extraction removes static bias only under the assumption of independent input bits with a stationary (stable) bias p. It does NOT repair arbitrary bit-to-bit correlations or time-varying drift/errors, and finite extracted samples are not guaranteed to pass every statistical test.

## Von Neumann Extractor Yield Summary

- **Input bits:** 16384
- **Pairs examined:** 8192
- **Pairs discarded (00 / 11):** 4183
- **Output bits (01 -> 0, 10 -> 1):** 4009
- **Extraction efficiency (`output_bits / input_bits`):** 24.4690%
- **Pair acceptance rate (`output_bits / pairs_examined`):** 48.9380%
- **Important Limitations:** Von Neumann extraction removes static bias only under the assumption of independent input bits with a stationary (stable) bias p. It does NOT repair arbitrary bit-to-bit correlations or time-varying drift/errors, and finite extracted samples are not guaranteed to pass every statistical test.

## Summary Table

| Source | Bits | 0s (%) | 1s (%) | \|Diff from 50%\| | Shannon H (bits/bit) | Chi-Square Stat | Chi-Square p-value | Runs Obs / Exp | Runs Z | Runs p-value |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Ideal Simulator (8q, 2048 shots) | 16384 | 49.762% | 50.238% | 0.238% | 0.999984 | 0.3713 | 0.5423 | 8089 / 8192.8 | -1.6222 | 0.1048 |
| Noisy Simulator (P(0|1)=10%) | 16384 | 54.718% | 45.282% | 4.718% | 0.993568 | 145.8811 | 1.378e-33 | 8010 / 8120.1 | -1.7352 | 0.08271 |
| Von Neumann (4009 bits) | 4009 | 50.461% | 49.539% | 0.461% | 0.999939 | 0.3415 | 0.559 | 2019 / 2005.3 | 0.4319 | 0.6658 |

## Detailed Per-Source Audit

### Ideal Simulator (8q, 2048 shots)
- **Classification:** Simulated Quantum-Circuit Measurements (Qiskit AerSimulator) — Not True Physical Quantum Entropy
- **Bit Distribution:** 8153 zeros (49.762%), 8231 ones (50.238%), deviation from 50/50 = 0.238%
- **Shannon Entropy:** 0.999984 bits/bit (max 1.0)
- **Overall Audit:** All 5 statistical tests had p-value > 0.05. Insufficient evidence to reject uniformity/independence null hypotheses (does not prove true randomness or cryptographic security).
  - **Pearson Chi-Square (0/1 Balance)**: `PASS (p > 0.05)` | stat=`0.3713`, p-value=`0.542276` — p-value (0.5423) > 0.05: insufficient statistical evidence to reject H0 of equal 0/1 frequencies (not proof of true randomness or security).
  - **Wald-Wolfowitz Runs Test**: `PASS (p > 0.05)` | stat=`-1.6222`, p-value=`0.104764` — p-value (0.1048) > 0.05: insufficient statistical evidence to reject H0 of independent bit ordering (not proof of true randomness or security).
  - **Autocorrelation (lag=1)**: `PASS (p > 0.05)` | stat=`0.0126`, p-value=`0.106431` — p-value (0.1064) > 0.05: insufficient evidence of lag-1 serial correlation.
  - **NIST Block Frequency**: `PASS (p > 0.05)` | stat=`104.7812`, p-value=`0.934122` — p-value (0.9341) > 0.05: insufficient evidence to reject local block uniformity.
  - **Symbol Chi-Square (4-bit)**: `PASS (p > 0.05)` | stat=`12.9922`, p-value=`0.602901` — p-value (0.6029) > 0.05: insufficient evidence to reject uniform 4-bit symbols.

### Noisy Simulator (P(0|1)=10%)
- **Classification:** Simulated Quantum-Circuit Measurements (Qiskit AerSimulator) — Not True Physical Quantum Entropy [Asymmetric readout P(0|1)=10%]
- **Bit Distribution:** 8965 zeros (54.718%), 7419 ones (45.282%), deviation from 50/50 = 4.718%
- **Shannon Entropy:** 0.993568 bits/bit (max 1.0)
- **Overall Audit:** 2/5 tests passed at alpha=0.05; failed: Pearson Chi-Square (0/1 Balance), NIST Block Frequency, Symbol Chi-Square (4-bit).
  - **Pearson Chi-Square (0/1 Balance)**: `REJECT H0 (p <= 0.05)` | stat=`145.8811`, p-value=`1.37827e-33` — p-value (0.0000) <= 0.05: reject H0 of equal 0/1 frequencies; statistically significant bit-frequency imbalance detected.
  - **Wald-Wolfowitz Runs Test**: `PASS (p > 0.05)` | stat=`-1.7352`, p-value=`0.0827085` — p-value (0.0827) > 0.05: insufficient statistical evidence to reject H0 of independent bit ordering (not proof of true randomness or security).
  - **Autocorrelation (lag=1)**: `PASS (p > 0.05)` | stat=`0.0135`, p-value=`0.0841263` — p-value (0.0841) > 0.05: insufficient evidence of lag-1 serial correlation.
  - **NIST Block Frequency**: `REJECT H0 (p <= 0.05)` | stat=`267.9062`, p-value=`6.25935e-12` — p-value (0.0000) <= 0.05: local block frequency imbalance detected.
  - **Symbol Chi-Square (4-bit)**: `REJECT H0 (p <= 0.05)` | stat=`157.7734`, p-value=`6.84145e-26` — p-value (0.0000) <= 0.05: non-uniform 4-bit symbol distribution detected.

### Von Neumann (4009 bits)
- **Classification:** Von Neumann Pair-Extracted Bitstream (24.47% yield)
- **Bit Distribution:** 2023 zeros (50.461%), 1986 ones (49.539%), deviation from 50/50 = 0.461%
- **Shannon Entropy:** 0.999939 bits/bit (max 1.0)
- **Overall Audit:** All 5 statistical tests had p-value > 0.05. Insufficient evidence to reject uniformity/independence null hypotheses (does not prove true randomness or cryptographic security).
  - **Pearson Chi-Square (0/1 Balance)**: `PASS (p > 0.05)` | stat=`0.3415`, p-value=`0.558975` — p-value (0.5590) > 0.05: insufficient statistical evidence to reject H0 of equal 0/1 frequencies (not proof of true randomness or security).
  - **Wald-Wolfowitz Runs Test**: `PASS (p > 0.05)` | stat=`0.4319`, p-value=`0.665805` — p-value (0.6658) > 0.05: insufficient statistical evidence to reject H0 of independent bit ordering (not proof of true randomness or security).
  - **Autocorrelation (lag=1)**: `PASS (p > 0.05)` | stat=`-0.0071`, p-value=`0.654147` — p-value (0.6541) > 0.05: insufficient evidence of lag-1 serial correlation.
  - **NIST Block Frequency**: `PASS (p > 0.05)` | stat=`29.8438`, p-value=`0.525376` — p-value (0.5254) > 0.05: insufficient evidence to reject local block uniformity.
  - **Symbol Chi-Square (4-bit)**: `PASS (p > 0.05)` | stat=`10.5030`, p-value=`0.786965` — p-value (0.7870) > 0.05: insufficient evidence to reject uniform 4-bit symbols.
