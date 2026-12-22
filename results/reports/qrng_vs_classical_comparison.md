# Quantum Simulator QRNG vs. Classical PRNG Statistical Comparison

Generated (UTC): `2026-12-15T06:58:22.232504+00:00`  
Significance level: `alpha = 0.05`

## Scientific & Statistical Disclaimers

- **Simulator Provenance:** Simulated quantum-circuit measurements executed on local Qiskit AerSimulator. Local simulation samples theoretical Born probabilities using classical PRNG algorithms and does NOT provide true physical quantum entropy. True physical quantum entropy requires real QPU hardware measurements (entropy_source_type='real_quantum_hardware_measurement').
- **Statistical Interpretation:** A p-value > 0.05 indicates insufficient statistical evidence to reject the test's null hypothesis; it does NOT prove true physical randomness or cryptographic security. Deterministic classical PRNGs (such as Python's MT19937) routinely pass these statistical tests despite being predictable.
- **Classical PRNG Baseline:** Python's `random` module uses Mersenne Twister (MT19937), which is deterministic and **not** cryptographically secure.

## Summary Table

| Source | Bits | 0s (%) | 1s (%) | \|Diff from 50%\| | Shannon H (bits/bit) | Chi-Square Stat | Chi-Square p-value | Runs Obs / Exp | Runs Z | Runs p-value |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Ideal Quantum Sim (1q, 2048 shots) | 2048 | 50.195% | 49.805% | 0.195% | 0.999989 | 0.0312 | 0.8597 | 1000 / 1025.0 | -1.1045 | 0.2694 |
| Ideal Quantum Sim (8q, 2048 shots) | 16384 | 49.762% | 50.238% | 0.238% | 0.999984 | 0.3713 | 0.5423 | 8089 / 8192.8 | -1.6222 | 0.1048 |
| Classical PRNG (random, 16384b) | 16384 | 50.189% | 49.811% | 0.189% | 0.999990 | 0.2346 | 0.6281 | 8196 / 8192.9 | 0.0487 | 0.9612 |
| Alternating Control (2048b) | 2048 | 50.000% | 50.000% | 0.000% | 1.000000 | 0.0000 | 1 | 2048 / 1025.0 | 45.2217 | 0 |

## Detailed Per-Source Audit

### Ideal Quantum Sim (1q, 2048 shots)
- **Classification:** Simulated Quantum-Circuit Measurements (Qiskit AerSimulator) — Not True Physical Quantum Entropy
- **Bit Distribution:** 1028 zeros (50.195%), 1020 ones (49.805%), deviation from 50/50 = 0.195%
- **Shannon Entropy:** 0.999989 bits/bit (max 1.0)
- **Overall Audit:** All 5 statistical tests had p-value > 0.05. Insufficient evidence to reject uniformity/independence null hypotheses (does not prove true randomness or cryptographic security).
  - **Pearson Chi-Square (0/1 Balance)**: `PASS (p > 0.05)` | stat=`0.0312`, p-value=`0.859684` — p-value (0.8597) > 0.05: insufficient statistical evidence to reject H0 of equal 0/1 frequencies (not proof of true randomness or security).
  - **Wald-Wolfowitz Runs Test**: `PASS (p > 0.05)` | stat=`-1.1045`, p-value=`0.269398` — p-value (0.2694) > 0.05: insufficient statistical evidence to reject H0 of independent bit ordering (not proof of true randomness or security).
  - **Autocorrelation (lag=1)**: `PASS (p > 0.05)` | stat=`0.0239`, p-value=`0.279093` — p-value (0.2791) > 0.05: insufficient evidence of lag-1 serial correlation.
  - **NIST Block Frequency**: `PASS (p > 0.05)` | stat=`17.8750`, p-value=`0.331267` — p-value (0.3313) > 0.05: insufficient evidence to reject local block uniformity.
  - **Symbol Chi-Square (4-bit)**: `PASS (p > 0.05)` | stat=`8.0625`, p-value=`0.921253` — p-value (0.9213) > 0.05: insufficient evidence to reject uniform 4-bit symbols.

### Ideal Quantum Sim (8q, 2048 shots)
- **Classification:** Simulated Quantum-Circuit Measurements (Qiskit AerSimulator) — Not True Physical Quantum Entropy
- **Bit Distribution:** 8153 zeros (49.762%), 8231 ones (50.238%), deviation from 50/50 = 0.238%
- **Shannon Entropy:** 0.999984 bits/bit (max 1.0)
- **Overall Audit:** All 5 statistical tests had p-value > 0.05. Insufficient evidence to reject uniformity/independence null hypotheses (does not prove true randomness or cryptographic security).
  - **Pearson Chi-Square (0/1 Balance)**: `PASS (p > 0.05)` | stat=`0.3713`, p-value=`0.542276` — p-value (0.5423) > 0.05: insufficient statistical evidence to reject H0 of equal 0/1 frequencies (not proof of true randomness or security).
  - **Wald-Wolfowitz Runs Test**: `PASS (p > 0.05)` | stat=`-1.6222`, p-value=`0.104764` — p-value (0.1048) > 0.05: insufficient statistical evidence to reject H0 of independent bit ordering (not proof of true randomness or security).
  - **Autocorrelation (lag=1)**: `PASS (p > 0.05)` | stat=`0.0126`, p-value=`0.106431` — p-value (0.1064) > 0.05: insufficient evidence of lag-1 serial correlation.
  - **NIST Block Frequency**: `PASS (p > 0.05)` | stat=`104.7812`, p-value=`0.934122` — p-value (0.9341) > 0.05: insufficient evidence to reject local block uniformity.
  - **Symbol Chi-Square (4-bit)**: `PASS (p > 0.05)` | stat=`12.9922`, p-value=`0.602901` — p-value (0.6029) > 0.05: insufficient evidence to reject uniform 4-bit symbols.

### Classical PRNG (random, 16384b)
- **Classification:** Classical PRNG Baseline (Python random / MT19937) — Deterministic Pseudo-Random, NOT Cryptographically Secure
- **Bit Distribution:** 8223 zeros (50.189%), 8161 ones (49.811%), deviation from 50/50 = 0.189%
- **Shannon Entropy:** 0.999990 bits/bit (max 1.0)
- **Overall Audit:** All 5 statistical tests had p-value > 0.05. Insufficient evidence to reject uniformity/independence null hypotheses (does not prove true randomness or cryptographic security).
  - **Pearson Chi-Square (0/1 Balance)**: `PASS (p > 0.05)` | stat=`0.2346`, p-value=`0.62812` — p-value (0.6281) > 0.05: insufficient statistical evidence to reject H0 of equal 0/1 frequencies (not proof of true randomness or security).
  - **Wald-Wolfowitz Runs Test**: `PASS (p > 0.05)` | stat=`0.0487`, p-value=`0.96115` — p-value (0.9612) > 0.05: insufficient statistical evidence to reject H0 of independent bit ordering (not proof of true randomness or security).
  - **Autocorrelation (lag=1)**: `PASS (p > 0.05)` | stat=`-0.0004`, p-value=`0.954925` — p-value (0.9549) > 0.05: insufficient evidence of lag-1 serial correlation.
  - **NIST Block Frequency**: `PASS (p > 0.05)` | stat=`131.0938`, p-value=`0.407717` — p-value (0.4077) > 0.05: insufficient evidence to reject local block uniformity.
  - **Symbol Chi-Square (4-bit)**: `PASS (p > 0.05)` | stat=`6.8203`, p-value=`0.962445` — p-value (0.9624) > 0.05: insufficient evidence to reject uniform 4-bit symbols.

### Alternating Control (2048b)
- **Classification:** Deterministic Alternating Control (010101..., non-random)
- **Bit Distribution:** 1024 zeros (50.000%), 1024 ones (50.000%), deviation from 50/50 = 0.000%
- **Shannon Entropy:** 1.000000 bits/bit (max 1.0)
- **Overall Audit:** 2/5 tests passed at alpha=0.05; failed: Wald-Wolfowitz Runs Test, Autocorrelation (lag=1), Symbol Chi-Square (4-bit).
  - **Pearson Chi-Square (0/1 Balance)**: `PASS (p > 0.05)` | stat=`0.0000`, p-value=`1` — p-value (1.0000) > 0.05: insufficient statistical evidence to reject H0 of equal 0/1 frequencies (not proof of true randomness or security).
  - **Wald-Wolfowitz Runs Test**: `REJECT H0 (p <= 0.05)` | stat=`45.2217`, p-value=`0` — p-value (0.000e+00) <= 0.05: reject H0 of random ordering; excessive oscillation detected (observed runs=2048 vs expected=1025.00).
  - **Autocorrelation (lag=1)**: `REJECT H0 (p <= 0.05)` | stat=`-1.0000`, p-value=`0` — p-value (0.000e+00) <= 0.05: statistically significant lag-1 correlation detected.
  - **NIST Block Frequency**: `PASS (p > 0.05)` | stat=`0.0000`, p-value=`1` — p-value (1.0000) > 0.05: insufficient evidence to reject local block uniformity.
  - **Symbol Chi-Square (4-bit)**: `REJECT H0 (p <= 0.05)` | stat=`7680.0000`, p-value=`0` — p-value (0.0000) <= 0.05: non-uniform 4-bit symbol distribution detected.
