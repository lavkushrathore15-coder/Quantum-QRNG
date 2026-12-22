"""Statistical validation suite for evaluating quantum and classical bitstreams.

Implements:
    A. Bit distribution analysis (counts, percentages, 50/50 deviation)
    B. Shannon entropy (bits per bit, safe on empty/degenerate inputs)
    C. Pearson Chi-Square goodness-of-fit test (scipy.stats.chisquare, alpha=0.05)
    D. Wald-Wolfowitz Runs test on the chronological bitstream (never from counts)
    E. Structured overall statistical audit with explicit scientific disclaimers

Scientific Note:
    Passing statistical randomness tests (``p_value > 0.05``) means only that there
    is insufficient statistical evidence to reject the null hypothesis of a given
    test. It does **not** prove true physical randomness or cryptographic security.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import special, stats

from src.random_utils import bitstream_to_array, bitstream_to_integers, validate_bitstring

DEFAULT_SIGNIFICANCE_LEVEL = 0.05

STATISTICAL_AUDIT_DISCLAIMER = (
    "A p-value > 0.05 indicates insufficient statistical evidence to reject the test's "
    "null hypothesis; it does NOT prove true physical randomness or cryptographic "
    "security. Deterministic classical PRNGs (such as Python's MT19937) routinely "
    "pass these statistical tests despite being predictable."
)


def _clean_binary_or_empty(bitstream: str) -> str:
    """Strip whitespace and verify binary characters while permitting empty input."""
    cleaned = "".join(str(bitstream).split())
    if any(ch not in ("0", "1") for ch in cleaned):
        raise ValueError(f"Bitstring contains non-binary characters: {bitstream!r}")
    return cleaned


@dataclass(slots=True)
class BitDistributionMetrics:
    """Bit counts, percentages, and deviation from an ideal 50/50 distribution."""

    num_bits: int
    zeros_count: int
    ones_count: int
    zeros_percentage: float
    ones_percentage: float
    zeros_pct_diff_from_50: float
    ones_pct_diff_from_50: float
    abs_pct_deviation_from_50: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize bit distribution metrics to a dictionary."""
        return {
            "num_bits": self.num_bits,
            "zeros_count": self.zeros_count,
            "ones_count": self.ones_count,
            "zeros_percentage": self.zeros_percentage,
            "ones_percentage": self.ones_percentage,
            "zeros_pct_diff_from_50": self.zeros_pct_diff_from_50,
            "ones_pct_diff_from_50": self.ones_pct_diff_from_50,
            "abs_pct_deviation_from_50": self.abs_pct_deviation_from_50,
        }


@dataclass(slots=True)
class StatisticalTestOutcome:
    """Outcome of a single statistical hypothesis test."""

    name: str
    statistic: float
    p_value: float
    passed: bool
    alpha: float
    interpretation: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize test outcome to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "statistic": self.statistic,
            "p_value": self.p_value,
            "passed": self.passed,
            "alpha": self.alpha,
            "interpretation": self.interpretation,
            "details": dict(self.details),
        }


@dataclass(slots=True)
class RandomnessReport:
    """Comprehensive statistical audit summary returning separate test outcomes."""

    source_label: str
    num_bits: int
    bit_distribution: BitDistributionMetrics
    ones_count: int
    zeros_count: int
    ones_fraction: float
    shannon_entropy_per_bit: float
    min_entropy_per_bit: float
    lag1_autocorrelation: float
    chi_square_test: StatisticalTestOutcome
    wald_wolfowitz_runs_test: StatisticalTestOutcome
    tests: list[StatisticalTestOutcome]
    passed_count: int
    total_tests: int
    significance_level: float = DEFAULT_SIGNIFICANCE_LEVEL
    audit_summary: str = ""
    scientific_disclaimer: str = STATISTICAL_AUDIT_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        """Serialize full report to a JSON-compatible dictionary."""
        return {
            "source_label": self.source_label,
            "num_bits": self.num_bits,
            "significance_level": self.significance_level,
            "bit_distribution": self.bit_distribution.to_dict(),
            "shannon_entropy_per_bit": self.shannon_entropy_per_bit,
            "min_entropy_per_bit": self.min_entropy_per_bit,
            "lag1_autocorrelation": self.lag1_autocorrelation,
            "chi_square_test": self.chi_square_test.to_dict(),
            "wald_wolfowitz_runs_test": self.wald_wolfowitz_runs_test.to_dict(),
            "tests": [t.to_dict() for t in self.tests],
            "passed_count": self.passed_count,
            "total_tests": self.total_tests,
            "audit_summary": self.audit_summary,
            "scientific_disclaimer": self.scientific_disclaimer,
        }


def analyze_bit_distribution(bitstream: str) -> BitDistributionMetrics:
    """Compute counts, percentages, and 50/50 deviation for a binary string."""
    cleaned = _clean_binary_or_empty(bitstream)
    n = len(cleaned)
    if n == 0:
        return BitDistributionMetrics(
            num_bits=0,
            zeros_count=0,
            ones_count=0,
            zeros_percentage=0.0,
            ones_percentage=0.0,
            zeros_pct_diff_from_50=0.0,
            ones_pct_diff_from_50=0.0,
            abs_pct_deviation_from_50=0.0,
        )

    ones = cleaned.count("1")
    zeros = n - ones
    zeros_pct = (zeros / n) * 100.0
    ones_pct = (ones / n) * 100.0
    zeros_diff = zeros_pct - 50.0
    ones_diff = ones_pct - 50.0

    return BitDistributionMetrics(
        num_bits=n,
        zeros_count=zeros,
        ones_count=ones,
        zeros_percentage=zeros_pct,
        ones_percentage=ones_pct,
        zeros_pct_diff_from_50=zeros_diff,
        ones_pct_diff_from_50=ones_diff,
        abs_pct_deviation_from_50=abs(ones_diff),
    )


def compute_shannon_entropy(bitstream: str) -> float:
    """Compute binary Shannon entropy H = -sum p(i) log2(p(i)) in bits per bit.

    Handles empty input and zero-probability outcomes safely.
    Maximum value is 1.0 bits/bit for an exact 50/50 distribution.
    """
    cleaned = _clean_binary_or_empty(bitstream)
    n = len(cleaned)
    if n == 0:
        return 0.0

    ones = cleaned.count("1")
    zeros = n - ones
    p0 = zeros / n
    p1 = ones / n

    entropy = 0.0
    if p0 > 0.0:
        entropy -= p0 * math.log2(p0)
    if p1 > 0.0:
        entropy -= p1 * math.log2(p1)
    return min(1.0, max(0.0, entropy))


def compute_min_entropy(bitstream: str) -> float:
    """Compute binary min-entropy H_inf = -log2(max(p0, p1)) in bits per bit."""
    cleaned = _clean_binary_or_empty(bitstream)
    n = len(cleaned)
    if n == 0:
        return 0.0

    ones = cleaned.count("1")
    p1 = ones / n
    p_max = max(p1, 1.0 - p1)
    if p_max <= 0.0:
        return 0.0
    return min(1.0, max(0.0, -math.log2(p_max)))


def pearson_chi_square_test(
    bitstream: str,
    alpha: float = DEFAULT_SIGNIFICANCE_LEVEL,
) -> StatisticalTestOutcome:
    """Pearson Chi-Square goodness-of-fit test comparing 0/1 counts to 50/50.

    Uses ``scipy.stats.chisquare`` with expected frequencies ``[n/2, n/2]``
    and significance level ``alpha`` (default ``0.05``).
    """
    cleaned = _clean_binary_or_empty(bitstream)
    n = len(cleaned)
    if n == 0:
        return StatisticalTestOutcome(
            name="Pearson Chi-Square (0/1 Balance)",
            statistic=0.0,
            p_value=0.0,
            passed=False,
            alpha=alpha,
            interpretation="Empty bitstream; cannot run Pearson Chi-Square test.",
            details={"n_bits": 0, "zeros_count": 0, "ones_count": 0},
        )

    ones = cleaned.count("1")
    zeros = n - ones
    expected_half = n / 2.0
    chi_res = stats.chisquare(
        f_obs=[zeros, ones],
        f_exp=[expected_half, expected_half],
    )
    stat_val = float(chi_res.statistic)
    p_val = float(chi_res.pvalue)
    passed = p_val > alpha

    if passed:
        interpretation = (
            f"p-value ({p_val:.4f}) > {alpha:.2f}: insufficient statistical evidence to "
            "reject H0 of equal 0/1 frequencies (not proof of true randomness or security)."
        )
    else:
        interpretation = (
            f"p-value ({p_val:.4f}) <= {alpha:.2f}: reject H0 of equal 0/1 frequencies; "
            "statistically significant bit-frequency imbalance detected."
        )

    return StatisticalTestOutcome(
        name="Pearson Chi-Square (0/1 Balance)",
        statistic=stat_val,
        p_value=p_val,
        passed=passed,
        alpha=alpha,
        interpretation=interpretation,
        details={
            "n_bits": n,
            "zeros_count": zeros,
            "ones_count": ones,
            "expected_each": expected_half,
            "degrees_of_freedom": 1,
        },
    )


def wald_wolfowitz_runs_test(
    bitstream: str,
    alpha: float = DEFAULT_SIGNIFICANCE_LEVEL,
) -> StatisticalTestOutcome:
    """Wald-Wolfowitz Runs test on the chronological bitstream.

    Computes the observed number of maximal contiguous same-bit runs ``R`` directly
    from the chronological bit sequence (never reconstructed from aggregated
    counts), together with:
        E[R]   = (2 * n0 * n1) / n + 1
        Var(R) = (2 * n0 * n1 * (2 * n0 * n1 - n)) / (n^2 * (n - 1))
        Z      = (R - E[R]) / sqrt(Var(R))
        p      = 2 * norm.sf(|Z|)

    Handles empty, single-bit, all-zero, and all-one inputs safely.
    """
    cleaned = _clean_binary_or_empty(bitstream)
    n = len(cleaned)
    if n == 0:
        return StatisticalTestOutcome(
            name="Wald-Wolfowitz Runs Test",
            statistic=0.0,
            p_value=0.0,
            passed=False,
            alpha=alpha,
            interpretation="Empty bitstream; cannot run Wald-Wolfowitz Runs test.",
            details={
                "n_bits": 0,
                "observed_runs": 0,
                "expected_runs": 0.0,
                "variance": 0.0,
                "z_statistic": 0.0,
            },
        )

    arr = np.fromiter((1 if ch == "1" else 0 for ch in cleaned), dtype=np.uint8, count=n)
    n1 = int(np.sum(arr))
    n0 = n - n1
    observed_runs = 1 + int(np.sum(arr[:-1] != arr[1:])) if n > 1 else 1

    if n < 2 or n0 == 0 or n1 == 0:
        reason = (
            "Single-bit input"
            if n < 2
            else "Degenerate constant sequence (all-zero or all-one)"
        )
        return StatisticalTestOutcome(
            name="Wald-Wolfowitz Runs Test",
            statistic=0.0,
            p_value=0.0,
            passed=False,
            alpha=alpha,
            interpretation=(
                f"{reason}: zero variance in runs; cannot support random bit alternation."
            ),
            details={
                "n_bits": n,
                "zeros_count": n0,
                "ones_count": n1,
                "observed_runs": observed_runs,
                "expected_runs": 1.0,
                "variance": 0.0,
                "z_statistic": 0.0,
                "edge_case": reason,
            },
        )

    two_n0_n1 = 2 * n0 * n1
    expected_runs = (two_n0_n1 / n) + 1.0
    variance = (two_n0_n1 * (two_n0_n1 - n)) / ((n * n) * (n - 1))

    if variance <= 0.0:
        return StatisticalTestOutcome(
            name="Wald-Wolfowitz Runs Test",
            statistic=0.0,
            p_value=0.0,
            passed=False,
            alpha=alpha,
            interpretation=(
                "Sample variance is zero (n too small for normal approximation); "
                "cannot evaluate asymptotic Wald-Wolfowitz p-value."
            ),
            details={
                "n_bits": n,
                "zeros_count": n0,
                "ones_count": n1,
                "observed_runs": observed_runs,
                "expected_runs": expected_runs,
                "variance": 0.0,
                "z_statistic": 0.0,
                "edge_case": "zero_variance_small_sample",
            },
        )

    std_dev = math.sqrt(variance)
    z_stat = (observed_runs - expected_runs) / std_dev
    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
    passed = p_val > alpha

    if passed:
        interpretation = (
            f"p-value ({p_val:.4f}) > {alpha:.2f}: insufficient statistical evidence to "
            "reject H0 of independent bit ordering (not proof of true randomness or security)."
        )
    elif observed_runs > expected_runs:
        interpretation = (
            f"p-value ({p_val:.3e}) <= {alpha:.2f}: reject H0 of random ordering; "
            f"excessive oscillation detected (observed runs={observed_runs} vs expected={expected_runs:.2f})."
        )
    else:
        interpretation = (
            f"p-value ({p_val:.3e}) <= {alpha:.2f}: reject H0 of random ordering; "
            f"excessive clustering detected (observed runs={observed_runs} vs expected={expected_runs:.2f})."
        )

    return StatisticalTestOutcome(
        name="Wald-Wolfowitz Runs Test",
        statistic=float(z_stat),
        p_value=p_val,
        passed=passed,
        alpha=alpha,
        interpretation=interpretation,
        details={
            "n_bits": n,
            "zeros_count": n0,
            "ones_count": n1,
            "observed_runs": observed_runs,
            "expected_runs": expected_runs,
            "variance": variance,
            "std_dev": std_dev,
            "z_statistic": float(z_stat),
        },
    )


def monobit_frequency_test(
    bitstream: str,
    alpha: float = DEFAULT_SIGNIFICANCE_LEVEL,
) -> StatisticalTestOutcome:
    """NIST SP 800-22 Monobit Frequency Test checking global 0/1 balance."""
    arr = bitstream_to_array(bitstream)
    n = len(arr)
    signed = 2 * arr.astype(np.int64) - 1
    s_n = int(np.sum(signed))
    s_obs = abs(s_n) / math.sqrt(n)
    p_value = float(special.erfc(s_obs / math.sqrt(2.0)))
    passed = p_value > alpha
    return StatisticalTestOutcome(
        name="NIST Monobit Frequency",
        statistic=float(s_obs),
        p_value=p_value,
        passed=passed,
        alpha=alpha,
        interpretation=(
            f"p-value ({p_value:.4f}) > {alpha:.2f}: insufficient evidence to reject equal 0/1 balance."
            if passed
            else f"p-value ({p_value:.4f}) <= {alpha:.2f}: reject equal 0/1 balance."
        ),
        details={"n_bits": n, "signed_sum": s_n},
    )


def block_frequency_test(
    bitstream: str,
    block_size: int = 128,
    alpha: float = DEFAULT_SIGNIFICANCE_LEVEL,
) -> StatisticalTestOutcome:
    """NIST SP 800-22 Frequency Test within a Block checking local 0/1 balance."""
    if block_size < 2:
        raise ValueError(f"block_size must be >= 2, got {block_size}.")
    arr = bitstream_to_array(bitstream)
    n = len(arr)
    num_blocks = n // block_size
    if num_blocks < 1:
        raise ValueError(
            f"Bitstream length ({n}) is smaller than block_size ({block_size})."
        )

    blocks = arr[: num_blocks * block_size].reshape(num_blocks, block_size)
    proportions = np.mean(blocks, axis=1)
    chi_sq = float(4.0 * block_size * np.sum((proportions - 0.5) ** 2))
    p_value = float(special.gammaincc(num_blocks / 2.0, chi_sq / 2.0))
    passed = p_value > alpha
    return StatisticalTestOutcome(
        name="NIST Block Frequency",
        statistic=chi_sq,
        p_value=p_value,
        passed=passed,
        alpha=alpha,
        interpretation=(
            f"p-value ({p_value:.4f}) > {alpha:.2f}: insufficient evidence to reject local block uniformity."
            if passed
            else f"p-value ({p_value:.4f}) <= {alpha:.2f}: local block frequency imbalance detected."
        ),
        details={"block_size": block_size, "num_blocks": num_blocks},
    )


def runs_test(
    bitstream: str,
    alpha: float = DEFAULT_SIGNIFICANCE_LEVEL,
) -> StatisticalTestOutcome:
    """NIST SP 800-22 Runs Test checking oscillation rate between 0s and 1s."""
    arr = bitstream_to_array(bitstream)
    n = len(arr)
    pi = float(np.mean(arr))
    tau = 2.0 / math.sqrt(n)

    if abs(pi - 0.5) >= tau:
        return StatisticalTestOutcome(
            name="NIST Runs",
            statistic=0.0,
            p_value=0.0,
            passed=False,
            alpha=alpha,
            interpretation="Pre-test frequency criterion failed; excessive global 0/1 imbalance.",
            details={"pi": pi, "tau": tau, "reason": "Pre-test frequency criterion failed"},
        )

    transitions = int(np.sum(arr[:-1] != arr[1:]))
    v_obs = transitions + 1
    denom = 2.0 * math.sqrt(2.0 * n) * pi * (1.0 - pi)
    z_stat = abs(v_obs - 2.0 * n * pi * (1.0 - pi)) / denom
    p_value = float(special.erfc(z_stat))
    passed = p_value > alpha
    return StatisticalTestOutcome(
        name="NIST Runs",
        statistic=float(v_obs),
        p_value=p_value,
        passed=passed,
        alpha=alpha,
        interpretation=(
            f"p-value ({p_value:.4f}) > {alpha:.2f}: insufficient evidence to reject random bit oscillation."
            if passed
            else f"p-value ({p_value:.4f}) <= {alpha:.2f}: abnormal run oscillation rate detected."
        ),
        details={"pi": pi, "tau": tau, "transitions": transitions},
    )


def autocorrelation_test(
    bitstream: str,
    lag: int = 1,
    alpha: float = DEFAULT_SIGNIFICANCE_LEVEL,
) -> StatisticalTestOutcome:
    """Compute serial autocorrelation at the given lag and evaluate two-sided p-value."""
    if lag < 1:
        raise ValueError(f"lag must be >= 1, got {lag}.")
    arr = bitstream_to_array(bitstream)
    n = len(arr)
    if n <= lag + 1:
        raise ValueError(f"Bitstream length ({n}) must exceed lag + 1 ({lag + 1}).")

    x = 2.0 * arr.astype(np.float64) - 1.0
    x1 = x[:-lag]
    x2 = x[lag:]
    std1 = float(np.std(x1))
    std2 = float(np.std(x2))
    if std1 == 0.0 or std2 == 0.0:
        return StatisticalTestOutcome(
            name=f"Autocorrelation (lag={lag})",
            statistic=1.0,
            p_value=0.0,
            passed=False,
            alpha=alpha,
            interpretation="Constant sequence has zero variance; maximal serial dependence.",
            details={"reason": "Zero variance in constant sequence"},
        )

    corr = float(np.mean((x1 - np.mean(x1)) * (x2 - np.mean(x2))) / (std1 * std2))
    z_score = corr * math.sqrt(n - lag)
    p_value = float(2.0 * stats.norm.sf(abs(z_score)))
    passed = p_value > alpha
    return StatisticalTestOutcome(
        name=f"Autocorrelation (lag={lag})",
        statistic=corr,
        p_value=p_value,
        passed=passed,
        alpha=alpha,
        interpretation=(
            f"p-value ({p_value:.4f}) > {alpha:.2f}: insufficient evidence of lag-{lag} serial correlation."
            if passed
            else f"p-value ({p_value:.3e}) <= {alpha:.2f}: statistically significant lag-{lag} correlation detected."
        ),
        details={"lag": lag, "effective_pairs": n - lag},
    )


def symbol_uniformity_chi_square_test(
    bitstream: str,
    word_bits: int = 4,
    alpha: float = DEFAULT_SIGNIFICANCE_LEVEL,
) -> StatisticalTestOutcome:
    """Chi-square goodness-of-fit test on non-overlapping ``word_bits``-bit symbols."""
    if word_bits < 1 or word_bits > 12:
        raise ValueError(f"word_bits must be between 1 and 12, got {word_bits}.")
    words = bitstream_to_integers(bitstream, bit_width=word_bits)
    num_symbols = 1 << word_bits
    if len(words) < num_symbols * 5:
        raise ValueError(
            f"Need at least {num_symbols * 5} {word_bits}-bit words for chi-square "
            f"validity, got {len(words)}."
        )

    observed = np.bincount(np.asarray(words, dtype=np.int64), minlength=num_symbols)
    chi_res = stats.chisquare(observed)
    p_val = float(chi_res.pvalue)
    passed = p_val > alpha
    return StatisticalTestOutcome(
        name=f"Symbol Chi-Square ({word_bits}-bit)",
        statistic=float(chi_res.statistic),
        p_value=p_val,
        passed=passed,
        alpha=alpha,
        interpretation=(
            f"p-value ({p_val:.4f}) > {alpha:.2f}: insufficient evidence to reject uniform {word_bits}-bit symbols."
            if passed
            else f"p-value ({p_val:.4f}) <= {alpha:.2f}: non-uniform {word_bits}-bit symbol distribution detected."
        ),
        details={"num_words": len(words), "alphabet_size": num_symbols},
    )


def evaluate_bitstream(
    bitstream: str,
    source_label: str = "unspecified",
    alpha: float = DEFAULT_SIGNIFICANCE_LEVEL,
    block_size: int = 128,
) -> RandomnessReport:
    """Run the statistical audit on a bitstream and return separate test outcomes."""
    cleaned = validate_bitstring(bitstream)
    distribution = analyze_bit_distribution(cleaned)
    n = distribution.num_bits

    chi_outcome = pearson_chi_square_test(cleaned, alpha=alpha)
    ww_runs_outcome = wald_wolfowitz_runs_test(cleaned, alpha=alpha)
    tests: list[StatisticalTestOutcome] = [
        chi_outcome,
        ww_runs_outcome,
    ]

    lag1_corr = 0.0
    if n > 2:
        ac_outcome = autocorrelation_test(cleaned, lag=1, alpha=alpha)
        lag1_corr = ac_outcome.statistic
        tests.append(ac_outcome)
    if n >= block_size:
        tests.append(block_frequency_test(cleaned, block_size=block_size, alpha=alpha))
    if n // 4 >= 16 * 5:
        tests.append(symbol_uniformity_chi_square_test(cleaned, word_bits=4, alpha=alpha))

    passed_count = sum(1 for t in tests if t.passed)
    if passed_count == len(tests):
        audit_summary = (
            f"All {len(tests)} statistical tests had p-value > {alpha:.2f}. "
            "Insufficient evidence to reject uniformity/independence null hypotheses "
            "(does not prove true randomness or cryptographic security)."
        )
    else:
        failed_names = ", ".join(t.name for t in tests if not t.passed)
        audit_summary = (
            f"{passed_count}/{len(tests)} tests passed at alpha={alpha:.2f}; "
            f"failed: {failed_names}."
        )

    return RandomnessReport(
        source_label=source_label,
        num_bits=n,
        bit_distribution=distribution,
        ones_count=distribution.ones_count,
        zeros_count=distribution.zeros_count,
        ones_fraction=distribution.ones_count / n,
        shannon_entropy_per_bit=compute_shannon_entropy(cleaned),
        min_entropy_per_bit=compute_min_entropy(cleaned),
        lag1_autocorrelation=lag1_corr,
        chi_square_test=chi_outcome,
        wald_wolfowitz_runs_test=ww_runs_outcome,
        tests=tests,
        passed_count=passed_count,
        total_tests=len(tests),
        significance_level=alpha,
        audit_summary=audit_summary,
        scientific_disclaimer=STATISTICAL_AUDIT_DISCLAIMER,
    )


audit_randomness = evaluate_bitstream
