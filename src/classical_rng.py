"""Classical PRNG and CSPRNG baselines for comparative benchmarking against QRNG.

Provides Python's standard ``random`` module (Mersenne Twister MT19937) as the
primary classical PRNG baseline required for handbook comparisons, alongside
NumPy PCG64, OS CSPRNG (``secrets``), and an intentionally weak 16-bit LCG
for statistical test validation.

Scientific & Security Note:
    Python's ``random`` module uses the Mersenne Twister (MT19937) algorithm.
    It is a deterministic classical pseudo-random number generator (PRNG) and
    is **NOT** a cryptographically secure random generator and **NOT** physical
    quantum entropy.
"""

from __future__ import annotations

import random
import secrets
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.random_utils import array_to_bitstream, utc_timestamp_iso

CLASSICAL_PRNG_LABEL = (
    "Classical PRNG Baseline (Python random / MT19937) — "
    "Deterministic Pseudo-Random, NOT Cryptographically Secure"
)


@dataclass(slots=True)
class ClassicalRNGResult:
    """Standardized output from a classical random number generator."""

    generator_name: str
    num_bits: int
    bitstream: str
    seed: int | None
    is_cryptographic: bool
    elapsed_seconds: float
    scientific_label: str = CLASSICAL_PRNG_LABEL
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, include_bitstream: bool = True) -> dict[str, Any]:
        """Serialize classical RNG output into a JSON-compatible dictionary."""
        payload: dict[str, Any] = {
            "generator_name": self.generator_name,
            "num_bits": self.num_bits,
            "seed": self.seed,
            "is_cryptographic": self.is_cryptographic,
            "is_simulated": False,
            "entropy_source_type": self.metadata.get("entropy_source_type", "classical_prng"),
            "scientific_label": self.scientific_label,
            "elapsed_seconds": self.elapsed_seconds,
            "metadata": dict(self.metadata),
        }
        if include_bitstream:
            payload["bitstream"] = self.bitstream
        return payload


def generate_mt19937_bits(num_bits: int, seed: int | None = None) -> ClassicalRNGResult:
    """Generate a configurable number of bits using Python's ``random`` (MT19937).

    Explicitly labeled as a classical PRNG baseline—deterministic from internal
    state and **not** a cryptographically secure random number generator.

    Args:
        num_bits: Number of random bits to generate (must be >= 1).
        seed: Optional seed for reproducible baseline experiments.

    Returns:
        ``ClassicalRNGResult`` containing the bitstream and baseline metadata.
    """
    if isinstance(num_bits, bool) or not isinstance(num_bits, int) or num_bits < 1:
        raise ValueError(f"num_bits must be a positive integer >= 1, got {num_bits!r}.")

    t0 = time.perf_counter()
    rng = random.Random(seed)
    bitstream = "".join("1" if rng.getrandbits(1) else "0" for _ in range(num_bits))
    elapsed = time.perf_counter() - t0

    return ClassicalRNGResult(
        generator_name="python_random_mt19937",
        num_bits=num_bits,
        bitstream=bitstream,
        seed=seed,
        is_cryptographic=False,
        elapsed_seconds=elapsed,
        scientific_label=CLASSICAL_PRNG_LABEL,
        metadata={
            "algorithm": "Python stdlib random.Random (Mersenne Twister MT19937)",
            "entropy_source_type": "classical_prng_baseline",
            "is_cryptographically_secure": False,
            "security_note": (
                "Classical PRNG baseline only. MT19937 state can be recovered from "
                "624 consecutive 32-bit outputs; do not use for security-critical keys."
            ),
            "timestamp_utc": utc_timestamp_iso(),
        },
    )


def generate_classical_bits(num_bits: int, *, seed: int | None = None) -> ClassicalRNGResult:
    """Primary handbook baseline entrypoint wrapping Python's ``random`` PRNG."""
    return generate_mt19937_bits(num_bits=num_bits, seed=seed)


def generate_pcg64_bits(num_bits: int, seed: int | None = None) -> ClassicalRNGResult:
    """Generate bits using NumPy's default PCG64 Permuted Congruential Generator."""
    if isinstance(num_bits, bool) or not isinstance(num_bits, int) or num_bits < 1:
        raise ValueError(f"num_bits must be a positive integer >= 1, got {num_bits!r}.")

    t0 = time.perf_counter()
    rng = np.random.Generator(np.random.PCG64(seed))
    bits = rng.integers(0, 2, size=num_bits, dtype=np.uint8)
    bitstream = array_to_bitstream(bits.tolist())
    elapsed = time.perf_counter() - t0

    return ClassicalRNGResult(
        generator_name="numpy_pcg64",
        num_bits=num_bits,
        bitstream=bitstream,
        seed=seed,
        is_cryptographic=False,
        elapsed_seconds=elapsed,
        scientific_label=(
            "Classical PRNG Baseline (NumPy PCG64) — "
            "Deterministic Pseudo-Random, NOT Cryptographically Secure"
        ),
        metadata={
            "algorithm": "PCG64 (NumPy Generator)",
            "entropy_source_type": "classical_deterministic_prng",
            "is_cryptographically_secure": False,
            "timestamp_utc": utc_timestamp_iso(),
        },
    )


def generate_csprng_bits(num_bits: int) -> ClassicalRNGResult:
    """Generate bits using the OS cryptographically secure PRNG (``secrets``)."""
    if isinstance(num_bits, bool) or not isinstance(num_bits, int) or num_bits < 1:
        raise ValueError(f"num_bits must be a positive integer >= 1, got {num_bits!r}.")

    t0 = time.perf_counter()
    num_bytes = (num_bits + 7) // 8
    raw_bytes = secrets.token_bytes(num_bytes)
    full_bits = "".join(f"{byte:08b}" for byte in raw_bytes)
    bitstream = full_bits[:num_bits]
    elapsed = time.perf_counter() - t0

    return ClassicalRNGResult(
        generator_name="os_csprng_secrets",
        num_bits=num_bits,
        bitstream=bitstream,
        seed=None,
        is_cryptographic=True,
        elapsed_seconds=elapsed,
        scientific_label="Classical OS CSPRNG (Python secrets) — Cryptographically Secure Software PRNG",
        metadata={
            "algorithm": "OS CSPRNG (secrets.token_bytes)",
            "entropy_source_type": "classical_os_csprng",
            "is_cryptographically_secure": True,
            "timestamp_utc": utc_timestamp_iso(),
        },
    )


def generate_weak_lcg_bits(
    num_bits: int,
    seed: int = 12345,
    modulus: int = 65536,
    multiplier: int = 25173,
    increment: int = 13849,
) -> ClassicalRNGResult:
    """Generate bits from a deliberately weak 16-bit LCG (for sanity-checking tests).

    Taking the least-significant bit of a power-of-two LCG yields a short-period
    oscillating pattern (e.g., alternating 0/1 bits), which statistical tests
    should strongly reject.
    """
    if isinstance(num_bits, bool) or not isinstance(num_bits, int) or num_bits < 1:
        raise ValueError(f"num_bits must be a positive integer >= 1, got {num_bits!r}.")

    t0 = time.perf_counter()
    state = seed % modulus
    bits: list[int] = []
    for _ in range(num_bits):
        state = (multiplier * state + increment) % modulus
        bits.append(state & 1)
    bitstream = array_to_bitstream(bits)
    elapsed = time.perf_counter() - t0

    return ClassicalRNGResult(
        generator_name="weak_lcg_16bit",
        num_bits=num_bits,
        bitstream=bitstream,
        seed=seed,
        is_cryptographic=False,
        elapsed_seconds=elapsed,
        scientific_label=(
            "Weak Classical LCG Control (16-bit) — "
            "Non-Cryptographic, Intentionally Predictable Baseline"
        ),
        metadata={
            "algorithm": f"LCG(m={modulus}, a={multiplier}, c={increment})",
            "entropy_source_type": "classical_weak_prng_control",
            "is_cryptographically_secure": False,
            "timestamp_utc": utc_timestamp_iso(),
        },
    )
