"""Utility functions and bitstream consumer class for practical random outputs.

Provides:
    1. Shared bitstring validation, Qiskit bit-order normalization, conversions,
       and JSON artifact persistence.
    2. ``RandomBitstreamConsumer``: consumes an available quantum (simulated or
       real-QPU) or debiased bitstream sequentially to generate:
         - Unbiased bounded integers ``[a, b]`` via bit-level rejection sampling
           (never using modulo bias reduction as the mapping mechanism).
         - Configurable-length hexadecimal tokens with explicit source
           provenance (``simulator`` vs ``real_qpu``) and security labeling.
       Never silently falls back to Python's ``random`` module when bits run out.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

VALID_BIT_ORDERS = ("qiskit_little_endian", "qubit_order")
VALID_SOURCE_TYPES = ("simulator", "real_qpu")


class InsufficientBitsError(RuntimeError):
    """Raised when an available bitstream has too few bits to fulfill a request."""

    def __init__(
        self,
        message: str,
        *,
        bits_required: int,
        bits_remaining: int,
        rejected_attempts: int = 0,
    ) -> None:
        super().__init__(message)
        self.bits_required = bits_required
        self.bits_remaining = bits_remaining
        self.rejected_attempts = rejected_attempts


@dataclass(frozen=True, slots=True)
class BoundedIntResult:
    """Result of a rejection-sampled bounded integer draw ``[minimum, maximum]``."""

    value: int
    minimum: int
    maximum: int
    bits_per_attempt: int
    attempts: int
    rejected_candidates: int
    bits_consumed: int
    source_kind: str
    is_simulated: bool
    was_debiased: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize bounded integer draw metadata into a dictionary."""
        return {
            "value": self.value,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "bits_per_attempt": self.bits_per_attempt,
            "attempts": self.attempts,
            "rejected_candidates": self.rejected_candidates,
            "bits_consumed": self.bits_consumed,
            "source_kind": self.source_kind,
            "is_simulated": self.is_simulated,
            "was_debiased": self.was_debiased,
        }


@dataclass(frozen=True, slots=True)
class HexTokenResult:
    """Hexadecimal token formatted from a consumed bitstream with provenance."""

    token: str
    token_length: int
    bits_consumed: int
    source_kind: str
    is_simulated: bool
    was_debiased: bool
    is_physically_quantum_secure: bool
    provenance_label: str
    security_notice: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize hexadecimal token and provenance metadata into a dictionary."""
        return {
            "token": self.token,
            "token_length": self.token_length,
            "bits_consumed": self.bits_consumed,
            "source_kind": self.source_kind,
            "is_simulated": self.is_simulated,
            "was_debiased": self.was_debiased,
            "is_physically_quantum_secure": self.is_physically_quantum_secure,
            "provenance_label": self.provenance_label,
            "security_notice": self.security_notice,
        }


def _normalize_source_kind(source_type: str) -> str:
    """Normalize source provenance to ``'simulator'`` or ``'real_qpu'``."""
    if not isinstance(source_type, str):
        raise TypeError(f"source_type must be a str, got {type(source_type).__name__}.")
    norm = source_type.strip().lower()
    if norm in ("simulator", "simulated", "aer_simulator", "simulated_quantum_circuit_measurement"):
        return "simulator"
    if norm in ("real_qpu", "qpu", "real_quantum_hardware_measurement", "quantum_hardware"):
        return "real_qpu"
    raise ValueError(
        f"Unsupported source_type {source_type!r}. "
        f"Expected one of {VALID_SOURCE_TYPES} (or canonical simulator/QPU identifier)."
    )


def _validate_strict_int(value: Any, name: str) -> int:
    """Ensure ``value`` is an exact ``int`` (excluding ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer (not bool/float/str), got {value!r}.")
    return value


class RandomBitstreamConsumer:
    """Sequential consumer converting an existing bitstream into integers and hex tokens.

    Design Guarantees:
        - **No Modulo Bias:** Maps integers onto ``[minimum, maximum]`` using
          power-of-two rejection sampling over ``k = (maximum - minimum).bit_length()``
          bits; candidates ``>= (maximum - minimum + 1)`` are discarded and
          never mapped via ``%``.
        - **No Silent Fallback:** Never falls back to Python's ``random`` or
          ``secrets`` modules when the bitstream runs out; raises
          ``InsufficientBitsError`` reporting the exact bit shortage.
        - **Honest Provenance:** Tracks whether bits came from a quantum
          ``simulator`` or ``real_qpu``, and never labels simulator-derived
          tokens as physically quantum-secure.
    """

    def __init__(
        self,
        bitstream: str,
        *,
        source_type: str = "simulator",
        source_label: str | None = None,
        was_debiased: bool = False,
    ) -> None:
        if not isinstance(bitstream, str):
            raise TypeError(
                f"bitstream must be a binary string, got {type(bitstream).__name__}."
            )
        cleaned = "".join(bitstream.split())
        if any(ch not in ("0", "1") for ch in cleaned):
            raise ValueError(f"Bitstream contains non-binary characters: {bitstream!r}")

        self._bitstream: str = cleaned
        self._cursor: int = 0
        self.source_kind: str = _normalize_source_kind(source_type)
        self.is_simulated: bool = self.source_kind == "simulator"
        self.was_debiased: bool = bool(was_debiased)
        self.source_label: str = source_label or (
            "Local Quantum Simulator (AerSimulator)"
            if self.is_simulated
            else "Real Quantum Processing Unit (QPU)"
        )
        self.total_rejected_candidates: int = 0
        self.total_rejected_bits: int = 0

    @property
    def total_bits(self) -> int:
        """Total number of bits originally supplied to this consumer."""
        return len(self._bitstream)

    @property
    def bits_consumed(self) -> int:
        """Total number of bits consumed so far (including rejected attempts)."""
        return self._cursor

    @property
    def remaining_bits(self) -> int:
        """Number of unconsumed bits still available in the buffer."""
        return len(self._bitstream) - self._cursor

    def status(self) -> dict[str, Any]:
        """Return current consumption counters and provenance metadata."""
        return {
            "total_bits": self.total_bits,
            "bits_consumed": self.bits_consumed,
            "remaining_bits": self.remaining_bits,
            "total_rejected_candidates": self.total_rejected_candidates,
            "total_rejected_bits": self.total_rejected_bits,
            "source_kind": self.source_kind,
            "is_simulated": self.is_simulated,
            "was_debiased": self.was_debiased,
            "source_label": self.source_label,
        }

    def _draw_bits(self, num_bits: int, *, context: str, rejected_so_far: int = 0) -> str:
        """Consume exactly ``num_bits`` bits sequentially or raise ``InsufficientBitsError``."""
        if num_bits < 0:
            raise ValueError(f"num_bits cannot be negative, got {num_bits}.")
        if num_bits == 0:
            return ""
        if self.remaining_bits < num_bits:
            raise InsufficientBitsError(
                f"Insufficient bitstream entropy for {context}: required {num_bits} bit(s), "
                f"but only {self.remaining_bits} bit(s) remain out of {self.total_bits} total "
                f"(no classical fallback performed).",
                bits_required=num_bits,
                bits_remaining=self.remaining_bits,
                rejected_attempts=rejected_so_far,
            )
        chunk = self._bitstream[self._cursor : self._cursor + num_bits]
        self._cursor += num_bits
        return chunk

    def next_int_detailed(self, minimum: int, maximum: int) -> BoundedIntResult:
        """Sample an integer in ``[minimum, maximum]`` inclusive via rejection sampling.

        Draws ``k = (maximum - minimum).bit_length()`` bits per candidate.
        Candidates ``>= (maximum - minimum + 1)`` are rejected and permanently
        discarded, then a fresh ``k``-bit candidate is drawn.
        """
        min_val = _validate_strict_int(minimum, "minimum")
        max_val = _validate_strict_int(maximum, "maximum")
        if min_val > max_val:
            raise ValueError(
                f"Invalid integer bounds: minimum ({min_val}) cannot exceed maximum ({max_val})."
            )

        span = max_val - min_val + 1
        if span == 1:
            return BoundedIntResult(
                value=min_val,
                minimum=min_val,
                maximum=max_val,
                bits_per_attempt=0,
                attempts=1,
                rejected_candidates=0,
                bits_consumed=0,
                source_kind=self.source_kind,
                is_simulated=self.is_simulated,
                was_debiased=self.was_debiased,
            )

        bits_needed = (span - 1).bit_length()
        attempts = 0
        rejected = 0
        consumed_for_call = 0

        while True:
            chunk = self._draw_bits(
                bits_needed,
                context=f"bounded integer in [{min_val}, {max_val}] (attempt {attempts + 1})",
                rejected_so_far=rejected,
            )
            attempts += 1
            consumed_for_call += bits_needed
            candidate = int(chunk, 2)
            if candidate < span:
                return BoundedIntResult(
                    value=min_val + candidate,
                    minimum=min_val,
                    maximum=max_val,
                    bits_per_attempt=bits_needed,
                    attempts=attempts,
                    rejected_candidates=rejected,
                    bits_consumed=consumed_for_call,
                    source_kind=self.source_kind,
                    is_simulated=self.is_simulated,
                    was_debiased=self.was_debiased,
                )
            rejected += 1
            self.total_rejected_candidates += 1
            self.total_rejected_bits += bits_needed

    def next_int(self, minimum: int, maximum: int) -> int:
        """Convenience wrapper returning the sampled integer in ``[minimum, maximum]``."""
        return self.next_int_detailed(minimum, maximum).value

    def generate_integers(self, minimum: int, maximum: int, count: int) -> list[int]:
        """Generate ``count`` bounded integers sequentially using rejection sampling."""
        n = _validate_strict_int(count, "count")
        if n < 1:
            raise ValueError(f"count must be >= 1, got {n}.")
        return [self.next_int(minimum, maximum) for _ in range(n)]

    def next_hex_token(
        self,
        token_length: int = 16,
        *,
        uppercase: bool = False,
    ) -> HexTokenResult:
        """Convert the next ``token_length * 4`` bits into a hexadecimal token.

        Explicitly distinguishes simulator-derived tokens from real-QPU tokens
        and never labels simulator tokens as physically quantum-secure.
        """
        length = _validate_strict_int(token_length, "token_length")
        if length < 1:
            raise ValueError(f"token_length must be >= 1 hex character, got {length}.")

        bits_needed = length * 4
        chunk = self._draw_bits(
            bits_needed,
            context=f"{length}-char hexadecimal token",
        )
        hex_chars = [
            f"{int(chunk[i : i + 4], 2):x}"
            for i in range(0, bits_needed, 4)
        ]
        token_str = "".join(hex_chars)
        if uppercase:
            token_str = token_str.upper()

        if self.is_simulated:
            provenance_label = (
                "Simulated Quantum-Circuit Token (Qiskit AerSimulator — NOT Physically Quantum-Secure)"
            )
            security_notice = (
                "Source bits came from a local quantum simulator, NOT a physical QPU. "
                "This token is NOT physically quantum-secure and must not be used "
                "as hardware cryptographic key material."
            )
            physically_secure = False
        else:
            provenance_label = "Real QPU Hardware Token (Physical Quantum Measurements)"
            security_notice = (
                "Source bits came from real QPU hardware measurements "
                f"(debiased={self.was_debiased}); apply certified post-processing "
                "and device health auditing before cryptographic deployment."
            )
            physically_secure = False  # Hardware measurements require full certification/extraction

        return HexTokenResult(
            token=token_str,
            token_length=length,
            bits_consumed=bits_needed,
            source_kind=self.source_kind,
            is_simulated=self.is_simulated,
            was_debiased=self.was_debiased,
            is_physically_quantum_secure=physically_secure,
            provenance_label=provenance_label,
            security_notice=security_notice,
        )

    def generate_hex_tokens(
        self,
        token_length: int = 16,
        count: int = 1,
        *,
        uppercase: bool = False,
    ) -> list[HexTokenResult]:
        """Generate ``count`` sequential hexadecimal tokens of ``token_length`` hex chars."""
        n = _validate_strict_int(count, "count")
        if n < 1:
            raise ValueError(f"count must be >= 1, got {n}.")
        return [
            self.next_hex_token(token_length=token_length, uppercase=uppercase)
            for _ in range(n)
        ]


RandomUtility = RandomBitstreamConsumer


def validate_bitstring(bitstring: str, expected_length: int | None = None) -> str:
    """Validate and normalize a raw binary string to contain only '0' and '1'.

    Strips whitespace (such as multi-register separators in Qiskit outputs)
    and verifies all characters are binary digits.

    Args:
        bitstring: Raw bitstring (e.g., ``"01011010"`` or ``"0101 1010"``).
        expected_length: Optional required length after whitespace removal.

    Returns:
        Cleaned binary string of ``'0'`` and ``'1'`` characters.

    Raises:
        ValueError: If the string is empty, contains non-binary characters,
            or does not match ``expected_length``.
    """
    cleaned = "".join(str(bitstring).split())
    if not cleaned:
        raise ValueError("Bitstring cannot be empty.")
    if any(ch not in ("0", "1") for ch in cleaned):
        raise ValueError(f"Bitstring contains non-binary characters: {bitstring!r}")
    if expected_length is not None and len(cleaned) != expected_length:
        raise ValueError(
            f"Expected bitstring of length {expected_length}, got {len(cleaned)} ({cleaned!r})."
        )
    return cleaned


def normalize_qiskit_bitstring(
    bitstring: str,
    num_qubits: int,
    bit_order: str = "qiskit_little_endian",
) -> str:
    """Normalize a Qiskit measurement bitstring under a documented bit ordering.

    Qiskit Bit Ordering Note:
        Qiskit natively formats classical register strings in **little-endian**
        order: ``c[n-1] ... c[1] c[0]``, meaning qubit ``q[0]`` (measured into
        ``c[0]``) sits at the **rightmost** character (index ``-1``), while
        ``q[n-1]`` sits at the **leftmost** character (index ``0``).

        - ``"qiskit_little_endian"`` preserves Qiskit's native ``c[n-1]...c[0]``
          layout after stripping whitespace and zero-padding to ``num_qubits``.
        - ``"qubit_order"`` reverses the string to ``c[0] c[1] ... c[n-1]``
          so string index ``i`` directly corresponds to qubit index ``q[i]``.

    Args:
        bitstring: Raw bitstring returned by Qiskit ``get_memory()`` or ``get_counts()``.
        num_qubits: Expected number of measured qubits/classical bits.
        bit_order: Target ordering (``"qiskit_little_endian"`` or ``"qubit_order"``).

    Returns:
        Normalized fixed-width binary string of length ``num_qubits``.

    Raises:
        ValueError: If ``num_qubits < 1``, ``bit_order`` is unsupported, or
            the input contains invalid characters or exceeds ``num_qubits``.
    """
    if num_qubits < 1:
        raise ValueError(f"num_qubits must be >= 1, got {num_qubits}.")
    if bit_order not in VALID_BIT_ORDERS:
        raise ValueError(
            f"Unsupported bit_order {bit_order!r}. Choose one of {VALID_BIT_ORDERS}."
        )

    cleaned = "".join(str(bitstring).split())
    if not cleaned:
        raise ValueError("Received empty bitstring from backend.")
    if any(ch not in ("0", "1") for ch in cleaned):
        raise ValueError(f"Invalid characters in bitstring {bitstring!r}.")
    if len(cleaned) > num_qubits:
        raise ValueError(
            f"Bitstring length {len(cleaned)} exceeds num_qubits={num_qubits}: {cleaned!r}."
        )

    padded = cleaned.zfill(num_qubits)
    if bit_order == "qubit_order":
        return padded[::-1]
    return padded


def bitstrings_to_bitstream(bitstrings: Sequence[str]) -> str:
    """Concatenate chronological shot bitstrings into a single bitstream.

    Args:
        bitstrings: Chronological sequence of per-shot binary strings.

    Returns:
        Single concatenated string of ``'0'`` and ``'1'`` bits.
    """
    return "".join(validate_bitstring(bs) for bs in bitstrings)


def bitstream_to_array(bitstream: str) -> np.ndarray:
    """Convert a binary string into a 1D NumPy ``uint8`` array of 0s and 1s."""
    cleaned = validate_bitstring(bitstream)
    return np.fromiter((1 if ch == "1" else 0 for ch in cleaned), dtype=np.uint8, count=len(cleaned))


def array_to_bitstream(bits: Iterable[int]) -> str:
    """Convert an iterable of integer bits (0/1) into a binary string."""
    chars: list[str] = []
    for b in bits:
        val = int(b)
        if val not in (0, 1):
            raise ValueError(f"Bit values must be 0 or 1, got {b!r}.")
        chars.append("1" if val == 1 else "0")
    if not chars:
        raise ValueError("Cannot build bitstream from empty sequence.")
    return "".join(chars)


def bitstream_to_integers(bitstream: str, bit_width: int = 8) -> list[int]:
    """Chunk a bitstream into non-overlapping unsigned integers of width ``bit_width``.

    Trailing bits that do not form a complete ``bit_width``-bit word are omitted.

    Args:
        bitstream: Binary string of ``'0'`` and ``'1'``.
        bit_width: Number of bits per integer (e.g., 8 for bytes in [0, 255]).

    Returns:
        List of unsigned integers in ``[0, 2**bit_width - 1]``.
    """
    if bit_width < 1:
        raise ValueError(f"bit_width must be >= 1, got {bit_width}.")
    cleaned = validate_bitstring(bitstream)
    usable_len = (len(cleaned) // bit_width) * bit_width
    return [
        int(cleaned[i : i + bit_width], 2)
        for i in range(0, usable_len, bit_width)
    ]


def bitstream_to_bytes(bitstream: str) -> bytes:
    """Convert a bitstream into ``bytes`` using full 8-bit big-endian chunks."""
    return bytes(bitstream_to_integers(bitstream, bit_width=8))


def compute_sha256_digest(bitstream: str) -> str:
    """Compute a SHA-256 hex fingerprint of a bitstream for data-integrity auditing."""
    cleaned = validate_bitstring(bitstream)
    return hashlib.sha256(cleaned.encode("ascii")).hexdigest()


def utc_timestamp_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def save_json_artifact(payload: dict[str, Any], output_path: str | Path) -> Path:
    """Persist structured experiment metadata or results cleanly as JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=False)
    return path


def load_json_artifact(input_path: str | Path) -> dict[str, Any]:
    """Load a previously saved JSON artifact."""
    path = Path(input_path)
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)
