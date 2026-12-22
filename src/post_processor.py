"""Classical randomness extraction and post-processing utilities.

In real quantum hardware and noisy simulations, device imperfections such as
asymmetric readout errors or amplitude damping (T1 relaxation toward |0>)
introduce bias into raw measurement bitstreams. Classical post-processing
extractors reduce statistical bias at the cost of output bit-rate compression.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from src.random_utils import validate_bitstring

VON_NEUMANN_LIMITATIONS = (
    "Von Neumann extraction removes static bias only under the assumption of "
    "independent input bits with a stationary (stable) bias p. It does NOT "
    "repair arbitrary bit-to-bit correlations or time-varying drift/errors, and "
    "finite extracted samples are not guaranteed to pass every statistical test."
)


def _clean_binary_or_empty(bitstream: str) -> str:
    """Strip whitespace and validate binary digits while allowing empty strings."""
    cleaned = "".join(str(bitstream).split())
    if any(ch not in ("0", "1") for ch in cleaned):
        raise ValueError(f"Bitstring contains non-binary characters: {bitstream!r}")
    return cleaned


@dataclass(slots=True)
class PostProcessingResult:
    """Container summarizing raw vs. post-processed bitstreams and yield metrics."""

    method: str
    input_bits: int
    output_bits: int
    compression_ratio: float
    bitstream: str
    notes: str
    pairs_examined: int = 0
    pairs_discarded: int = 0
    extraction_efficiency: float = 0.0
    pair_acceptance_rate: float = 0.0
    trailing_unpaired_bits: int = 0
    limitations: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, include_bitstream: bool = True) -> dict[str, Any]:
        """Serialize post-processing metrics and bitstream to a dictionary."""
        payload: dict[str, Any] = {
            "method": self.method,
            "input_bits": self.input_bits,
            "pairs_examined": self.pairs_examined,
            "pairs_discarded": self.pairs_discarded,
            "output_bits": self.output_bits,
            "extraction_efficiency": self.extraction_efficiency,
            "pair_acceptance_rate": self.pair_acceptance_rate,
            "compression_ratio": self.compression_ratio,
            "trailing_unpaired_bits": self.trailing_unpaired_bits,
            "notes": self.notes,
            "limitations": self.limitations,
            "metadata": dict(self.metadata),
        }
        if include_bitstream:
            payload["bitstream"] = self.bitstream
        return payload


def von_neumann_extract(bitstream: str) -> PostProcessingResult:
    """Apply John von Neumann's debiasing extractor over non-overlapping bit pairs.

    Reads consecutive non-overlapping pairs ``(b_{2i}, b_{2i+1})``:
        - ``01`` -> emits ``0``
        - ``10`` -> emits ``1``
        - ``00`` -> discarded
        - ``11`` -> discarded

    Any final odd trailing bit (when ``len(bitstream)`` is odd) does not form a
    complete pair and is left unexamined.

    Metrics:
        - ``pairs_examined = len(cleaned) // 2``
        - ``pairs_discarded = pairs_examined - output_bits``
        - ``extraction_efficiency = output_bits / input_bits`` (theoretical max 0.25
          for unbiased i.i.d. inputs; expected ``p * (1 - p)``)
        - ``pair_acceptance_rate = output_bits / pairs_examined`` (max 0.50;
          expected ``2 * p * (1 - p)``)

    Limitations:
        Removes static bias only under the assumption of independent input bits
        with a stable bias. Does not repair arbitrary correlations or time-varying
        errors.
    """
    cleaned = _clean_binary_or_empty(bitstream)
    input_bits = len(cleaned)
    pairs_examined = input_bits // 2
    usable_len = pairs_examined * 2
    trailing = input_bits - usable_len

    output_chars: list[str] = []
    pair_counts = {"00": 0, "01": 0, "10": 0, "11": 0}

    for i in range(0, usable_len, 2):
        pair = cleaned[i : i + 2]
        pair_counts[pair] += 1
        if pair == "01":
            output_chars.append("0")
        elif pair == "10":
            output_chars.append("1")

    out = "".join(output_chars)
    output_bits = len(out)
    pairs_discarded = pairs_examined - output_bits
    efficiency = (output_bits / input_bits) if input_bits > 0 else 0.0
    acceptance_rate = (output_bits / pairs_examined) if pairs_examined > 0 else 0.0

    return PostProcessingResult(
        method="von_neumann",
        input_bits=input_bits,
        output_bits=output_bits,
        compression_ratio=efficiency,
        bitstream=out,
        notes=(
            "Information-theoretic non-overlapping pair debiasing "
            "(01->0, 10->1, 00/11 discarded)."
        ),
        pairs_examined=pairs_examined,
        pairs_discarded=pairs_discarded,
        extraction_efficiency=efficiency,
        pair_acceptance_rate=acceptance_rate,
        trailing_unpaired_bits=trailing,
        limitations=VON_NEUMANN_LIMITATIONS,
        metadata={"pair_counts": pair_counts},
    )


def xor_parity_fold(bitstream: str, group_size: int = 2) -> PostProcessingResult:
    """Reduce bias by XOR-folding non-overlapping groups of ``group_size`` bits."""
    if group_size < 2:
        raise ValueError(f"group_size must be >= 2, got {group_size}.")
    cleaned = validate_bitstring(bitstream)
    usable_len = (len(cleaned) // group_size) * group_size

    output_chars: list[str] = []
    for i in range(0, usable_len, group_size):
        parity = 0
        for ch in cleaned[i : i + group_size]:
            parity ^= 1 if ch == "1" else 0
        output_chars.append("1" if parity else "0")

    out = "".join(output_chars)
    ratio = len(out) / len(cleaned) if cleaned else 0.0
    return PostProcessingResult(
        method=f"xor_fold_k{group_size}",
        input_bits=len(cleaned),
        output_bits=len(out),
        compression_ratio=ratio,
        bitstream=out,
        notes=f"Fixed-rate {group_size}:1 XOR parity folding.",
        extraction_efficiency=ratio,
    )


def sha256_conditioning(bitstream: str, block_bits: int = 512) -> PostProcessingResult:
    """Condition raw entropy blocks using SHA-256 cryptographic hashing."""
    if block_bits < 256:
        raise ValueError(f"block_bits must be >= 256 for compression, got {block_bits}.")
    cleaned = validate_bitstring(bitstream)
    usable_len = (len(cleaned) // block_bits) * block_bits

    output_chars: list[str] = []
    for i in range(0, usable_len, block_bits):
        chunk = cleaned[i : i + block_bits].encode("ascii")
        digest_bytes = hashlib.sha256(chunk).digest()
        output_chars.append("".join(f"{byte:08b}" for byte in digest_bytes))

    out = "".join(output_chars)
    ratio = len(out) / len(cleaned) if cleaned else 0.0
    return PostProcessingResult(
        method=f"sha256_block_{block_bits}",
        input_bits=len(cleaned),
        output_bits=len(out),
        compression_ratio=ratio,
        bitstream=out,
        notes="Cryptographic SHA-256 block conditioning (256 output bits per block).",
        extraction_efficiency=ratio,
    )
