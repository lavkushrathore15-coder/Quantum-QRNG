"""Unit tests for RandomBitstreamConsumer bounded integer and hex token utilities."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from src.post_processor import von_neumann_extract
from src.quantum_backend import generate_quantum_bits
from src.random_utils import (
    InsufficientBitsError,
    RandomBitstreamConsumer,
    RandomUtility,
)


def test_alias_and_no_modulo_or_python_random_fallback_in_consumer() -> None:
    """Verify alias identity and inspect AST to confirm no random fallback or modulo mapping."""
    assert RandomUtility is RandomBitstreamConsumer

    src_path = Path(__file__).resolve().parent.parent / "src" / "random_utils.py"
    source_text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source_text)

    # Ensure Python random / secrets modules are never imported in random_utils.py
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported = {alias.name for alias in node.names}
            assert "random" not in imported
            assert "secrets" not in imported
        elif isinstance(node, ast.ImportFrom):
            assert node.module not in ("random", "secrets")

    # Verify next_int_detailed does not use the modulo operator (%)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "next_int_detailed":
            for sub in ast.walk(node):
                assert not isinstance(sub, ast.Mod), (
                    "Modulo operator must not be used in rejection-sampled integer generation"
                )


def test_rejection_sampling_discards_out_of_range_candidates_without_modulo() -> None:
    """Verify out-of-range bits are rejected and re-drawn cleanly."""
    # Range [1, 3] has span=3 -> k=2 bits per attempt; valid candidates are 00(0), 01(1), 10(2).
    # Candidate '11' (3) is out of range and must be rejected (NOT mapped via 3 % 3 == 0!).
    # Bitstream: "11" (reject) + "10" (accept -> 1 + 2 = 3) + "1" (leftover).
    consumer = RandomBitstreamConsumer("11101", source_type="simulator")
    draw = consumer.next_int_detailed(1, 3)

    assert draw.value == 3
    assert draw.bits_per_attempt == 2
    assert draw.attempts == 2
    assert draw.rejected_candidates == 1
    assert draw.bits_consumed == 4
    assert consumer.remaining_bits == 1
    assert consumer.total_rejected_candidates == 1


@pytest.mark.parametrize(
    "minimum,maximum",
    [
        (0, 1),
        (1, 6),
        (1, 100),
        (10, 25),
        (-10, -1),
        (-50, 50),
        (-1000, 1000),
    ],
)
def test_bounded_integer_ranges_positive_and_negative(minimum: int, maximum: int) -> None:
    """Verify bounded integers stay strictly within [minimum, maximum] inclusive."""
    qrng = generate_quantum_bits(num_bits=2048, num_qubits=8, seed_simulator=77)
    consumer = RandomBitstreamConsumer(qrng.bitstream, source_type="simulator")
    values = consumer.generate_integers(minimum, maximum, count=25)

    assert len(values) == 25
    assert all(isinstance(v, int) and not isinstance(v, bool) for v in values)
    assert all(minimum <= v <= maximum for v in values)


@pytest.mark.parametrize("bound", [0, 42, -7, 999])
def test_minimum_equal_to_maximum(bound: int) -> None:
    """Verify [a, a] always returns a without consuming entropy bits."""
    consumer = RandomBitstreamConsumer("0101", source_type="simulator")
    draw = consumer.next_int_detailed(bound, bound)
    assert draw.value == bound
    assert draw.bits_consumed == 0
    assert consumer.remaining_bits == 4

    # Even an exhausted buffer can deterministically satisfy [a, a] (0 bits of entropy needed).
    empty_consumer = RandomBitstreamConsumer("", source_type="simulator")
    assert empty_consumer.next_int(bound, bound) == bound


def test_insufficient_bits_reported_explicitly_without_fallback() -> None:
    """Verify explicit InsufficientBitsError when bits run out during int or token draws."""
    # Empty bitstream fails immediately with exact shortage report.
    empty = RandomBitstreamConsumer("", source_type="simulator")
    with pytest.raises(InsufficientBitsError) as exc_int:
        empty.next_int(1, 6)
    assert exc_int.value.bits_required == 3
    assert exc_int.value.bits_remaining == 0

    with pytest.raises(InsufficientBitsError) as exc_hex:
        empty.next_hex_token(token_length=4)
    assert exc_hex.value.bits_required == 16
    assert exc_hex.value.bits_remaining == 0

    # Rejection sampling exhausting buffer mid-draw reports rejected attempts + exact shortage.
    # For [1, 3] (k=2), "111" rejects first "11" and leaves 1 bit < 2 required.
    short = RandomBitstreamConsumer("111", source_type="simulator")
    with pytest.raises(InsufficientBitsError) as exc_mid:
        short.next_int(1, 3)
    assert exc_mid.value.bits_required == 2
    assert exc_mid.value.bits_remaining == 1
    assert exc_mid.value.rejected_attempts == 1
    assert short.remaining_bits == 1  # No silent fallback happened.


@pytest.mark.parametrize("token_length", [1, 4, 8, 16, 32])
def test_hex_token_lengths_and_provenance_labeling(token_length: int) -> None:
    """Verify configurable hex lengths, exact nibble conversion, and simulator/QPU labels."""
    # Exact deterministic bit pattern: repeating "10100101" -> "a5" per byte
    bits = ("10100101" * 16)[: token_length * 4]
    sim_consumer = RandomBitstreamConsumer(bits, source_type="simulator")
    sim_tok = sim_consumer.next_hex_token(token_length=token_length)

    assert len(sim_tok.token) == token_length
    assert sim_tok.token_length == token_length
    assert sim_tok.bits_consumed == token_length * 4
    assert int(sim_tok.token, 16) == int(bits, 2)
    assert sim_tok.source_kind == "simulator"
    assert sim_tok.is_simulated is True
    assert sim_tok.is_physically_quantum_secure is False
    assert "not physically quantum-secure" in sim_tok.provenance_label.lower()
    assert "simulator" in sim_tok.security_notice.lower()
    assert sim_consumer.remaining_bits == 0

    # Uppercase + real_qpu provenance check
    qpu_consumer = RandomBitstreamConsumer(bits, source_type="real_qpu", was_debiased=True)
    qpu_tok = qpu_consumer.next_hex_token(token_length=token_length, uppercase=True)
    assert qpu_tok.token == sim_tok.token.upper()
    assert qpu_tok.source_kind == "real_qpu"
    assert qpu_tok.is_simulated is False
    assert qpu_tok.was_debiased is True
    assert "real qpu" in qpu_tok.provenance_label.lower()


def test_invalid_inputs_raise_meaningful_errors() -> None:
    """Verify strict validation on bitstream types, characters, bounds, lengths, and source."""
    with pytest.raises(TypeError):
        RandomBitstreamConsumer(101010)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="non-binary"):
        RandomBitstreamConsumer("010210")

    with pytest.raises(ValueError, match="Unsupported source_type"):
        RandomBitstreamConsumer("0101", source_type="unknown_rng")

    consumer = RandomBitstreamConsumer("01010101" * 8, source_type="simulator")

    with pytest.raises(ValueError, match="cannot exceed maximum"):
        consumer.next_int(10, 5)

    for bad_bound in (True, False, 1.5, "5"):
        with pytest.raises(TypeError):
            consumer.next_int(bad_bound, 10)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            consumer.next_int(0, bad_bound)  # type: ignore[arg-type]

    for bad_len in (0, -3):
        with pytest.raises(ValueError):
            consumer.next_hex_token(token_length=bad_len)

    for bad_len_type in (True, 4.5, "8"):
        with pytest.raises(TypeError):
            consumer.next_hex_token(token_length=bad_len_type)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        consumer.generate_integers(1, 6, count=0)

    with pytest.raises(ValueError):
        consumer.generate_hex_tokens(token_length=8, count=0)


def test_separated_data_flow_quantum_debiasing_utility() -> None:
    """Verify full separated pipeline: quantum generation -> debiasing -> utility formatting."""
    # 1. Quantum generation (simulated)
    quantum_res = generate_quantum_bits(num_bits=4096, num_qubits=8, seed_simulator=2026)

    # 2. Optional debiasing
    debiased = von_neumann_extract(quantum_res.bitstream)
    assert debiased.output_bits > 200

    # 3. Utility formatting
    consumer = RandomBitstreamConsumer(
        debiased.bitstream,
        source_type="simulator" if quantum_res.is_simulated else "real_qpu",
        was_debiased=True,
    )
    ints = consumer.generate_integers(-20, 20, count=10)
    token = consumer.next_hex_token(token_length=16)

    assert len(ints) == 10
    assert all(-20 <= val <= 20 for val in ints)
    assert len(token.token) == 16
    assert token.was_debiased is True
    assert token.is_simulated is True
    assert token.is_physically_quantum_secure is False
