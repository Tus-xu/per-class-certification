"""Task 2: deterministic PCG64 sub-stream derivation tests.

Spec 05 line 43: the seed integer is the SHA-256 digest's first **16 bytes**
interpreted little-endian.  The plan's interface annotation called it
``derive_seed_u64`` with a 0..2^64 range, but both the normative spec and the
protocol specifies 16 bytes little-endian,
i.e. a 128-bit integer.  The literal reading is implemented and frozen here.
"""
import hashlib
import struct

import numpy as np
import pytest

from per_class_cert.encoding import length_prefix
from per_class_cert.rand import derive_seed_u64, generator

# Frozen with an independent one-off script (hashlib only, no tacl4 imports):
# length_prefix([20261210, "primary", "CLINC150", "pilot", "alarm", 0])
# sha256 = 1651db5042deb2fafb18a584d7b426358cbf425e41f8fdf27590625f423572da
EXPECTED_SEED = 70650058966060074622941885862371873046


def _independent_length_prefix(fields) -> bytes:
    out = b""
    for field in fields:
        raw = str(field).encode("utf-8")
        out += struct.pack(">I", len(raw)) + raw
    return out


def test_seed_frozen_value():
    seed = derive_seed_u64(20261210, "primary", "CLINC150", "pilot", "alarm", 0)
    assert seed == EXPECTED_SEED
    assert 0 <= seed < 2**128


def test_seed_little_endian_first_16_bytes():
    fields = [20261210, "primary", "CLINC150", "pilot", "alarm", 0]
    digest = hashlib.sha256(_independent_length_prefix(fields)).digest()
    expected = int.from_bytes(digest[:16], "little")
    assert derive_seed_u64(*fields) == expected
    # A big-endian reading would be a different integer.
    assert int.from_bytes(digest[:16], "big") != expected


def test_seed_field_order_is_normative():
    fields = [20261210, "primary", "CLINC150", "pilot", "alarm", 0]
    shuffled = [20261210, "primary", "CLINC150", "alarm", "pilot", 0]
    assert derive_seed_u64(*fields) != derive_seed_u64(*shuffled)


def test_seed_replicate_changes_seed():
    base = derive_seed_u64(20261210, "pilot_replay", "CLINC150", "pilot", "alarm", 1)
    other = derive_seed_u64(20261210, "pilot_replay", "CLINC150", "pilot", "alarm", 2)
    assert base != other


def test_generator_is_deterministic_pcg64():
    seed = derive_seed_u64(20261210, "primary", "CLINC150", "pilot", "alarm", 0)
    g1 = generator(seed)
    g2 = generator(seed)
    assert isinstance(g1.bit_generator, np.random.PCG64)
    assert g1.integers(0, 2**32, size=8).tolist() == g2.integers(0, 2**32, size=8).tolist()


def test_generator_ignores_global_numpy_state():
    seed = 12345
    np.random.seed(999)
    a = generator(seed).random(5)
    np.random.seed(1)
    b = generator(seed).random(5)
    assert np.array_equal(a, b)


def test_bad_seed_rejected():
    with pytest.raises(ValueError):
        generator(-1)


def test_integer_fields_match_string_fields_for_seed():
    assert derive_seed_u64(7, "p", "d", "r", "l", 0) == derive_seed_u64(
        "7", "p", "d", "r", "l", "0"
    )
