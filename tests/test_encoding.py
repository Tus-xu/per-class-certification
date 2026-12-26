"""Task 2: length-prefix encoding tests (05 normative vectors)."""
import hashlib

import pytest

from per_class_cert.encoding import length_prefix, sha256_hex


def test_length_prefix_vector():
    assert length_prefix(["a", "bc"]).hex() == "0000000161000000026263"


def test_length_prefix_sha_vector():
    assert (
        sha256_hex(length_prefix(["a", "bc"]))
        == "b534ce16ac9c8b36823f39a395ce8e0e3c7ad9605b82b5444f18cadacd217a5d"
    )


def test_length_prefix_integers_are_decimal_ascii():
    assert length_prefix([20261210]) == b"\x00\x00\x00\x0820261210"
    assert length_prefix(["20261210"]) == length_prefix([20261210])
    assert length_prefix([0]).hex() == "0000000130"


def test_length_prefix_empty_field():
    assert length_prefix([""]) == b"\x00\x00\x00\x00"
    assert length_prefix([]) == b""


def test_length_prefix_unicode_unchanged():
    assert length_prefix(["é"]).hex() == "00000002c3a9"
    assert length_prefix(["意图"]).hex() == "00000006e6848fe59bbe"


def test_length_prefix_rejects_bad_types():
    with pytest.raises(TypeError):
        length_prefix([1.5])
    with pytest.raises(TypeError):
        length_prefix([b"x"])


def test_sha256_hex_matches_hashlib():
    data = b"abc"
    assert sha256_hex(data) == hashlib.sha256(data).hexdigest()
    assert sha256_hex(bytearray(data)) == hashlib.sha256(data).hexdigest()
