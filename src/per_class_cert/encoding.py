"""Canonical length-prefix byte encoding (protocol 05).

Each field is encoded as ``[4-byte unsigned big-endian length][UTF-8 bytes]``
and fields are concatenated in order with no separators.  Text is passed
through unchanged; integers are first rendered as decimal ASCII.
"""
from __future__ import annotations

import hashlib
from typing import Sequence

_MAX_FIELD_BYTES = 2**32 - 1


def _field_bytes(field: str | int) -> bytes:
    if isinstance(field, bool):
        raise TypeError(f"field must be str or int, got bool: {field!r}")
    if isinstance(field, int):
        raw = str(field).encode("utf-8")
    elif isinstance(field, str):
        raw = field.encode("utf-8")
    else:
        raise TypeError(f"field must be str or int, got {type(field).__name__}: {field!r}")
    if len(raw) > _MAX_FIELD_BYTES:
        raise ValueError("field exceeds 4-byte length prefix capacity")
    return len(raw).to_bytes(4, "big") + raw


def length_prefix(fields: Sequence[str | int]) -> bytes:
    """Encode ``fields`` with the normative length-prefix scheme."""
    return b"".join(_field_bytes(field) for field in fields)


def sha256_hex(data: bytes | bytearray | memoryview) -> str:
    """Lower-case hex SHA-256 of ``data``."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"data must be bytes-like, got {type(data).__name__}")
    return hashlib.sha256(bytes(data)).hexdigest()
