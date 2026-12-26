"""Deterministic random sub-streams (protocol 05).

A seed is derived by length-prefix encoding the fields
``(root_seed, phase, dataset_id, role, label_id, replicate)`` in that order,
hashing with SHA-256 and interpreting the digest's first **16 bytes** as a
little-endian unsigned integer.  NumPy PCG64 consumes that integer.

The helper name ``derive_seed_u64`` is retained from the implementation plan.
The normative text (05, line 43) specifies 16 bytes little-endian, i.e. a
128-bit value; the plan's ``0..2^64-1`` annotation conflicts with that text
and the spec is authoritative.  The value is therefore in ``0..2^128-1``.
"""
from __future__ import annotations

import hashlib

import numpy as np

from .encoding import length_prefix


def derive_seed_u64(
    root_seed: int,
    phase: str,
    dataset_id: str,
    role: str,
    label_id: str,
    replicate: int,
) -> int:
    """Return the deterministic 128-bit little-endian seed for a sub-stream.

    Field order is normative: root_seed, phase, dataset_id, role, label_id,
    replicate.  Integers are encoded as decimal ASCII by ``length_prefix``.
    """
    payload = length_prefix([root_seed, phase, dataset_id, role, label_id, replicate])
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:16], "little")


def generator(seed: int) -> np.random.Generator:
    """PCG64 generator from an integer seed (no global NumPy state)."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    seed = int(seed)
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    return np.random.Generator(np.random.PCG64(seed))
