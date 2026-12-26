"""Group splitting, eligibility and cap-representative selection (protocol 05).

The data-splitting domain is ``tacl-r1`` and is intentionally independent of
the analysis protocol version ``tacl-r1.1``.

Role assignment hashes ``"tacl-r1\\n" + dataset_id + "\\n" + group_id`` (single
LF separators, no trailing newline) with SHA-256 and uses the first 8 bytes as
an unsigned big-endian integer ``x``:

* ``x < 2**62``               -> pilot    (25%)
* ``10*x < 6 * 2**64``        -> target   (35%, i.e. x/2^64 in [.25, .60))
* otherwise                   -> reserve  (40%)

All comparisons are exact integer comparisons; no floating point is used at
the boundaries.
"""
from __future__ import annotations

import hashlib
from typing import Iterable, Mapping, Sequence

from .rand import generator

GROUP_HASH_DOMAIN = "tacl-r1"
PILOT_HASH_BOUNDARY = 2**62
TARGET_HASH_BOUNDARY_NUMERATOR = 6 * 2**64
TARGET_HASH_BOUNDARY_DENOMINATOR = 10

ROLES = ("pilot", "target", "reserve")


def role_from_hash_int(x: int) -> str:
    """Map an unsigned 64-bit hash integer to its group role."""
    if isinstance(x, bool) or not isinstance(x, int):
        raise ValueError(f"hash integer must be an int, got {x!r}")
    if x < 0 or x > 2**64 - 1:
        raise ValueError(f"hash integer out of 64-bit range: {x!r}")
    if x < PILOT_HASH_BOUNDARY:
        return "pilot"
    if TARGET_HASH_BOUNDARY_DENOMINATOR * x < TARGET_HASH_BOUNDARY_NUMERATOR:
        return "target"
    return "reserve"


def group_hash_int(dataset_id: str, group_id: str) -> int:
    """Unsigned big-endian first-8-byte SHA-256 of the role hash input."""
    payload = f"{GROUP_HASH_DOMAIN}\n{dataset_id}\n{group_id}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big")


def assign_role(dataset_id: str, group_id: str) -> str:
    """Assign one group to exactly one role (roles are mutually exclusive)."""
    return role_from_hash_int(group_hash_int(dataset_id, group_id))


def assign_roles_for_dataset(groups: Iterable[str], dataset_id: str) -> dict[str, str]:
    """Assign every group of one dataset; duplicates are rejected."""
    mapping: dict[str, str] = {}
    for group_id in groups:
        if group_id in mapping:
            raise ValueError(f"duplicate group_id: {group_id!r}")
        mapping[group_id] = assign_role(dataset_id, group_id)
    return mapping


def eligible_class(per_role_group_counts: Mapping[str, int]) -> bool:
    """A class is evaluable iff each role has >= 12/24/24 distinct groups."""
    return (
        per_role_group_counts.get("pilot", 0) >= 12
        and per_role_group_counts.get("target", 0) >= 24
        and per_role_group_counts.get("reserve", 0) >= 24
    )


def cap_representatives(
    ordered_ids: Sequence[str], role: str, cap: Mapping[str, int]
) -> list[str]:
    """Take the first ``min(N, cap[role])`` ids of the ordered representative list.

    Role-inference inventory caps are 48/96/96; the selection is data-only and
    cannot be influenced by model outputs.
    """
    limit = cap[role]
    if limit < 0:
        raise ValueError(f"cap for role {role!r} must be non-negative")
    return list(ordered_ids[: min(len(ordered_ids), limit)])


def permuted_prefix(ids: Sequence[str], seed: int, n: int) -> list[str]:
    """Sort ids by UTF-8 bytes, permute without replacement, take ``n`` prefix.

    The same seed therefore yields nested prefixes: the low-resource 6-question
    list is exactly the first 6 of the main 12-question list.
    """
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    ordered = sorted((str(item) for item in ids), key=lambda s: s.encode("utf-8"))
    if n > len(ordered):
        raise ValueError(f"cannot take prefix of {n} from {len(ordered)} ids")
    rng = generator(seed)
    indices = rng.permutation(len(ordered))[:n]
    return [ordered[int(i)] for i in indices]
