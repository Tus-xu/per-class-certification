"""Finite-inventory reference for the original binomial rule (06 E01, 07 §1).

For a known hidden finite pool ``(N, H)`` and a uniform draw of ``n`` items
without replacement, the conditional mean pass probability of the *original*
binomial certification threshold ``k`` is::

    hypergeom.sf(k - 1, N, H, n)

This is an empirical reference for the fixed known inventory -- it is not a
hypergeometric certification line, not a replacement for the binomial theory,
and not the unknown deployment-population ``V``.  Degenerate cases:

* ``k > n``           -> 0 (cannot reach the threshold),
* ``N == n``          -> deterministic ``1{H >= k}``,
* incomplete pools    -> not computed (callers must mark the cell unavailable).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.stats import hypergeom

from ..rand import generator


def _require_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return value


def hg_pass_prob(N: int, H: int, n: int, k: int) -> float:
    """``Pr[C >= k | draw n without replacement from pool (N, H)]``."""
    N = _require_int(N, "N")
    H = _require_int(H, "H")
    n = _require_int(n, "n")
    k = _require_int(k, "k", minimum=1)
    if H > N:
        raise ValueError(f"H={H} exceeds N={N}")
    if n > N:
        raise ValueError(f"n={n} exceeds pool size N={N}")
    if k > n:
        return 0.0
    if N == n:
        return 1.0 if H >= k else 0.0
    return float(hypergeom.sf(k - 1, N, H, n))


def conditional_target_expectation(
    N_T: Mapping[str, int],
    H_T: Mapping[str, int],
    n: int,
    k_by_label: Mapping[str, int],
) -> float:
    """Panel mean ``Σ_j hg_pass_prob(N_T[j], H_T[j], n, k_j) / K``.

    ``K`` is the number of labels supplied; callers pass the full frozen panel
    (evaluable classes with valid complete inventories).
    """
    if not isinstance(N_T, Mapping):
        raise ValueError("N_T must be a mapping")
    labels = list(N_T.keys())
    if not labels:
        raise ValueError("N_T must not be empty")
    total = 0.0
    for label in labels:
        total += hg_pass_prob(int(N_T[label]), int(H_T[label]), n, int(k_by_label[label]))
    return total / len(labels)


def permutation_prefix_replay(
    ids_by_label: Mapping[str, Sequence[str]],
    hits_by_label: Mapping[str, bool],
    n: int,
    k: int | Mapping[str, int],
    seed: int,
) -> np.ndarray:
    """Shared-permutation replay: one fixed permutation per label, prefix of n.

    Label order is canonical (UTF-8 byte ascending) and each label's
    ``instance_id`` list is sorted by UTF-8 bytes before the permutation, so
    the same seed always yields the same nested prefixes.  Returns one boolean
    pass indicator per label in canonical label order.
    """
    n = _require_int(n, "n")
    if not isinstance(ids_by_label, Mapping):
        raise ValueError("ids_by_label must be a mapping")
    labels = sorted(ids_by_label.keys(), key=lambda s: s.encode("utf-8"))
    k_is_mapping = isinstance(k, Mapping)
    if not k_is_mapping:
        k = _require_int(k, "k", minimum=1)

    rng = generator(seed)
    results: list[bool] = []
    for label in labels:
        ids = sorted((str(item) for item in ids_by_label[label]), key=lambda s: s.encode("utf-8"))
        if n > len(ids):
            raise ValueError(f"cannot draw {n} without replacement from {len(ids)} ids")
        order = rng.permutation(len(ids))[:n]
        count = 0
        for index in order:
            item = ids[int(index)]
            if item not in hits_by_label:
                raise KeyError(item)
            count += 1 if hits_by_label[item] else 0
        threshold = int(k[label]) if k_is_mapping else int(k)
        if threshold < 1:
            raise ValueError(f"k must be >= 1 for label {label!r}")
        results.append(count >= threshold)
    return np.asarray(results, dtype=bool)
