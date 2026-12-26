"""Protocol-exact replay prefixes (05 randomization).

For every label the permutation seed is derived independently as
``derive_seed(root_seed, phase, dataset_id, role, label, replicate)`` and a
PCG64 generator permutes that label's inventory ids (sorted by UTF-8 bytes).
A prefix of length n therefore is the same nested prefix for n=6/12 or
m0/m0+b within the same phase/replicate; callers must use the same phase and
replicate for the baseline and the final list.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from ..rand import derive_seed_u64, generator


@dataclass(frozen=True)
class PrefixResult:
    label: str
    n: int
    hits: int
    k: int
    passed: bool


def prefix_pass(
    ids_by_label: Mapping[str, Sequence[str]],
    hits_by_label: Mapping[str, bool],
    n_by_label: Mapping[str, int],
    k_by_label: Mapping[str, int],
    *,
    root_seed: int,
    phase: str,
    dataset_id: str,
    role: str,
    replicate: int,
) -> dict[str, PrefixResult]:
    out: dict[str, PrefixResult] = {}
    for label in sorted(ids_by_label.keys(), key=lambda s: s.encode("utf-8")):
        ids = sorted((str(x) for x in ids_by_label[label]), key=lambda s: s.encode("utf-8"))
        n = int(n_by_label[label])
        k = int(k_by_label[label])
        if n < 0 or n > len(ids):
            raise ValueError(f"{label}: cannot draw {n} from {len(ids)} ids")
        if k < 1:
            raise ValueError(f"{label}: k must be >= 1")
        seed = derive_seed_u64(root_seed, phase, dataset_id, role, label, replicate)
        rng = generator(seed)
        order = rng.permutation(len(ids))[:n]
        hits = 0
        for idx in order:
            iid = ids[int(idx)]
            if iid not in hits_by_label:
                raise KeyError(iid)
            hits += 1 if hits_by_label[iid] else 0
        out[label] = PrefixResult(label, n, hits, k, hits >= k)
    return out


def final_and_base(
    ids_by_label: Mapping[str, Sequence[str]],
    hits_by_label: Mapping[str, bool],
    b_by_label: Mapping[str, int],
    *,
    m0: int,
    k_final_by_label: Mapping[str, int],
    k_base_by_label: Mapping[str, int],
    root_seed: int,
    phase: str,
    dataset_id: str,
    role: str,
    replicate: int,
) -> dict[str, dict]:
    """Paired final (m0+b) vs base (m0) using the same nested prefix per label."""
    labels = sorted(ids_by_label.keys(), key=lambda s: s.encode("utf-8"))
    n_final = {l: int(m0) + int(b_by_label[l]) for l in labels}
    n_base = {l: int(m0) for l in labels}
    finals = prefix_pass(
        ids_by_label, hits_by_label, n_final, k_final_by_label,
        root_seed=root_seed, phase=phase, dataset_id=dataset_id, role=role,
        replicate=replicate,
    )
    bases = prefix_pass(
        ids_by_label, hits_by_label, n_base, k_base_by_label,
        root_seed=root_seed, phase=phase, dataset_id=dataset_id, role=role,
        replicate=replicate,
    )
    rows = {}
    s_base = s_final = 0
    for l in labels:
        f, b = finals[l], bases[l]
        new = int(f.passed and not b.passed)
        lost = int(b.passed and not f.passed)
        rows[l] = {
            "base_pass": b.passed,
            "final_pass": f.passed,
            "new": new,
            "lost": lost,
            "final_hits": f.hits,
            "base_hits": b.hits,
            "final_n": n_final[l],
            "base_n": n_base[l],
        }
        s_base += int(b.passed)
        s_final += int(f.passed)
    return {
        "rows": rows,
        "S_base": s_base,
        "S_final": s_final,
        "new": sum(r["new"] for r in rows.values()),
        "lost": sum(r["lost"] for r in rows.values()),
        "net": s_final - s_base,
    }


def summary(array: np.ndarray) -> dict:
    """Descriptive quantiles of replay passes (research-only)."""
    a = np.asarray(array, dtype=float)
    if a.size == 0:
        raise ValueError("empty replay array")
    return {
        "mean": float(a.mean()),
        "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "q025": float(np.quantile(a, 0.025)),
        "q975": float(np.quantile(a, 0.975)),
        "n": int(a.size),
    }
