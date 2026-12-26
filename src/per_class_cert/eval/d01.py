"""D01 Decision wrappers: strategies, expected/replayed gains, budget inverse.

Label order: callers pass ``label_ids`` in the same K_full order used to build
``PilotSummary`` (typically ascending label_id).  Utility rows follow the
evaluable indices of that order.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from ..rand import derive_seed_u64
from ..stats.binomial import k_star, tau
from ..stats.decision import (
    Allocation,
    dp_solve,
    dp_solve_cap,
    inverse_min_budget,
    low_recall,
    near_line,
    near_line_rr,
    random_strategy,
    uniform,
)
from ..stats.finite import hg_pass_prob
from ..stats.predict import PilotSummary
from .replay import final_and_base

STRATEGIES = (
    "uniform",
    "random",
    "near_line",
    "low_recall",
    "near_line_rr",
    "continuous_dp",
    "continuous_jeffreys",
)


def b_by_label(
    allocation: Allocation, label_ids: Sequence[str], eligible: np.ndarray
) -> dict[str, int]:
    """Map allocation rows back to label ids; ineligible labels get b=0."""
    idx = np.flatnonzero(eligible)
    if len(allocation.b) != len(idx):
        raise ValueError("allocation length does not match evaluable classes")
    out = {str(l): 0 for l in label_ids}
    for row, j in enumerate(idx):
        out[str(label_ids[int(j)])] = int(allocation.b[row])
    if sum(out.values()) != allocation.cost:
        raise ValueError("b_by_label cost mismatch")
    return out


def k_by_n(n: int, K_full: int, eligible: np.ndarray) -> dict[int, int] | np.ndarray:
    alpha = 0.025 / K_full
    ks = np.zeros(K_full, dtype=np.int64)
    for j in range(K_full):
        if eligible[j]:
            ks[j] = k_star(int(n), tau(), alpha)
    return ks


def expected_plan(
    pool_N: np.ndarray,
    pool_H: np.ndarray,
    eligible: np.ndarray,
    b: Mapping[str, int],
    label_ids: Sequence[str],
    *,
    m0: int,
    K_full: int,
) -> dict:
    """Finite-pool conditional means for base (m0) and final (m0+b)."""
    alpha = 0.025 / K_full
    s_base = s_final = 0.0
    for j, lid in enumerate(label_ids):
        if not bool(eligible[j]):
            continue
        n_b = int(m0)
        n_f = int(m0) + int(b[str(lid)])
        k_b = k_star(n_b, tau(), alpha)
        k_f = k_star(n_f, tau(), alpha)
        s_base += hg_pass_prob(int(pool_N[j]), int(pool_H[j]), n_b, k_b)
        s_final += hg_pass_prob(int(pool_N[j]), int(pool_H[j]), n_f, k_f)
    return {"S_base": s_base / K_full, "S_final": s_final / K_full, "net": (s_final - s_base) / K_full}


def replay_plan(
    reserve_ids: Mapping[str, Sequence[str]],
    reserve_hits: Mapping[str, bool],
    b: Mapping[str, int],
    label_ids: Sequence[str],
    eligible: np.ndarray,
    *,
    m0: int,
    K_full: int,
    root_seed: int,
    dataset_id: str,
    replicate: int,
    phase: str = "reserve_replay",
) -> dict:
    """Paired replay of a fixed plan against the hidden Reserve inventory."""
    alpha = 0.025 / K_full
    k_final = {}
    k_base = {}
    for lid in reserve_ids:
        n_f = int(m0) + int(b[lid])
        k_final[lid] = k_star(n_f, tau(), alpha)
        k_base[lid] = k_star(int(m0), tau(), alpha)
    ids = {lid: reserve_ids[lid] for lid in reserve_ids}
    return final_and_base(
        ids, reserve_hits, {lid: int(b[lid]) for lid in ids},
        m0=m0, k_final_by_label=k_final, k_base_by_label=k_base,
        root_seed=root_seed, phase=phase, dataset_id=dataset_id,
        role="reserve", replicate=replicate,
    )


def expected_inverse(
    pool_N: np.ndarray,
    pool_H: np.ndarray,
    eligible: np.ndarray,
    label_ids: Sequence[str],
    *,
    m0: int,
    K_full: int,
    target_fraction: float,
) -> dict:
    """Find the smallest exact extra budget whose expected S_final/K >= target."""
    alpha = 0.025 / K_full
    target_count = float(target_fraction) * K_full
    cap = 12 if m0 == 12 else 6
    allowed = np.flatnonzero(eligible)
    N = int(cap) * len(allowed)
    zero_utility = np.zeros((len(allowed), cap + 1), dtype=float)
    best_budget = None
    for budget in range(0, N + 1):
        # Same-cost uniform baseline: ascending-label round robin, cap 12/6.
        a = uniform(zero_utility, budget, cap)
        b = {str(l): 0 for l in label_ids}
        for row, j in enumerate(allowed):
            b[str(label_ids[int(j)])] = int(a.b[row])
        exp = expected_plan(pool_N, pool_H, eligible, b, label_ids, m0=m0, K_full=K_full)
        if exp["S_final"] >= target_fraction:
            best_budget = budget
            break
    if best_budget is None:
        return {"state": "baseline_unreachable", "budget": None, "target_fraction": target_fraction}
    return {"state": "feasible", "budget": best_budget, "target_fraction": target_fraction}


def budget_inverse(
    utility: np.ndarray,
    label_ids: Sequence[str],
    eligible: np.ndarray,
    *,
    K_full: int,
    target_fractions: Sequence[float],
    cap: int = 12,
) -> dict:
    out = {}
    for v in target_fractions:
        target = float(v) * K_full
        res = inverse_min_budget(
            utility, target, cap, structural_limit=float(np.count_nonzero(eligible)), design="primary12"
        )
        out[str(v)] = {
            "state": res.state,
            "budget": res.budget,
            "value": res.value,
            "target": res.target,
            "allocation": None if res.allocation is None else list(res.allocation.b),
        }
    return out


def random_seed_for(
    dataset_id: str, replicate: int, root_seed: int = 20261210
) -> int:
    return derive_seed_u64(root_seed, "random_strategy", dataset_id, "reserve", "__panel__", replicate)
