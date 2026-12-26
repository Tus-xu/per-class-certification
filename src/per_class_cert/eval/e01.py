"""E01 Estimation: three-tier target predictions and finite-pool references.

Panel values are in class units over the frozen K_full universe:
``predicted_classes = sum_j p_j`` where ineligible classes have p=0.  The
target reference is the 06/07 finite-pool conditional mean of the *original
binomial threshold*: ``sum_j hypergeom_pass(N_T,H_T,n,k_j) / K_full``.  It is
not a new hypergeometric certification line and not the unknown-population V.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from ..stats.binomial import k_star, tau
from ..stats.finite import hg_pass_prob
from ..stats.predict import (
    PilotSummary,
    prediction_interval,
    tier1,
    tier2,
    tier3_jeffreys,
    tier3_plugin,
)


@dataclass(frozen=True)
class TargetPool:
    N: np.ndarray  # per-label target inventory size
    H: np.ndarray  # per-label correct hits in the target inventory
    eligible: np.ndarray

    def __post_init__(self) -> None:
        N = np.asarray(self.N, dtype=np.int64)
        H = np.asarray(self.H, dtype=np.int64)
        eligible = np.asarray(self.eligible, dtype=bool)
        if not (len(N) == len(H) == len(eligible)):
            raise ValueError("N, H and eligible must have the same length")
        if np.any(N < 0) or np.any(H < 0) or np.any(H > N):
            raise ValueError("invalid inventory N/H")
        object.__setattr__(self, "N", N)
        object.__setattr__(self, "H", H)
        object.__setattr__(self, "eligible", eligible)


def k_by_label(target_n: int, K_full: int, eligible: np.ndarray) -> np.ndarray:
    alpha = 0.025 / K_full
    ks = np.zeros(K_full, dtype=np.int64)
    for j in range(K_full):
        if eligible[j]:
            ks[j] = k_star(target_n, tau(), alpha)
    return ks


def tier_predictions(
    pilot: PilotSummary, target_n: int, tiers: Sequence[str] = ("tier1", "tier2", "tier3", "jeffreys")
) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if "tier1" in tiers:
        out["tier1"] = {"p": tier1(pilot, target_n), "status": "ok"}
    if "tier2" in tiers:
        p, info = tier2(pilot, target_n)
        out["tier2"] = {"p": p, "status": info.status, "fit": info}
    if "tier3" in tiers:
        out["tier3"] = {"p": tier3_plugin(pilot, target_n), "status": "ok"}
    if "jeffreys" in tiers:
        out["jeffreys"] = {"p": tier3_jeffreys(pilot, target_n), "status": "ok"}
    return out


def predicted_count(p: np.ndarray) -> float:
    return float(np.sum(np.asarray(p, dtype=float)))


def target_expected_count(pool: TargetPool, target_n: int, k_by: np.ndarray, K_full: int) -> float:
    total = 0.0
    for j in range(K_full):
        if pool.eligible[j]:
            total += hg_pass_prob(int(pool.N[j]), int(pool.H[j]), target_n, int(k_by[j]))
    return total / K_full


def no_change_count(pilot_s_obs: int, K_full: int) -> float:
    """Same-design pilot S/K predicts both target designs; increment is 0."""
    return float(pilot_s_obs) * K_full / K_full


@dataclass(frozen=True)
class ErrorMetrics:
    n: int
    bias: float
    mae: float
    rmse: float
    direction: int  # +1 / 0 / -1 for increments; 0 for absolute errors


def error_metrics(pred: Sequence[float], ref: Sequence[float]) -> ErrorMetrics:
    p = np.asarray(pred, dtype=float)
    r = np.asarray(ref, dtype=float)
    if p.shape != r.shape or p.ndim != 1:
        raise ValueError("pred and ref must be same-length 1D sequences")
    if p.size == 0:
        raise ValueError("empty error set")
    e = p - r
    return ErrorMetrics(int(p.size), float(e.mean()), float(np.abs(e).mean()), float(np.sqrt((e * e).mean())), 0)


def increment_metrics(
    pred24: Sequence[float], pred12: Sequence[float], ref24: Sequence[float], ref12: Sequence[float]
) -> ErrorMetrics:
    p = np.asarray(pred24, float) - np.asarray(pred12, float)
    r = np.asarray(ref24, float) - np.asarray(ref12, float)
    if p.shape != r.shape:
        raise ValueError("increment shapes differ")
    e = p - r
    direction = 0
    if p.size:
        direction = 1 if np.median(e) > 0 else (-1 if np.median(e) < 0 else 0)
    return ErrorMetrics(int(p.size), float(e.mean()), float(np.abs(e).mean()), float(np.sqrt((e * e).mean())), direction)


def brier(p: np.ndarray, observed_pass: np.ndarray, eligible: np.ndarray) -> float:
    p = np.asarray(p, float)[eligible]
    y = np.asarray(observed_pass, float)[eligible]
    if p.size == 0:
        return float("nan")
    return float(np.mean((p - y) ** 2))


def panel_interval(p: np.ndarray, q: float = 0.95) -> tuple[int, int]:
    """Discrete quantile interval of the independent Bernoulli-sum panel."""
    return prediction_interval(p, q)


def finite_pool_available(pool: TargetPool) -> bool:
    """A complete target inventory is required for the exact finite reference."""
    return bool(np.all(pool.N >= 0)) and bool(np.all(pool.H >= 0)) and bool(np.all(pool.H <= pool.N))
