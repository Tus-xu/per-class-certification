"""M01 Measurement: per-class certification and panel coverage (06 M01).

Primary formal list is Pilot primary12 (primary_index=0).  The 6-item list is
the same random prefix and is descriptive only.  Non-evaluable labels stay in
the K denominator with c=m=0, r_hat missing, passed=0; they are not model
errors.  ``S/K`` is the observed share; ``S/K_e`` the evaluable-subpanel share;
``K_e/K`` is the structural cap.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from scipy.stats import binom

from ..stats.binomial import certify, cp_lower, k_star, tau, zero_hit_upper


@dataclass(frozen=True)
class MeasurementRow:
    label_id: str
    m: int
    c: int
    recall: float | None
    p_value: float | None
    k_star: int | None
    passed: bool
    cp_lower: float | None
    u_if_zero: float | None
    eligible: bool
    status: str  # "evaluable" | "capacity_insufficient" | "zero_support"


@dataclass(frozen=True)
class PanelMeasurement:
    n: int
    k_full: int
    k_eligible: int
    s_obs: int
    s_over_k: float
    s_over_k_e: float
    k_e_over_k: float
    macro_recall: float | None
    rows: tuple[MeasurementRow, ...]


def measure_panel(
    pilot_counts: Mapping[str, tuple[int, int]],
    label_ids: Sequence[str],
    eligible: Mapping[str, bool],
    *,
    tau_value: float | None = None,
    alpha_full_k: float = 0.025,
    n: int = 12,
    k_full: int | None = None,
) -> PanelMeasurement:
    """pilot_counts[label] = (c, m); only evaluable labels should have m>0."""
    tau_v = tau() if tau_value is None else float(tau_value)
    K_full = len(label_ids) if k_full is None else int(k_full)
    if K_full <= 0:
        raise ValueError("K_full must be positive")
    alpha_j = alpha_full_k / K_full
    rows = []
    s_obs = 0
    recalls = []
    for lid in label_ids:
        is_elig = bool(eligible.get(lid, False))
        c, m = pilot_counts.get(lid, (0, 0))
        c, m = int(c), int(m)
        if c < 0 or m < 0 or c > m:
            raise ValueError(f"{lid}: invalid counts c={c}, m={m}")
        if not is_elig:
            status = "zero_support" if m == 0 else "capacity_insufficient"
            rows.append(
                MeasurementRow(lid, m, c, None, None, None, False, None, None, False, status)
            )
            continue
        if m != n:
            raise ValueError(f"{lid}: evaluable class has m={m}, expected n={n}")
        k = k_star(m, tau_v, alpha_j)
        passed = certify(c, m, tau_v, alpha_j)
        p = float(binom.sf(c - 1, m, tau_v)) if m > 0 else None
        row = MeasurementRow(
            label_id=lid,
            m=m,
            c=c,
            recall=(c / m) if m else None,
            p_value=p,
            k_star=k,
            passed=passed,
            cp_lower=cp_lower(c, m, alpha_j),
            u_if_zero=(zero_hit_upper(m, alpha_full_k) if c == 0 else None),
            eligible=True,
            status="evaluable",
        )
        rows.append(row)
        s_obs += int(passed)
        recalls.append(c / m)
    k_e = sum(1 for r in rows if r.eligible)
    s_over_k = s_obs / K_full
    s_over_k_e = (s_obs / k_e) if k_e else 0.0
    return PanelMeasurement(
        n=n,
        k_full=K_full,
        k_eligible=k_e,
        s_obs=s_obs,
        s_over_k=s_over_k,
        s_over_k_e=s_over_k_e,
        k_e_over_k=k_e / K_full,
        macro_recall=(sum(recalls) / len(recalls)) if recalls else None,
        rows=tuple(rows),
    )


def compare_designs(panel6: PanelMeasurement, panel12: PanelMeasurement) -> dict:
    """Descriptive 6→12 changes (new / lost / net); never a formal list."""
    p6 = {r.label_id: r.passed for r in panel6.rows}
    p12 = {r.label_id: r.passed for r in panel12.rows}
    new = sum(1 for lid in p12 if p12[lid] and not p6.get(lid, False))
    lost = sum(1 for lid in p12 if not p12[lid] and p6.get(lid, False))
    return {
        "new": new,
        "lost": lost,
        "net": new - lost,
        "s_obs_6": panel6.s_obs,
        "s_obs_12": panel12.s_obs,
    }
