"""D01 integer decision core: utility rows, exact DP, strategies, budget inverse.

Definitions follow 06 D01:

* Utility ``U_j(b) = g_(m0+b)(r_hat_j)`` for an evaluable class; ineligible
  classes carry ``U=0`` and ``b=0`` and are excluded from decision rows.
* Fixed-cost DP: exact multi-choice knapsack with ``Σ b_j = B``; utility ties
  within ``1e-12`` are equal and the lexicographically smallest ``b`` vector
  (labels ascending) wins.
* Budget-cap DP: maximize utility over ``Σ b_j <= B``, then prefer lower cost,
  then the lexicographically smallest vector.
* Budget inverse scans integer budgets upward (the exact-cost frontier is not
  monotone, so binary search is invalid).  Explicit states:
  ``feasible`` / ``structurally_unreachable`` / ``predicted_unreachable`` /
  ``baseline_unreachable`` (uniform baseline, reported separately).
* Utility rows follow the pilot's evaluable classes in ascending label order;
  the same row order is used for label tie-breaks.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Mapping, Sequence

import numpy as np

from .binomial import k_star, power, tau
from .predict import FAMILY_ALPHA, PilotSummary, beta_mixture_tail

DESIGN_PARAMS: Mapping[str, tuple[int, int]] = {
    "primary12": (12, 12),
    "low6": (6, 6),
}
TIER_PLUGIN = "tier3_plugin"
TIER_JEFFREYS = "tier3_jeffreys"
TIE_TOL = 1e-12


@dataclass(frozen=True)
class Allocation:
    """One per-evaluable-class allocation plan."""

    b: tuple[int, ...]
    value: float
    cost: int
    state: str = "ok"  # "ok" | "infeasible"


@dataclass(frozen=True)
class InverseResult:
    """Budget inverse outcome with an explicit state."""

    state: str
    budget: int | None
    value: float | None
    target: float
    max_value: float
    structural_limit: float
    allocation: Allocation | None = None


def _design_params(design: str) -> tuple[int, int]:
    try:
        return DESIGN_PARAMS[design]
    except KeyError:
        raise ValueError(f"unknown design: {design!r}") from None


def _as_utility(utility: np.ndarray) -> np.ndarray:
    U = np.asarray(utility, dtype=float)
    if U.ndim != 2:
        raise ValueError(f"utility must be a 2-D array, got shape {U.shape}")
    if U.shape[1] < 1:
        raise ValueError("utility must have at least one b column")
    if not np.all(np.isfinite(U)):
        raise ValueError("utility must contain only finite values")
    return U


def _validate_budget(budget: int) -> int:
    if isinstance(budget, bool) or not isinstance(budget, int):
        raise ValueError(f"budget must be an int, got {budget!r}")
    if budget < 0:
        raise ValueError(f"budget must be non-negative, got {budget!r}")
    return budget


def _validate_cap(cap: int) -> int:
    if isinstance(cap, bool) or not isinstance(cap, int):
        raise ValueError(f"cap must be an int, got {cap!r}")
    if cap < 0:
        raise ValueError(f"cap must be non-negative, got {cap!r}")
    return cap


def _value_of_allocation(utility: np.ndarray, b: Sequence[int]) -> float:
    U = np.asarray(utility, dtype=float)
    if len(b) != U.shape[0]:
        raise ValueError("allocation length does not match utility rows")
    return float(sum(float(U[j, int(bb)]) for j, bb in enumerate(b)))


@lru_cache(maxsize=8192)
def _utility_probability(n: int, k: int, c: int, m: int, tier: str) -> float:
    if tier == TIER_PLUGIN:
        return power(n, c / m, k)
    return beta_mixture_tail(n, k, c + 0.5, m - c + 0.5)


@lru_cache(maxsize=1024)
def _threshold(n: int, alpha: float) -> int:
    return k_star(n, tau(), alpha)


def build_utility(pilot: PilotSummary, design: str, tier: str) -> np.ndarray:
    """Per-evaluable-class utility rows ``U_j(b) = g_(m0+b)(r_hat_j)``.

    ``design`` selects the confirm base and extra cap: ``primary12`` (m0=12,
    b<=12) or ``low6`` (m0=6, b<=6).  ``tier3_plugin`` uses the pilot rate
    ``c/m``; ``tier3_jeffreys`` replaces the point rate with the Jeffreys
    posterior integral over ``Beta(c+.5, m-c+.5)`` at each n=m0+b (06 D01:
    "replace plug-in probabilities with Jeffreys posterior integrals and run the same DP").
    """
    m0, b_max = _design_params(design)
    if tier not in (TIER_PLUGIN, TIER_JEFFREYS):
        raise ValueError(f"unknown tier for decision utility: {tier!r}")
    alpha = pilot.per_class_alpha()
    counts = list(zip(pilot.c[pilot.eligible].tolist(), pilot.m[pilot.eligible].tolist()))
    thresholds = [_threshold(m0 + b, alpha) for b in range(b_max + 1)]
    return np.asarray([
        [_utility_probability(m0 + b, k, c, m, tier) for b, k in enumerate(thresholds)]
        for c, m in counts
    ], dtype=float).reshape(len(counts), b_max + 1)


def _suffix_table(
    utility: np.ndarray, budget: int, cap: int
) -> tuple[np.ndarray, int]:
    """``G[j,t]`` = best value using classes j..K-1 with exact cost t."""
    U = utility
    k = U.shape[0]
    cap_eff = min(cap, U.shape[1] - 1)
    max_spend = k * cap_eff
    if budget > max_spend:
        raise ValueError(
            f"budget {budget} exceeds structurally reachable spend {max_spend}"
        )
    G = np.full((k + 1, budget + 1), -np.inf, dtype=float)
    G[k, 0] = 0.0
    for j in range(k - 1, -1, -1):
        for b in range(min(cap_eff, budget) + 1):
            # Spending b shifts the exact-cost suffix by b columns.
            np.maximum(G[j, b:], G[j + 1, :budget + 1 - b] + U[j, b], out=G[j, b:])
    return G, cap_eff


def _reconstruct(
    G: np.ndarray, utility: np.ndarray, budget: int, cap_eff: int
) -> tuple[int, ...]:
    """Lexicographically smallest allocation achieving the DP optimum.

    Forward reconstruction: at each class choose the smallest ``b_j`` whose
    value remains within the 1e-12 tie tolerance of the optimal suffix value.
    This makes ``b_1`` (first label) lexicographic priority, as the protocol
    requires; a backward pass would instead maximize the last label.
    """
    k = utility.shape[0]
    remaining = budget
    chosen: list[int] = []
    for j in range(k):
        target = G[j, remaining]
        pick: int | None = None
        for bb in range(min(cap_eff, remaining) + 1):
            nxt = G[j + 1, remaining - bb]
            if nxt == -np.inf:
                continue
            if abs(float(utility[j, bb]) + float(nxt) - float(target)) <= TIE_TOL:
                pick = bb
                break
        if pick is None:  # numerical fallback: closest candidate wins
            best_gap = np.inf
            for bb in range(min(cap_eff, remaining) + 1):
                nxt = G[j + 1, remaining - bb]
                if nxt == -np.inf:
                    continue
                gap = abs(float(utility[j, bb]) + float(nxt) - float(target))
                if gap < best_gap:
                    best_gap = gap
                    pick = bb
        if pick is None:
            raise ValueError("infeasible exact-cost reconstruction")
        chosen.append(int(pick))
        remaining -= int(pick)
    if remaining != 0:
        raise ValueError("reconstruction did not spend the exact budget")
    return tuple(chosen)


def _allocation(utility: np.ndarray, b: Sequence[int], state: str = "ok") -> Allocation:
    b_tuple = tuple(int(x) for x in b)
    return Allocation(
        b=b_tuple,
        value=_value_of_allocation(utility, b_tuple),
        cost=int(sum(b_tuple)),
        state=state,
    )



class DecisionFrontier:
    """Compute the exact-cost DP once for several prespecified budget queries."""

    def __init__(self, utility: np.ndarray, cap: int, max_budget: int | None = None) -> None:
        self._utility = _as_utility(utility).copy()
        cap = _validate_cap(cap)
        per_label = min(cap, self._utility.shape[1] - 1)
        self.max_budget = (
            self._utility.shape[0] * per_label if max_budget is None else _validate_budget(max_budget)
        )
        self._suffix, self._cap = _suffix_table(self._utility, self.max_budget, cap)

    def values(self) -> np.ndarray:
        """Best predicted expected count at each supported exact cost."""
        return self._suffix[0].copy()

    def exact(self, budget: int) -> Allocation:
        budget = self._check_budget(budget)
        b = _reconstruct(self._suffix, self._utility, budget, self._cap)
        return _allocation(self._utility, b)

    def under_cap(self, budget: int) -> Allocation:
        budget = self._check_budget(budget)
        values = self._suffix[0, :budget + 1]
        best_budget = int(np.flatnonzero(values >= values.max() - TIE_TOL)[0])
        return self.exact(best_budget)

    def _check_budget(self, budget: int) -> int:
        budget = _validate_budget(budget)
        if budget > self.max_budget:
            raise ValueError(f"budget {budget} exceeds computed frontier {self.max_budget}")
        return budget


def dp_solve(utility: np.ndarray, budget: int, cap: int) -> Allocation:
    """Exact-cost multi-choice knapsack; requires ``Σ b_j == budget``."""
    U = _as_utility(utility)
    budget = _validate_budget(budget)
    cap = _validate_cap(cap)
    k = U.shape[0]
    cap_eff = min(cap, U.shape[1] - 1)
    if budget > k * cap_eff:
        raise ValueError(
            f"fixed-cost budget {budget} exceeds maximum spend {k * cap_eff}"
        )
    G, cap_eff = _suffix_table(U, budget, cap)
    if not np.isfinite(G[0, budget]):
        raise ValueError(f"fixed-cost budget {budget} is infeasible")
    b = _reconstruct(G, U, budget, cap_eff)
    return _allocation(U, b, "ok")


def dp_solve_cap(utility: np.ndarray, budget: int, cap: int) -> Allocation:
    """Budget-cap knapsack: max utility, then lower cost, then lexicographic."""
    U = _as_utility(utility)
    budget = _validate_budget(budget)
    cap = _validate_cap(cap)
    k = U.shape[0]
    cap_eff = min(cap, U.shape[1] - 1)
    max_spend = min(budget, k * cap_eff)
    G, cap_eff = _suffix_table(U, max_spend, cap)

    best_value = -np.inf
    best_costs: list[tuple[int, float]] = []
    for t in range(max_spend + 1):
        value = float(G[0, t])
        if not np.isfinite(value):
            continue
        if value > best_value + TIE_TOL:
            best_value = value
            best_costs = [(t, value)]
        elif abs(value - best_value) <= TIE_TOL:
            best_costs.append((t, value))
    if not best_costs:
        raise ValueError("no feasible allocation under the budget cap")
    # Lower exact cost wins among utility ties; then lexicographic b vector
    # (the reconstruction at that cost is already lexicographically smallest).
    best_t, best_value = min(best_costs, key=lambda item: item[0])
    b = _reconstruct(G, U, best_t, cap_eff)
    return _allocation(U, b, "ok")


def _spend_sequential(
    utility: np.ndarray, order: Sequence[int], budget: int, cap_eff: int
) -> Allocation:
    U = _as_utility(utility)
    budget = _validate_budget(budget)
    k = U.shape[0]
    if budget > k * cap_eff:
        b = [cap_eff] * k
        return _allocation(U, b, "infeasible")
    b = [0] * k
    remaining = budget
    for idx in order:
        if remaining == 0:
            break
        add = min(cap_eff - b[int(idx)], remaining)
        b[int(idx)] += add
        remaining -= add
    state = "ok" if remaining == 0 else "infeasible"
    return _allocation(U, b, state)


def _spend_round_robin(
    utility: np.ndarray, order: Sequence[int], budget: int, cap_eff: int
) -> Allocation:
    U = _as_utility(utility)
    budget = _validate_budget(budget)
    k = U.shape[0]
    if budget > k * cap_eff:
        b = [cap_eff] * k
        return _allocation(U, b, "infeasible")
    b = [0] * k
    remaining = budget
    while remaining > 0:
        progressed = False
        for idx in order:
            if remaining == 0:
                break
            if b[int(idx)] < cap_eff:
                b[int(idx)] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    state = "ok" if remaining == 0 else "infeasible"
    return _allocation(U, b, state)


def _pilot_columns(
    pilot: PilotSummary, utility: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    U = _as_utility(utility)
    if U.shape[0] != pilot.K_e:
        raise ValueError(
            f"utility has {U.shape[0]} rows but pilot has {pilot.K_e} evaluable classes"
        )
    indices = np.flatnonzero(pilot.eligible)
    c = pilot.c[indices].astype(np.int64)
    m = pilot.m[indices].astype(np.int64)
    rates = c / m
    alpha = pilot.per_class_alpha()
    k_pilot = np.array([_threshold(int(mm), alpha) for mm in m], dtype=np.int64)
    return c, m, rates, k_pilot


def uniform(utility: np.ndarray, budget: int, cap: int) -> Allocation:
    """Ascending-label round robin, skipping classes at the cap."""
    U = _as_utility(utility)
    budget = _validate_budget(budget)
    cap = _validate_cap(cap)
    k = U.shape[0]
    cap_eff = min(cap, U.shape[1] - 1)
    return _spend_round_robin(U, list(range(k)), budget, cap_eff)


def random_strategy(utility: np.ndarray, budget: int, cap: int, seed: int) -> Allocation:
    """Uniformly choose among not-yet-full classes, using the PCG64 sub-flow."""
    from ..rand import generator

    U = _as_utility(utility)
    budget = _validate_budget(budget)
    cap = _validate_cap(cap)
    rng = generator(seed)
    k = U.shape[0]
    cap_eff = min(cap, U.shape[1] - 1)
    if budget > k * cap_eff:
        return _allocation(U, [cap_eff] * k, "infeasible")
    b = [0] * k
    remaining = budget
    while remaining > 0:
        available = [j for j in range(k) if b[j] < cap_eff]
        if not available:
            break
        idx = int(available[int(rng.integers(0, len(available)))])
        b[idx] += 1
        remaining -= 1
    return _allocation(U, b, "ok" if remaining == 0 else "infeasible")


def near_line(pilot: PilotSummary, utility: np.ndarray, budget: int, cap: int) -> Allocation:
    """Order by ``abs(c - k*(m_P))`` ascending (label tie), fill each class."""
    U = _as_utility(utility)
    budget = _validate_budget(budget)
    cap = _validate_cap(cap)
    c, _m, _rates, k_pilot = _pilot_columns(pilot, U)
    if len(c) == 0:
        return _spend_sequential(U, [], budget, min(cap, U.shape[1] - 1))
    order = np.lexsort((np.arange(len(c)), np.abs(c - k_pilot)))
    cap_eff = min(cap, U.shape[1] - 1)
    return _spend_sequential(U, [int(i) for i in order], budget, cap_eff)


def low_recall(pilot: PilotSummary, utility: np.ndarray, budget: int, cap: int) -> Allocation:
    """Order by pilot recall ``c/m`` ascending (label tie), fill each class."""
    U = _as_utility(utility)
    budget = _validate_budget(budget)
    cap = _validate_cap(cap)
    c, _m, rates, _k = _pilot_columns(pilot, U)
    if len(c) == 0:
        return _spend_sequential(U, [], budget, min(cap, U.shape[1] - 1))
    order = np.lexsort((np.arange(len(rates)), rates))
    cap_eff = min(cap, U.shape[1] - 1)
    return _spend_sequential(U, [int(i) for i in order], budget, cap_eff)


def near_line_rr(
    pilot: PilotSummary, utility: np.ndarray, budget: int, cap: int
) -> Allocation:
    """Uncertified classes first by ``k*-c``, certified by ``abs(c-k*)``;
    then round-robin one extra item at a time in that fixed order."""
    U = _as_utility(utility)
    budget = _validate_budget(budget)
    cap = _validate_cap(cap)
    c, _m, _rates, k_pilot = _pilot_columns(pilot, U)
    cap_eff = min(cap, U.shape[1] - 1)
    if len(c) == 0:
        return _spend_round_robin(U, [], budget, cap_eff)
    positions = np.arange(len(c))
    uncertified = np.flatnonzero(c < k_pilot)
    certified = np.flatnonzero(c >= k_pilot)
    order_unc = uncertified[
        np.lexsort((positions[uncertified], (k_pilot - c)[uncertified]))
    ]
    order_cert = certified[
        np.lexsort((positions[certified], np.abs(c - k_pilot)[certified]))
    ]
    order = [int(i) for i in np.concatenate([order_unc, order_cert])]
    return _spend_round_robin(U, order, budget, cap_eff)


# Plan-facing aliases.
uniform_allocation = uniform
random_allocation = random_strategy
near_line_allocation = near_line
low_recall_allocation = low_recall
near_line_rr_allocation = near_line_rr


def structurally_reachable(
    utility: np.ndarray,
    design: str = "primary12",
    alpha: float | None = None,
    tau_rate: float | None = None,
) -> int:
    """Classes with some feasible question count that can certify.

    Literal 06 definition: count classes for which there exists
    ``b in [0, b_max]`` with ``k*(m0+b, tau, alpha) <= m0+b``.  With the
    protocol's per-class alpha every feasible count satisfies this, so the
    value is either 0 or the number of evaluable rows.  ``alpha`` defaults to
    the weakest possible formal per-class level ``.025/K_full`` (K_full=1);
    callers with an actual dataset should pass ``0.025/K_full``.
    """
    U = _as_utility(utility)
    m0, b_max = _design_params(design)
    if alpha is None:
        alpha = FAMILY_ALPHA / 2.0
    alpha = float(alpha)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
    tau_rate = tau() if tau_rate is None else float(tau_rate)
    if not (0.0 <= tau_rate <= 1.0):
        raise ValueError(f"tau_rate must lie in [0, 1], got {tau_rate!r}")
    certifiable = any(
        k_star(m0 + b, tau_rate, alpha) <= m0 + b for b in range(b_max + 1)
    )
    return int(U.shape[0]) if certifiable else 0


def inverse_min_budget(
    utility: np.ndarray,
    target_utility: float,
    cap: int,
    *,
    structural_limit: float | None = None,
    design: str | None = None,
    alpha: float | None = None,
) -> InverseResult:
    """Smallest exact extra budget with ``Σ U >= target_utility``.

    Scans integer budgets from 0 upward over the exact-cost frontier.  On
    failure, classifies as ``structurally_unreachable`` when the target exceeds
    the structural limit (default: number of evaluable classes), else
    ``predicted_unreachable``.
    """
    U = _as_utility(utility)
    cap = _validate_cap(cap)
    target = float(target_utility)
    if not np.isfinite(target):
        raise ValueError(f"target_utility must be finite, got {target_utility!r}")
    k = U.shape[0]
    cap_eff = min(cap, U.shape[1] - 1)
    max_spend = k * cap_eff
    G, _ = _suffix_table(U, max_spend, cap)

    max_value = -np.inf
    found_t: int | None = None
    found_value: float | None = None
    for t in range(max_spend + 1):
        value = float(G[0, t])
        if not np.isfinite(value):
            continue
        if value > max_value:
            max_value = value
        if value >= target:
            found_t = t
            found_value = value
            break

    if structural_limit is None:
        if design is not None:
            structural = float(structurally_reachable(U, design, alpha))
        else:
            structural = float(k)
    else:
        structural = float(structural_limit)

    if found_t is not None:
        b = _reconstruct(G, U, found_t, cap_eff)
        allocation = _allocation(U, b, "ok")
        return InverseResult(
            state="feasible",
            budget=found_t,
            value=found_value,
            target=target,
            max_value=max_value,
            structural_limit=structural,
            allocation=allocation,
        )
    state = "structurally_unreachable" if target > structural else "predicted_unreachable"
    return InverseResult(
        state=state,
        budget=None,
        value=None,
        target=target,
        max_value=max_value,
        structural_limit=structural,
        allocation=None,
    )


def uniform_min_budget(
    utility: np.ndarray, target_utility: float, cap: int
) -> InverseResult:
    """First integer budget at which the uniform strategy reaches the target."""
    U = _as_utility(utility)
    cap = _validate_cap(cap)
    target = float(target_utility)
    if not np.isfinite(target):
        raise ValueError(f"target_utility must be finite, got {target_utility!r}")
    k = U.shape[0]
    cap_eff = min(cap, U.shape[1] - 1)
    max_spend = k * cap_eff
    max_value = -np.inf
    for t in range(0, max_spend + 1):
        a = uniform(U, t, cap)
        if a.value > max_value:
            max_value = a.value
        if a.value >= target:
            return InverseResult(
                state="feasible",
                budget=t,
                value=a.value,
                target=target,
                max_value=max_value,
                structural_limit=float(k),
                allocation=a,
            )
    return InverseResult(
        state="baseline_unreachable",
        budget=None,
        value=None,
        target=target,
        max_value=max_value,
        structural_limit=float(k),
        allocation=None,
    )
