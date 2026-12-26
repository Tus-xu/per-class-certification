"""Task 7: utility construction, exact multi-choice knapsack, strategies,
budget inverse and structural reachability."""
import itertools

import numpy as np
import pytest
from scipy.stats import betabinom, binom

from per_class_cert.stats.binomial import k_star, tau
from per_class_cert.stats.decision import (
    Allocation,
    InverseResult,
    build_utility,
    dp_solve,
    dp_solve_cap,
    inverse_min_budget,
    low_recall,
    near_line,
    near_line_rr,
    random_strategy,
    structurally_reachable,
    uniform,
    uniform_min_budget,
    _value_of_allocation,
)
from per_class_cert.stats.predict import PilotSummary

ALPHA_150 = 0.025 / 150


def _pilot(c, m, n_full=150):
    c_arr = np.zeros(n_full, dtype=np.int64)
    m_arr = np.zeros(n_full, dtype=np.int64)
    eligible = np.zeros(n_full, dtype=bool)
    c_arr[: len(c)] = c
    m_arr[: len(m)] = m
    eligible[: len(c)] = True
    return PilotSummary(c=c_arr, m=m_arr, eligible=eligible)


def test_build_utility_plugin_primary12():
    p = _pilot([3, 6, 7], [12, 12, 12])
    U = build_utility(p, "primary12", "tier3_plugin")
    assert U.shape == (3, 13)
    rates = [3 / 12, 6 / 12, 7 / 12]
    for j, rate in enumerate(rates):
        for b in range(13):
            n = 12 + b
            k = k_star(n, tau(), ALPHA_150)
            expected = binom.sf(k - 1, n, rate)
            assert U[j, b] == pytest.approx(expected, abs=1e-15)


def test_build_utility_low6_and_ineligible_rows():
    p = _pilot([3, 6, 7], [12, 12, 12])
    U = build_utility(p, "low6", "tier3_plugin")
    assert U.shape == (3, 7)
    for b in range(7):
        n = 6 + b
        k = k_star(n, tau(), ALPHA_150)
        assert U[0, b] == pytest.approx(binom.sf(k - 1, n, 0.25), abs=1e-15)
    assert build_utility(_pilot([], []), "primary12", "tier3_plugin").shape == (0, 13)


def test_build_utility_jeffreys_uses_posterior_integral():
    p = _pilot([0, 3], [12, 12])
    U = build_utility(p, "primary12", "tier3_jeffreys")
    k12 = k_star(12, tau(), ALPHA_150)
    assert U[0, 0] == pytest.approx(betabinom.sf(k12 - 1, 12, 0.5, 12.5), abs=1e-10)
    assert U[1, 0] == pytest.approx(betabinom.sf(k12 - 1, 12, 3.5, 9.5), abs=1e-10)
    k24 = k_star(24, tau(), ALPHA_150)
    assert U[0, 12] == pytest.approx(betabinom.sf(k24 - 1, 24, 0.5, 12.5), abs=1e-10)


def test_build_utility_argument_validation():
    p = _pilot([3], [12])
    with pytest.raises(ValueError):
        build_utility(p, "nope", "tier3_plugin")
    with pytest.raises(ValueError):
        build_utility(p, "primary12", "tier1_mean")


def _enum_fixed(U, B, cap):
    k = U.shape[0]
    ce = min(cap, U.shape[1] - 1)
    for b in itertools.product(range(ce + 1), repeat=k):
        if sum(b) == B:
            yield b


def _all_values(U, cap, B):
    k = U.shape[0]
    ce = min(cap, U.shape[1] - 1)
    out = []
    for b in itertools.product(range(ce + 1), repeat=k):
        if sum(b) <= B:
            out.append((_value_of_allocation(U, b), sum(b), b))
    return out


def test_dp_solve_matches_bruteforce():
    rng = np.random.default_rng(7)
    U = rng.random((4, 7))
    for B in range(13):
        a = dp_solve(U, B, 6)
        assert isinstance(a, Allocation)
        assert sum(a.b) == B
        assert a.cost == B
        best = max(_value_of_allocation(U, b) for b in _enum_fixed(U, B, 6))
        assert a.value == pytest.approx(best, abs=1e-12)
        assert a.value == pytest.approx(_value_of_allocation(U, a.b), abs=1e-15)


def test_dp_solve_cap_matches_bruteforce():
    rng = np.random.default_rng(11)
    U = rng.random((4, 7))
    for B in range(13):
        a = dp_solve_cap(U, B, 6)
        vals = _all_values(U, 6, B)
        best_val = max(v for v, _c, _b in vals)
        candidates = [(c, b) for v, c, b in vals if abs(v - best_val) <= 1e-12]
        min_cost = min(c for c, _b in candidates)
        expected_b = min(b for c, b in candidates if c == min_cost)
        assert a.cost == min_cost
        assert a.value == pytest.approx(best_val, abs=1e-12)
        assert a.b == expected_b


def test_dp_tie_lexicographic_smallest():
    U = np.zeros((3, 3))
    a = dp_solve(U, 2, 2)
    assert a.b == (0, 0, 2)
    assert a.value == 0.0


def test_dp_near_tie_within_tolerance_is_lexicographic():
    U = np.array([[0.5, 0.5], [0.5, 0.5 + 5e-13]], dtype=float)
    a = dp_solve(U, 1, 1)
    # Values differ by only 5e-13 (<=1e-12), so they are tied; the
    # lexicographically smallest b vector wins.
    assert a.b == (0, 1)


def test_dp_cap_prefers_higher_value_then_lower_cost():
    U = np.array([[0.6, 0.6], [0.6, 0.6]])
    a = dp_solve_cap(U, 1, 1)
    assert a.b == (0, 0)
    assert a.cost == 0
    assert a.value == pytest.approx(1.2)

    U2 = np.array([[0.1, 0.9], [0.1, 0.1]])
    a2 = dp_solve_cap(U2, 1, 1)
    assert a2.b == (1, 0)
    assert a2.value == pytest.approx(1.0)


def test_dp_argument_validation():
    U = np.zeros((2, 3))
    with pytest.raises(ValueError):
        dp_solve(U, -1, 1)
    with pytest.raises(ValueError):
        dp_solve(U, 5, 1)  # max spend is 2
    with pytest.raises(ValueError):
        dp_solve(U, 1, -1)
    with pytest.raises(ValueError):
        dp_solve(U.ravel(), 1, 1)
    assert dp_solve(np.zeros((0, 3)), 0, 1).b == ()


def test_inverse_scans_upward_and_nonmonotone_frontier():
    # Exact-cost frontier F(t) = [0, .9, .3] is non-monotone: a binary search
    # over cost would be invalid; the first feasible budget is 1.
    U = np.array([[0.0, 0.9, 0.3]])
    r = inverse_min_budget(U, 0.8, 2)
    assert isinstance(r, InverseResult)
    assert r.state == "feasible"
    assert r.budget == 1
    assert r.value == pytest.approx(0.9)
    assert r.allocation.b == (1,)

    r0 = inverse_min_budget(U, 0.0, 2)
    assert r0.state == "feasible" and r0.budget == 0


def test_inverse_two_class_frontier():
    U = np.array([[0.0, 0.3], [0.0, 0.3]])
    r = inverse_min_budget(U, 0.5, 2)
    assert r.state == "feasible"
    assert r.budget == 2
    assert r.value == pytest.approx(0.6)


def test_inverse_unreachable_states():
    U = np.zeros((2, 3))
    structural = inverse_min_budget(U, 2.5, 2)
    assert structural.state == "structurally_unreachable"
    assert structural.budget is None and structural.value is None

    predicted = inverse_min_budget(U, 1.5, 2)
    assert predicted.state == "predicted_unreachable"
    assert predicted.budget is None

    Ucap0 = np.zeros((2, 1))
    assert inverse_min_budget(Ucap0, 0.1, 0).state == "predicted_unreachable"


def test_structurally_reachable():
    U = np.zeros((3, 13))
    assert structurally_reachable(U, "primary12", ALPHA_150) == 3
    assert structurally_reachable(U, "low6", ALPHA_150) == 3
    # A per-class level so strict that even 24 questions cannot certify.
    assert structurally_reachable(U, "primary12", 1e-30) == 0
    assert structurally_reachable(np.zeros((0, 13)), "primary12", ALPHA_150) == 0


def test_uniform_strategy():
    p = _pilot([7, 5, 6], [12, 12, 12])
    U = build_utility(p, "primary12", "tier3_plugin")
    a = uniform(U, 4, 2)
    assert a.b == (2, 1, 1)
    assert a.cost == 4
    assert a.value == pytest.approx(_value_of_allocation(U, a.b))
    assert uniform(U, 0, 2).b == (0, 0, 0)
    infeasible = uniform(U, 7, 2)  # max spend is 6
    assert infeasible.state == "infeasible"
    assert infeasible.cost == 6


def test_random_strategy_deterministic_and_capped():
    p = _pilot([7, 5, 6], [12, 12, 12])
    U = build_utility(p, "primary12", "tier3_plugin")
    a = random_strategy(U, 4, 2, seed=99)
    b = random_strategy(U, 4, 2, seed=99)
    assert a.b == b.b
    assert a.cost == 4
    assert max(a.b) <= 2
    assert a.value == pytest.approx(_value_of_allocation(U, a.b))


def test_near_line_strategy_per_class_threshold():
    p = _pilot([7, 5, 6], [12, 12, 12])
    U = build_utility(p, "primary12", "tier3_plugin")
    # k*(12)=7; distances 0,2,1 -> order (0, 2, 1); fill to cap 2.
    a = near_line(p, U, 4, 2)
    assert a.b == (2, 0, 2)
    assert a.cost == 4
    assert a.value == pytest.approx(_value_of_allocation(U, a.b))


def test_low_recall_strategy_order():
    p = _pilot([7, 5, 6], [12, 12, 12])
    U = build_utility(p, "primary12", "tier3_plugin")
    # rates .5833, .4167, .5 -> order (1, 2, 0); fill to cap 2.
    a = low_recall(p, U, 4, 2)
    assert a.b == (0, 2, 2)


def test_near_line_rr_strategy():
    p = _pilot([7, 5, 6], [12, 12, 12])
    U = build_utility(p, "primary12", "tier3_plugin")
    # Uncertified first by k*-c: idx2 (1), idx1 (2); certified idx0 (0).
    # Round-robin order (2,1,0): budget 4, cap 2 -> (1,1,2).
    a = near_line_rr(p, U, 4, 2)
    assert a.b == (1, 1, 2)
    assert a.cost == 4


def test_uniform_min_budget():
    U = np.array([[0.0, 0.4], [0.0, 0.4], [0.0, 0.4]])
    r = uniform_min_budget(U, 1.0, 1)
    assert r.state == "feasible"
    assert r.budget == 3
    assert r.value == pytest.approx(1.2)

    U2 = np.array([[0.0, 0.1]])
    miss = uniform_min_budget(U2, 0.5, 1)
    assert miss.state == "baseline_unreachable"
    assert miss.budget is None
    assert miss.max_value == pytest.approx(0.1)


def test_strategy_validation():
    p = _pilot([3, 6], [12, 12])
    U = build_utility(p, "primary12", "tier3_plugin")
    with pytest.raises(ValueError):
        near_line(p, U[:1], 2, 2)  # row mismatch
    with pytest.raises(ValueError):
        uniform(U, -1, 2)
    with pytest.raises(ValueError):
        random_strategy(U, 2, 2, seed=-5)
