import numpy as np
import pytest

from per_class_cert.eval.d01 import (
    b_by_label,
    budget_inverse,
    expected_inverse,
    expected_plan,
    replay_plan,
)
from per_class_cert.stats.decision import dp_solve, uniform
from per_class_cert.stats.predict import PilotSummary


def _pilot():
    c = np.array([7, 5, 3, 0], dtype=np.int64)
    m = np.array([12, 12, 12, 0], dtype=np.int64)
    e = np.array([True, True, True, False])
    return PilotSummary(c=c, m=m, eligible=e)


def _utility():
    # 3 evaluable rows, b in 0..12
    U = np.zeros((3, 13))
    for j in range(3):
        for b in range(13):
            U[j, b] = min(1.0, 0.2 + 0.05 * b + 0.01 * j)
    return U


def test_b_by_label_maps_and_cost():
    p = _pilot()
    U = _utility()
    a = dp_solve(U, 6, 12)
    b = b_by_label(a, ["a", "b", "c", "z"], p.eligible)
    assert b["z"] == 0 and sum(b.values()) == 6


def test_expected_and_replay_shapes():
    p = _pilot()
    U = _utility()
    a = dp_solve(U, 8, 12)
    b = b_by_label(a, ["a", "b", "c", "z"], p.eligible)
    N = np.array([24, 24, 24, 0])
    H = np.array([24, 12, 0, 0])
    exp = expected_plan(N, H, p.eligible, b, ["a", "b", "c", "z"], m0=12, K_full=4)
    assert 0.0 <= exp["S_base"] <= 1.0
    ids = {"a": [f"a{i}" for i in range(20)], "b": [f"b{i}" for i in range(20)]}
    hits = {**{f"a{i}": i % 2 == 0 for i in range(20)}, **{f"b{i}": i % 3 == 0 for i in range(20)}}
    rep = replay_plan(ids, hits, {"a": b["a"], "b": b["b"]}, ["a", "b"], np.array([True, True]),
                      m0=6, K_full=2, root_seed=1, dataset_id="DS", replicate=0)
    assert rep["S_final"] - rep["S_base"] == rep["net"]


def test_inverse_targets_and_uniform():
    p = _pilot()
    U = _utility()
    r = budget_inverse(U, ["a", "b", "c", "z"], p.eligible, K_full=4, target_fractions=[0.25], cap=12)
    assert "0.25" in r and r["0.25"]["state"] in ("feasible", "predicted_unreachable", "structurally_unreachable")
    N = np.array([24, 24, 24, 0])
    H = np.array([24, 12, 0, 0])
    ie = expected_inverse(N, H, p.eligible, ["a", "b", "c", "z"], m0=12, K_full=4, target_fraction=0.5)
    assert ie["state"] in ("feasible", "baseline_unreachable")
