import numpy as np
import pytest

from per_class_cert.eval.e01 import (
    TargetPool,
    brier,
    error_metrics,
    increment_metrics,
    k_by_label,
    panel_interval,
    predicted_count,
    target_expected_count,
    tier_predictions,
)
from per_class_cert.stats.predict import PilotSummary


def _pilot():
    c = np.array([7, 5, 3, 0], dtype=np.int64)
    m = np.array([12, 12, 12, 0], dtype=np.int64)
    e = np.array([True, True, True, False])
    return PilotSummary(c=c, m=m, eligible=e)


def _pool():
    return TargetPool(
        N=np.array([24, 24, 24, 0]),
        H=np.array([24, 12, 0, 0]),
        eligible=np.array([True, True, True, False]),
    )


def test_target_expectation_and_tiers():
    p = _pilot()
    pool = _pool()
    K = 4
    k24 = k_by_label(24, K, pool.eligible)
    # H=N -> deterministic pass; H=0 with k>=1 -> 0
    exp = target_expected_count(pool, 24, k24, K)
    assert exp == pytest.approx((1.0 + 1.0 * (12 >= int(k24[1])) + 0.0) / 4)
    for tier, rec in tier_predictions(p, 24).items():
        assert rec["p"].shape == (4,)
        assert np.all(rec["p"][~pool.eligible] == 0)
    assert predicted_count(tier_predictions(p, 24)["tier3"]["p"]) >= 0


def test_error_and_increment_metrics():
    m = error_metrics([1.0, 2.0], [0.5, 1.5])
    assert m.n == 2 and m.bias == pytest.approx(0.5) and m.mae == pytest.approx(0.5)
    inc = increment_metrics([3.0, 4.0], [1.0, 1.0], [2.0, 2.0], [1.0, 1.0])
    assert inc.n == 2 and inc.bias == pytest.approx(1.5) and inc.direction == 1


def test_brier_and_interval():
    p = np.array([0.0, 0.5, 1.0])
    y = np.array([0, 0, 1])
    e = np.array([True, True, True])
    assert brier(p, y, e) == pytest.approx((0.0 + 0.25 + 0.0) / 3)
    lo, hi = panel_interval(np.array([0.0, 0.0, 0.0]), 0.95)
    assert (lo, hi) == (0, 0)


def test_tier2_undefined_reported():
    # m must be >1; use a degenerate theta=0 panel
    c = np.array([0, 0], dtype=np.int64)
    m = np.array([12, 12], dtype=np.int64)
    e = np.array([True, True])
    p = PilotSummary(c=c, m=m, eligible=e)
    rec = tier_predictions(p, 24, tiers=("tier2",))["tier2"]
    assert rec["status"] == "undefined_beta"
