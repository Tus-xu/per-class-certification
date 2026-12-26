"""Task 5: three prediction tiers, Beta fit states and predictive intervals."""
import numpy as np
import pytest
from scipy.stats import betabinom

from per_class_cert.stats.binomial import k_star, tau
from per_class_cert.stats.predict import (
    PilotSummary,
    FitInfo,
    prediction_interval,
    stability_quantiles,
    tier1,
    tier2,
    tier3_jeffreys,
    tier3_plugin,
)

ALPHA_150 = 0.025 / 150


def _pilot(c, m, eligible=None):
    c = np.asarray(c, dtype=np.int64)
    m = np.asarray(m, dtype=np.int64)
    if eligible is None:
        eligible = np.ones(len(c), dtype=bool)
    return PilotSummary(c=c, m=m, eligible=np.asarray(eligible, dtype=bool))


def _padded(c_first, m_first, n_full=150):
    """Create a K_full=150 pilot with only the leading classes evaluable."""
    c = np.zeros(n_full, dtype=np.int64)
    m = np.zeros(n_full, dtype=np.int64)
    eligible = np.zeros(n_full, dtype=bool)
    c[: len(c_first)] = c_first
    m[: len(m_first)] = m_first
    eligible[: len(c_first)] = True
    return PilotSummary(c=c, m=m, eligible=eligible)


def test_pilot_summary_properties():
    p = _pilot([3, 6, 0, 1], [12, 12, 0, 12], [True, True, False, True])
    assert p.K_full == 4
    assert p.K_e == 3
    assert p.theta == pytest.approx((3 / 12 + 6 / 12 + 1 / 12) / 3)
    with pytest.raises(ValueError):
        _pilot([13], [12])


def test_pilot_summary_rejects_eligible_with_zero_m():
    with pytest.raises(ValueError):
        _pilot([0], [0], [True])


def test_tier1_equals_tier3_when_all_rates_equal():
    p = _pilot([3, 3, 3, 3], [12, 12, 12, 12])
    target_n = 24
    k = k_star(target_n, tau(), 0.025 / p.K_full)
    from per_class_cert.stats.binomial import power

    expected = power(target_n, 0.25, k)
    t1 = tier1(p, target_n)
    t3 = tier3_plugin(p, target_n)
    assert np.array_equal(t1, t3)
    assert np.allclose(t1, expected)
    assert t1.shape == (p.K_full,)


def test_tier1_and_plugin_zero_for_ineligible():
    p = _pilot([3, 6, 0], [12, 12, 0], [True, True, False])
    t1 = tier1(p, 24)
    t3 = tier3_plugin(p, 24)
    assert t1.shape == (3,)
    assert t1[2] == 0.0
    assert t3[2] == 0.0
    assert np.all(t1[:2] == t1[0])


def test_tier3_plugin_matches_binomial_tail():
    p = _padded([3, 6, 7], [12, 12, 12])
    target_n = 24
    k = k_star(target_n, tau(), ALPHA_150)
    out = tier3_plugin(p, target_n)
    rates = np.array([3 / 12, 6 / 12, 7 / 12])
    expected = np.array([binom_tail(r, target_n, k) for r in rates])
    assert np.allclose(out[:3], expected, atol=1e-15)
    assert np.all(out[3:] == 0.0)


def binom_tail(r, n, k):
    from scipy.stats import binom

    return binom.sf(k - 1, n, r)


def test_tier3_jeffreys_zero_hit_hand_value():
    # c=0, m=12 -> Beta(.5, 12.5) mixed with Bin(24, r) tail at k*=11.
    p = _padded([0], [12])
    target_n = 24
    k = k_star(target_n, tau(), ALPHA_150)
    out = tier3_jeffreys(p, target_n)
    # Analytic beta-binomial identity, computed independently.
    expected = betabinom.sf(k - 1, target_n, 0.5, 12.5)
    assert abs(out[0] - expected) < 1e-10
    assert expected == pytest.approx(0.0009565040235886002, abs=1e-15)
    assert np.all(out[1:] == 0.0)


def test_tier3_jeffreys_matches_analytic_for_several_hits():
    p = _padded([3, 6, 12], [12, 12, 12])
    target_n = 12
    k = k_star(target_n, tau(), ALPHA_150)
    out = tier3_jeffreys(p, target_n)
    for j, c in enumerate([3, 6, 12]):
        expected = betabinom.sf(k - 1, target_n, c + 0.5, 12 - c + 0.5)
        assert abs(out[j] - expected) < 1e-10


def test_tier2_valid_fit_and_analytic_mixture():
    p = _padded([6, 3], [12, 12])
    target_n = 24
    k = k_star(target_n, tau(), ALPHA_150)
    probs, info = tier2(p, target_n)
    assert isinstance(info, FitInfo)
    assert info.status == "ok"
    assert info.theta == pytest.approx(0.375)
    v_obs = ((0.5 - 0.375) ** 2 + (0.25 - 0.375) ** 2) / 2
    noise = 0.5 * ((0.25 / 11 + 0.1875 / 11) / 2)
    v = v_obs - noise
    assert info.v_obs == pytest.approx(v_obs)
    assert info.noise == pytest.approx(noise)
    assert info.v == pytest.approx(v)
    phi = 0.375 * 0.625 / v - 1
    assert info.phi == pytest.approx(phi)
    assert info.a == pytest.approx(0.375 * phi)
    assert info.b == pytest.approx(0.625 * phi)
    expected = betabinom.sf(k - 1, target_n, info.a, info.b)
    assert np.allclose(probs[:2], expected, atol=1e-10)
    assert np.all(probs[2:] == 0.0)


@pytest.mark.parametrize(
    "c,m,reason",
    [
        ([6, 6], [12, 12], "v_out_of_range"),  # zero between-class variance
        ([12, 12], [12, 12], "theta_boundary"),
        ([0, 1], [1, 1], "m_le_one"),
    ],
)
def test_tier2_invalid_states(c, m, reason):
    p = _padded(c, m)
    probs, info = tier2(p, 24)
    assert info.status == "undefined_beta"
    assert info.reason == reason
    assert np.all(probs == 0.0)
    assert np.isfinite(probs).all()


def test_tier2_empty_eligible_panel_is_undefined():
    p = _padded([], [])
    probs, info = tier2(p, 24)
    assert info.status == "undefined_beta"
    assert info.reason == "k_e_zero"


def test_prediction_interval_degenerate():
    assert prediction_interval([0.0] * 5, 0.95) == (0, 0)
    assert prediction_interval([1.0] * 5, 0.95) == (5, 5)


def test_prediction_interval_known_panels():
    assert prediction_interval([0.2, 0.3], 0.95) == (0, 2)
    assert prediction_interval([0.9, 0.9], 0.95) == (1, 2)
    # A single Bernoulli .5: 5% quantile is 0, 95% quantile is 1.
    assert prediction_interval([0.5], 0.95) == (0, 1)
    assert prediction_interval([1.0] * 5, 1.0) == (0, 5)


def test_prediction_interval_matches_bruteforce_cdf():
    probs = [0.1, 0.45, 0.45, 0.8]
    dist = np.array([1.0])
    for p in probs:
        dist = np.convolve(dist, np.array([1 - p, p]))
    cdf = np.cumsum(dist)
    lower = int(np.searchsorted(cdf, 0.05 - 1e-15))
    upper = int(np.searchsorted(cdf, 0.95 - 1e-15))
    assert prediction_interval(probs, 0.95) == (lower, upper)


def test_prediction_interval_validation():
    with pytest.raises(ValueError):
        prediction_interval([0.2, 0.3], 0.0)
    with pytest.raises(ValueError):
        prediction_interval([0.2, 0.3], 1.5)
    with pytest.raises(ValueError):
        prediction_interval([-0.1, 1.2], 0.95)
    with pytest.raises(ValueError):
        prediction_interval([float("nan")], 0.95)


def test_stability_quantiles():
    values = np.array([1.0, 2.0, 3.0, 4.0])
    got = stability_quantiles(values, (0.25, 0.75))
    assert got == pytest.approx(tuple(np.quantile(values, [0.25, 0.75])))
    with pytest.raises(ValueError):
        stability_quantiles(np.array([]), (0.025, 0.975))
    with pytest.raises(ValueError):
        stability_quantiles(np.array([1.0, float("nan")]), (0.025, 0.975))
