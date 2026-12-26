"""Task 4: exact binomial threshold, power, CP and zero-hit upper bound."""
import pytest
from scipy.stats import beta, binom

from per_class_cert.stats.binomial import (
    certify,
    cp_lower,
    k_star,
    power,
    tau,
    zero_hit_upper,
)


def test_tau_value():
    assert abs(tau() - 0.1173461562) < 1e-9
    assert tau(0.05, 24) == 1 - 0.05 ** (1 / 24)
    assert tau(0.05, 1) == pytest.approx(0.95)


def test_tau_argument_validation():
    with pytest.raises(ValueError):
        tau(0.0)
    with pytest.raises(ValueError):
        tau(1.0)
    with pytest.raises(ValueError):
        tau(0.05, 0)


@pytest.mark.parametrize(
    "K,alpha,n,want",
    [
        (150, 0.025 / 150, 6, 5),
        (150, 0.025 / 150, 12, 7),
        (150, 0.025 / 150, 24, 11),
        (77, 0.025 / 77, 24, 10),
        (60, 0.025 / 60, 24, 10),
        (127, 0.025 / 127, 24, 11),
        (96, 0.025 / 96, 24, 10),
        (168, 0.025 / 168, 24, 11),
    ],
)
def test_k_star_table(K, alpha, n, want):
    assert k_star(n, tau(), alpha) == want
    # Minimality and upper-tail inequality are both exact.
    assert binom.sf(want - 1, n, tau()) <= alpha
    if want > 1:
        assert binom.sf(want - 2, n, tau()) > alpha


def test_k_star_independent_validation_examples():
    # 08 acceptance: alpha=.05 gives 24/48 question thresholds 7/10.
    assert k_star(24, tau(), 0.05) == 7
    assert k_star(48, tau(), 0.05) == 10


def test_k_star_unreachable_returns_n_plus_one():
    # With n=1, P[Bin>=1]=tau > 1e-3, so no integer k<=n works.
    assert k_star(1, tau(), 1e-3) == 2
    # n=0 has no certifiable hit above zero.
    assert k_star(0, tau(), 0.05) == 1


def test_k_star_argument_validation():
    with pytest.raises(ValueError):
        k_star(-1, tau(), 0.05)
    with pytest.raises(ValueError):
        k_star(24, -0.1, 0.05)
    with pytest.raises(ValueError):
        k_star(24, 1.1, 0.05)
    with pytest.raises(ValueError):
        k_star(24, tau(), 0)
    with pytest.raises(ValueError):
        k_star(24, tau(), 1)


def test_power_examples():
    assert abs(power(24, 0.20, k_star(24, tau(), 0.05)) - 0.188929) < 1e-5
    assert abs(power(24, 0.25, 7) - 0.392588) < 1e-5
    assert abs(power(6, 0.8, 5) - 0.65536) < 1e-9


def test_power_edges():
    assert power(0, 0.5, 1) == 0.0
    assert power(6, 0.8, 7) == 0.0
    assert power(24, 0.0, 7) == 0.0
    assert power(24, 1.0, 7) == 1.0
    for bad_n, bad_r, bad_k in [(-1, 0.2, 7), (24, -0.1, 7), (24, 1.1, 7), (24, 0.2, 0)]:
        with pytest.raises(ValueError):
            power(bad_n, bad_r, bad_k)


def test_cp_lower():
    assert cp_lower(0, 24, 0.05) == 0.0
    assert cp_lower(0, 0, 0.05) == 0.0
    for c in (1, 3, 7, 12, 24):
        lower = cp_lower(c, 24, 0.05)
        assert lower == pytest.approx(beta.ppf(0.05, c, 24 - c + 1))
        assert 0.0 <= lower <= 1.0
    # c=m degenerates to alpha^(1/m) for Beta(m, 1).
    assert cp_lower(24, 24, 0.05) == pytest.approx(0.05 ** (1 / 24))
    # CP lower is never above the observed rate.
    assert cp_lower(7, 24, 0.05) < 7 / 24


def test_cp_lower_validation():
    with pytest.raises(ValueError):
        cp_lower(-1, 24, 0.05)
    with pytest.raises(ValueError):
        cp_lower(25, 24, 0.05)
    with pytest.raises(ValueError):
        cp_lower(3, 24, 0)


def test_zero_hit_upper():
    assert zero_hit_upper(24) == pytest.approx(tau())
    assert zero_hit_upper(1) == pytest.approx(0.95)
    assert zero_hit_upper(6) == pytest.approx(1 - 0.05 ** (1 / 6))
    # m=0 has no data: the limiting bound is 1.0, never NaN.
    assert zero_hit_upper(0) == 1.0
    with pytest.raises(ValueError):
        zero_hit_upper(-1)
    with pytest.raises(ValueError):
        zero_hit_upper(24, alpha0=0.0)


def test_certify():
    alpha = 0.025 / 150
    k = k_star(24, tau(), alpha)
    assert certify(k, 24, tau(), alpha)
    assert certify(k + 1, 24, tau(), alpha)
    assert not certify(k - 1, 24, tau(), alpha)
    # Unreachable n=1 threshold is 2: even all hits do not certify.
    assert not certify(1, 1, tau(), 1e-3)
    with pytest.raises(ValueError):
        certify(25, 24, tau(), alpha)
    with pytest.raises(ValueError):
        certify(5, 24, -0.1, alpha)
