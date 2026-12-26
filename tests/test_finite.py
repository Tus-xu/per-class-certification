"""Task 6: finite-pool hypergeometric reference and shared permutation replay."""
import numpy as np
import pytest
from scipy.stats import hypergeom

from per_class_cert.rand import generator
from per_class_cert.stats.finite import (
    conditional_target_expectation,
    hg_pass_prob,
    permutation_prefix_replay,
)


def test_full_pool_deterministic():
    assert hg_pass_prob(24, 7, 24, 7) == 1.0
    assert hg_pass_prob(24, 6, 24, 7) == 0.0
    assert hg_pass_prob(5, 5, 5, 1) == 1.0
    assert hg_pass_prob(5, 0, 5, 1) == 0.0


def test_zero_draw():
    assert hg_pass_prob(24, 7, 0, 1) == 0.0


def test_k_above_n_returns_zero():
    assert hg_pass_prob(24, 10, 3, 4) == 0.0


def test_matches_scipy_hypergeom_order():
    # scipy: hypergeom.sf(k-1, M=population, n=successes, N=draws)
    for N, H, n, k in [(10, 4, 5, 3), (24, 7, 12, 5), (77, 20, 24, 9), (48, 12, 6, 2)]:
        expected = hypergeom.sf(k - 1, N, H, n)
        assert hg_pass_prob(N, H, n, k) == pytest.approx(expected, rel=0, abs=1e-15)


def test_hg_validation():
    with pytest.raises(ValueError):
        hg_pass_prob(24, 25, 12, 3)
    with pytest.raises(ValueError):
        hg_pass_prob(24, 7, 30, 3)
    with pytest.raises(ValueError):
        hg_pass_prob(-1, 7, 3, 1)
    with pytest.raises(ValueError):
        hg_pass_prob(24, 7, 12, 0)


def test_conditional_target_expectation():
    N_T = {"a": 24, "b": 24}
    H_T = {"a": 7, "b": 6}
    n = 24
    k = {"a": 7, "b": 7}
    assert conditional_target_expectation(N_T, H_T, n, k) == 0.5
    # Full-pool case: one class certifies, one does not.
    assert (
        conditional_target_expectation({"a": 12, "b": 12}, {"a": 12, "b": 4}, 12, {"a": 5, "b": 5})
        == 0.5
    )


def test_conditional_target_expectation_validation():
    with pytest.raises(KeyError):
        conditional_target_expectation({"a": 24}, {}, 24, {"a": 7})
    with pytest.raises(KeyError):
        conditional_target_expectation({"a": 24}, {"a": 7}, 24, {})
    with pytest.raises(ValueError):
        conditional_target_expectation({}, {}, 24, {})


def test_permutation_prefix_replay_reproducible():
    ids = {
        "z-label": ["z1", "z2", "z3", "z4"],
        "a-label": ["a1", "a2", "a3"],
    }
    hits = {
        "z1": True, "z2": False, "z3": True, "z4": False,
        "a1": False, "a2": True, "a3": True,
    }
    n, k, seed = 2, 1, 777
    got = permutation_prefix_replay(ids, hits, n=n, k=k, seed=seed)

    rng = generator(seed)
    expected = []
    for label in sorted(ids, key=lambda s: s.encode("utf-8")):
        order = rng.permutation(len(ids[label]))[:n]
        count = sum(bool(hits[ids[label][int(i)]]) for i in order)
        expected.append(count >= k)
    assert np.array_equal(got, np.array(expected, dtype=bool))


def test_permutation_prefix_replay_per_label_k():
    ids = {"a": ["1", "2"], "b": ["1", "2", "3"]}
    hits = {"1": False, "2": True, "3": False}
    got = permutation_prefix_replay(ids, hits, n=2, k={"a": 1, "b": 1}, seed=5)
    assert got.shape == (2,)
    assert got.dtype == np.bool_


def test_permutation_prefix_replay_is_nested():
    ids = {"a": [f"i{i}" for i in range(20)]}
    sorted_ids = sorted(ids["a"], key=lambda s: s.encode("utf-8"))
    permutation = generator(31).permutation(20)
    first = sorted_ids[int(permutation[0])]
    second = sorted_ids[int(permutation[1])]

    # Only the first element of the fixed permutation is a hit: both prefixes pass.
    hits_first = {item: item == first for item in ids["a"]}
    assert np.array_equal(
        permutation_prefix_replay(ids, hits_first, n=1, k=1, seed=31), [True]
    )
    assert np.array_equal(
        permutation_prefix_replay(ids, hits_first, n=5, k=1, seed=31), [True]
    )

    # Only the second element is a hit: n=1 cannot pass, n=5 can.
    hits_second = {item: item == second for item in ids["a"]}
    assert np.array_equal(
        permutation_prefix_replay(ids, hits_second, n=1, k=1, seed=31), [False]
    )
    assert np.array_equal(
        permutation_prefix_replay(ids, hits_second, n=5, k=1, seed=31), [True]
    )


def test_permutation_prefix_replay_validation():
    with pytest.raises(ValueError):
        permutation_prefix_replay({"a": ["1"]}, {"1": True}, n=2, k=1, seed=1)
    with pytest.raises(KeyError):
        permutation_prefix_replay({"a": ["1"]}, {}, n=1, k=1, seed=1)
