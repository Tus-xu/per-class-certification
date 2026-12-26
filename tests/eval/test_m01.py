import pytest

from per_class_cert.eval.m01 import compare_designs, measure_panel
from per_class_cert.stats.binomial import tau


def test_measure_known_thresholds():
    # Use the protocol's K=150 family level so k*(12)=7.
    counts = {"a": (7, 12), "b": (6, 12), "c": (0, 12), "d": (0, 0)}
    elig = {"a": True, "b": True, "c": True, "d": False}
    p = measure_panel(counts, ["a", "b", "c", "d"], elig, k_full=150)
    rows = {r.label_id: r for r in p.rows}
    assert rows["a"].passed is True
    assert rows["b"].passed is False
    assert rows["a"].k_star == 7
    assert rows["c"].cp_lower == 0.0 and rows["c"].u_if_zero is not None
    assert rows["d"].status == "zero_support" and rows["d"].passed is False
    assert p.k_full == 150 and p.k_eligible == 3
    assert p.s_obs == 1
    assert p.s_over_k == 1 / 150
    assert p.s_over_k_e == 1 / 3


def test_macro_recall_only_eligible():
    counts = {"a": (6, 12), "b": (3, 12), "z": (0, 0)}
    elig = {"a": True, "b": True, "z": False}
    p = measure_panel(counts, ["a", "b", "z"], elig, k_full=3)
    assert p.macro_recall == pytest.approx((0.5 + 0.25) / 2)


def test_non_evaluable_with_counts_is_capacity_insufficient():
    counts = {"a": (1, 6)}
    p = measure_panel(counts, ["a"], {"a": False}, k_full=1)
    assert p.rows[0].status == "capacity_insufficient"
    assert p.rows[0].passed is False


def test_evaluable_must_equal_n():
    with pytest.raises(ValueError):
        measure_panel({"a": (3, 6)}, ["a"], {"a": True}, n=12, k_full=1)


def test_compare_designs():
    c12 = {"a": (7, 12), "b": (6, 12), "c": (5, 12)}
    c6 = {"a": (3, 6), "b": (3, 6), "c": (3, 6)}
    e = {"a": True, "b": True, "c": True}
    p12 = measure_panel(c12, ["a", "b", "c"], e, k_full=3, n=12)
    p6 = measure_panel(c6, ["a", "b", "c"], e, k_full=3, n=6)
    d = compare_designs(p6, p12)
    assert d["new"] + d["lost"] == d["net"]


def test_tau_default_matches_protocol():
    from per_class_cert.stats.binomial import k_star as ks
    assert ks(12, tau(), 0.025 / 150) == 7
    assert tau() == pytest.approx(0.1173461562, abs=1e-9)
