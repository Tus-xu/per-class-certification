"""Task 3: 25/35/40 group-role assignment, eligibility and cap tests."""
import hashlib

import pytest

from per_class_cert.roles import (
    assign_role,
    assign_roles_for_dataset,
    cap_representatives,
    eligible_class,
    permuted_prefix,
    role_from_hash_int,
)

PILOT_BOUNDARY = 2**62
TARGET_BOUNDARY = (6 * 2**64) // 10  # floor(0.6 * 2^64)


def test_role_integer_boundaries():
    assert role_from_hash_int(0) == "pilot"
    assert role_from_hash_int(PILOT_BOUNDARY - 1) == "pilot"
    assert role_from_hash_int(PILOT_BOUNDARY) == "target"
    # 10*x < 6*2^64 is the exact target condition.  Since 6*2^64 is not
    # divisible by 10, floor((6*2^64)/10) still satisfies the inequality.
    assert 10 * TARGET_BOUNDARY < 6 * 2**64
    assert role_from_hash_int(TARGET_BOUNDARY) == "target"
    assert role_from_hash_int(TARGET_BOUNDARY + 1) == "reserve"
    assert role_from_hash_int(2**64 - 1) == "reserve"


def test_role_hash_int_validation():
    with pytest.raises(ValueError):
        role_from_hash_int(-1)
    with pytest.raises(ValueError):
        role_from_hash_int(2**64)


def _expected_role(dataset_id: str, group_id: str) -> str:
    payload = f"tacl-r1\n{dataset_id}\n{group_id}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return role_from_hash_int(int.from_bytes(digest[:8], "big"))


def test_assign_role_uses_hash_input_exactly():
    for dataset in ["CLINC150", "BANKING77"]:
        for group in ["g-1", "g-2", "doc:17", "é"]:
            assert assign_role(dataset, group) == _expected_role(dataset, group)


def test_assign_role_deterministic_and_in_range():
    roles = {assign_role("CLINC150", f"g{i}") for i in range(200)}
    assert roles <= {"pilot", "target", "reserve"}
    assert assign_role("CLINC150", "same") == assign_role("CLINC150", "same")


def test_assign_roles_for_dataset_returns_full_mapping():
    groups = [f"g{i}" for i in range(50)]
    mapping = assign_roles_for_dataset(groups, "CLINC150")
    assert set(mapping) == set(groups)
    for group, role in mapping.items():
        assert role == assign_role("CLINC150", group)


def test_assign_roles_for_dataset_rejects_duplicates():
    with pytest.raises(ValueError):
        assign_roles_for_dataset(["g1", "g1"], "CLINC150")


def test_eligible_class_thresholds():
    assert eligible_class({"pilot": 12, "target": 24, "reserve": 24})
    assert not eligible_class({"pilot": 11, "target": 24, "reserve": 24})
    assert not eligible_class({"pilot": 12, "target": 23, "reserve": 24})
    assert not eligible_class({"pilot": 12, "target": 24, "reserve": 23})
    assert not eligible_class({"pilot": 500, "target": 500})
    assert not eligible_class({})


def test_cap_representatives_min_of_n_and_cap():
    caps = {"pilot": 48, "target": 96, "reserve": 96}
    assert cap_representatives(["a", "b"], "target", caps) == ["a", "b"]
    ids = [f"id{i}" for i in range(100)]
    assert cap_representatives(ids, "pilot", caps) == ids[:48]
    assert cap_representatives(ids, "target", caps) == ids[:96]
    assert cap_representatives(ids, "reserve", caps) == ids[:96]
    with pytest.raises(KeyError):
        cap_representatives(ids, "unknown", caps)


def test_permuted_prefix_is_sorted_permutation_deterministic():
    ids = ["b", "a", "d", "c", "e"]
    ids2 = ["e", "d", "c", "b", "a"]
    first = permuted_prefix(ids, seed=1234, n=5)
    second = permuted_prefix(ids2, seed=1234, n=5)
    assert first == second
    assert sorted(first) == sorted(ids)
    assert permuted_prefix(ids, seed=1234, n=5) == first
    other = [f"id{i}" for i in range(40)]
    assert permuted_prefix(other, seed=99, n=10) != permuted_prefix(other, seed=1234, n=10)


def test_permuted_prefix_low_resource_shares_main_prefix():
    ids = [f"id{i}" for i in range(40)]
    main = permuted_prefix(ids, seed=20261210, n=12)
    low = permuted_prefix(ids, seed=20261210, n=6)
    assert low == main[:6]


def test_permuted_prefix_argument_validation():
    with pytest.raises(ValueError):
        permuted_prefix(["a", "b"], seed=1, n=3)
    with pytest.raises(ValueError):
        permuted_prefix(["a", "b"], seed=1, n=-1)
    assert permuted_prefix([], seed=1, n=0) == []
