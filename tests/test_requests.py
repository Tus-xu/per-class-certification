import json

import pytest

from per_class_cert.data.contract import DatasetBundle, LabelCounts, LabelRecord, make_item
from per_class_cert.requests import (
    DataContractError,
    build_request_set,
    validate_item_context,
    write_request_set,
)


def bundle(dataset_id="CLINC150", texts=("hello",), target=None, extra_labels=()):
    labels = [LabelRecord("a", "alpha"), LabelRecord("b", "beta")] + list(extra_labels)
    counts = {"a": LabelCounts(raw_positions=len(texts), single_instances=len(texts))}
    items = [
        make_item(
            dataset_id=dataset_id,
            official_split="official_train",
            raw_record_ref="raw.json",
            record_index=i,
            object_key="",
            group_id=f"g{i}",
            label_id="a",
            context=t,
            target=target,
            offset_basis="none" if target is None else "char",
        )
        for i, t in enumerate(texts)
    ]
    return DatasetBundle(dataset_id, "official_train", labels, items, counts)


def test_dedupe_and_membership():
    b = bundle(texts=("hello", "hello"))
    rs = build_request_set(
        {"CLINC150": b}, model_id="M", model_lock_hash="L",
        generation_lock_hash="G", restrict_to_inventory=False,
    )
    assert len(rs.requests) == 1
    assert len(rs.memberships) == 2
    m = sorted(rs.memberships, key=lambda x: x.instance_id)
    assert m[0].content_request_id == m[1].content_request_id
    assert {x.role for x in m} <= {"pilot", "target", "reserve"}


def test_candidates_exclude_audit_only_label():
    extra = [LabelRecord("UnknownType", "UnknownType", k_full_member=False)]
    b = bundle(extra_labels=extra)
    rs = build_request_set(
        {"CLINC150": b}, model_id="M", model_lock_hash="L",
        generation_lock_hash="G", restrict_to_inventory=False,
    )
    prompt = next(iter(rs.requests.values())).prompt
    line = prompt.split("\n")[2]
    obj = json.loads(line)
    assert "UnknownType" not in obj["candidates"]


def test_surface_mismatch_rejected():
    target = {"start": 0, "end": 5, "surface": "wrong"}
    b = bundle(dataset_id="medmentions_full", texts=("hello",), target=target)
    with pytest.raises(DataContractError):
        validate_item_context(b)


def test_duplicate_canonical_names_rejected():
    b = bundle()
    b.labels.append(LabelRecord("c", "alpha"))
    with pytest.raises(DataContractError):
        build_request_set(
            {"CLINC150": b}, model_id="M", model_lock_hash="L",
            generation_lock_hash="G", restrict_to_inventory=False,
        )


def test_audit_only_items_do_not_enter_requests():
    b = bundle(texts=("hello",))
    b.labels.append(LabelRecord("UnknownType", "UnknownType", k_full_member=False))
    b.items.append(
        make_item(
            dataset_id="CLINC150",
            official_split="official_train",
            raw_record_ref="raw.json",
            record_index=1,
            object_key="",
            group_id="ux",
            label_id="UnknownType",
            context="world",
            target=None,
            offset_basis="none",
        )
    )
    rs = build_request_set(
        {"CLINC150": b}, model_id="M", model_lock_hash="L",
        generation_lock_hash="G", restrict_to_inventory=False,
    )
    assert len(rs.memberships) == 1
    assert all(m.instance_id == b.items[0].instance_id for m in rs.memberships)


def test_inventory_restriction_matches_cap_total():
    from per_class_cert.data.pipeline import inventory_by_role

    b = bundle(texts=tuple(f"t{i}" for i in range(200)))
    rs = build_request_set(
        {"CLINC150": b}, model_id="M", model_lock_hash="L", generation_lock_hash="G"
    )
    inv = inventory_by_role(b)
    expected = sum(len(groups) for role in inv for groups in inv[role].values())
    assert expected > 0
    assert len(rs.memberships) == expected
    assert len(rs.requests) == expected


def test_write_request_set(tmp_path):
    b = bundle(texts=("hello", "world"))
    rs = build_request_set(
        {"CLINC150": b}, model_id="M", model_lock_hash="L",
        generation_lock_hash="G", restrict_to_inventory=False,
    )
    manifest = write_request_set(rs, tmp_path)
    assert manifest["n_requests"] == 2
    assert manifest["n_memberships"] == 2
    assert (tmp_path / "content_requests.jsonl").exists()
    assert (tmp_path / "request_membership.jsonl").exists()
