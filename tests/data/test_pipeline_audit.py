import pytest

from per_class_cert.data.audit import AuditMismatch, assert_ok
from per_class_cert.data.contract import DatasetBundle, LabelCounts, LabelRecord, make_item
from per_class_cert.data.pipeline import rebuild_rows
from per_class_cert.data.reference import ReferenceRow


def _bundle(n_groups_per_label: int = 30) -> DatasetBundle:
    labels = [LabelRecord(label_id="A", canonical_name="A")]
    counts = {"A": LabelCounts(raw_positions=100, single_instances=n_groups_per_label)}
    items = []
    for i in range(n_groups_per_label):
        items.append(
            make_item(
                dataset_id="DS",
                official_split="official_train",
                raw_record_ref="raw.json",
                record_index=i,
                object_key="",
                group_id=f"g{i}",
                label_id="A",
                context=f"text {i}",
                target=None,
                offset_basis="none",
            )
        )
    return DatasetBundle("DS", "official_train", labels, items, counts)


def test_rebuild_counts_consistent():
    b = _bundle(30)
    rows = rebuild_rows(b)
    r = rows["A"]
    assert r.single_instances == 30
    assert r.distinct_groups == 30
    assert r.pilot + r.target + r.reserve == 30
    assert r.eligible is (r.pilot >= 12 and r.target >= 24 and r.reserve >= 24)


def test_audit_accepts_matching_reference():
    b = _bundle(30)
    r = rebuild_rows(b)["A"]
    ref = ReferenceRow(
        label_id="A", name="A", raw=100, single_instances=30,
        pilot=r.pilot, target=r.target, reserve=r.reserve, eligible=r.eligible,
    )
    assert assert_ok(b, {"A": ref}).ok


def test_audit_rejects_mismatch():
    b = _bundle(30)
    ref = ReferenceRow(label_id="A", name="A", raw=99)
    with pytest.raises(AuditMismatch):
        assert_ok(b, {"A": ref})


def test_audit_rejects_missing_label():
    b = _bundle(30)
    with pytest.raises(AuditMismatch):
        assert_ok(b, {"B": ReferenceRow(label_id="B", name="B", raw=1)})


def _bundle_with_audit_only():
    from per_class_cert.data.audit import aggregate
    labels = [
        LabelRecord("A", "alpha"),
        LabelRecord("U", "UnknownType", k_full_member=False),
    ]
    counts = {
        "A": LabelCounts(raw_positions=40, single_instances=40),
        "U": LabelCounts(raw_positions=30, single_instances=30),
    }
    items = []
    for label, n in (("A", 40), ("U", 30)):
        for i in range(n):
            items.append(
                make_item(
                    dataset_id="DS", official_split="official_train",
                    raw_record_ref="raw.json", record_index=len(items),
                    object_key="", group_id=f"{label}{i}", label_id=label,
                    context="t", target=None, offset_basis="none",
                )
            )
    b = DatasetBundle("DS", "official_train", labels, items, counts)
    return b, aggregate


def test_audit_only_label_has_no_formal_inventory():
    b, aggregate = _bundle_with_audit_only()
    rows = rebuild_rows(b)
    assert rows["U"].capped_total == 0
    agg = aggregate(b)
    assert agg["single_instances"] == 40
    assert agg["single_instances_all"] == 70
    assert agg["capped_inventory"] == rows["A"].capped_total
    assert agg["distinct_groups"] == rows["A"].distinct_groups
