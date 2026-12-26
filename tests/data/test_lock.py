import json

from per_class_cert.data.contract import DatasetBundle, LabelCounts, LabelRecord, make_item
from per_class_cert.data.lock import build_dataset_lock


def _bundle():
    labels = [LabelRecord("A", "alpha"), LabelRecord("B", "beta")]
    counts = {
        "A": LabelCounts(raw_positions=40, single_instances=40),
        "B": LabelCounts(raw_positions=0, single_instances=0),
    }
    items = [
        make_item(
            dataset_id="DS",
            official_split="official_train",
            raw_record_ref="raw.json",
            record_index=i,
            object_key="",
            group_id=f"g{i}",
            label_id="A",
            context=f"t{i}",
            target=None,
            offset_basis="none",
        )
        for i in range(40)
    ]
    return DatasetBundle(
        "DS",
        "official_train",
        labels,
        items,
        counts,
        manifest={"exclusions": {"rule_x": 0}, "adapter_version": "0.1.0"},
    )


def test_lock_deterministic_and_complete(tmp_path):
    b = _bundle()
    lock = build_dataset_lock(
        b,
        raw_files={"raw.json": "0" * 64},
        reference_source="ref",
        adapter_version="0.1.0",
    )
    assert len(lock["dataset_lock_hash"]) == 64
    assert lock["totals"]["labels"] == 2
    assert lock["totals"]["items"] == 40
    assert lock["label_rows"][0]["label_id"] == "A"
    assert lock["label_rows"][1]["eligible"] is False
    assert set(lock["inventory"]) == {"pilot", "target", "reserve"}
    p = tmp_path / "lock.json"
    p.write_text(json.dumps(lock, sort_keys=True), encoding="utf-8")
    assert p.exists()


def test_audit_only_label_excluded_from_inventory_and_totals():
    from per_class_cert.data.contract import DatasetBundle, LabelCounts, LabelRecord, make_item

    labels = [LabelRecord("A", "alpha"), LabelRecord("U", "UnknownType", k_full_member=False)]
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
    lock = build_dataset_lock(
        b, raw_files={"raw.json": "0" * 64}, reference_source="ref", adapter_version="0.1.0"
    )
    for role in ("pilot", "target", "reserve"):
        assert "U" not in lock["inventory"][role]
    assert lock["totals"]["single_instances"] == 40
    assert lock["totals"]["single_instances_all"] == 70
    assert lock["totals"]["items_k_full"] == 40
    u_row = next(r for r in lock["label_rows"] if r["label_id"] == "U")
    assert u_row["capped_total"] == 0
