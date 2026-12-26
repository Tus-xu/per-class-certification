"""Acceptance tests for the BANKING77 adapter.

The audit test calls the frozen 03a reference loader and ``audit.assert_ok``;
the remaining tests pin the contract-level invariants the audit alone does not
cover: every target (intent: None) round-trips, instance ids are unique and
match the 05 length-prefix tuple, and the manifest carries the raw hashes,
exclusion counts and totals with internally consistent arithmetic.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from per_class_cert.data.adapters import banking
from per_class_cert.data.audit import assert_ok
from per_class_cert.data.contract import make_instance_id
from per_class_cert.data.reference import load_intent_reference
from per_class_cert.data.textnorm import near_key

REPO = Path(__file__).resolve().parents[2]
BOOK = REPO.parent
RAW_DIR = REPO / "artifacts" / "raw" / banking.DATASET_ID

pytestmark = pytest.mark.skipif(not RAW_DIR.exists(), reason="Requires downloaded third-party raw corpus in artifacts/raw/")
REFERENCE_MD = REPO / "data" / "registries" / "intent_capacities.md"
REGISTRY_PATH = RAW_DIR.parent / "intent_cross_nearkeys.json"


@pytest.fixture(scope="module")
def bundle():
    return banking.load(RAW_DIR)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _raw_rows() -> list[tuple[str, str]]:
    with open(RAW_DIR / "train.csv", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        assert next(reader) == ["text", "category"]
        return [(text, category) for text, category in reader]


def test_audit_matches_03a_banking77(bundle):
    reference = load_intent_reference(REFERENCE_MD, "BANKING77")
    assert len(reference) == 77
    result = assert_ok(bundle, reference)
    assert result.diffs == []
    assert result.checked_labels == 77


def test_target_surfaces_roundtrip_and_instance_ids_are_unique(bundle):
    assert bundle.dataset_id == "BANKING77"
    assert bundle.official_split == "official_train"
    # Intent targets are JSON null; a span target, if ever introduced, must
    # satisfy context[start:end] == surface on Unicode codepoint offsets.
    for item in bundle.items:
        if item.target is None:
            assert item.offset_basis == "none"
            continue
        start, end = item.target["start"], item.target["end"]
        assert item.context[start:end] == item.target["surface"]
    assert all(item.target is None for item in bundle.items)

    instance_ids = [item.instance_id for item in bundle.items]
    assert len(instance_ids) == 9996
    assert len(set(instance_ids)) == len(instance_ids)
    for item in bundle.items:
        assert item.instance_id == make_instance_id(
            item.dataset_id,
            item.official_split,
            item.raw_record_ref,
            item.record_index,
            item.object_key,
        )


def test_manifest_records_raw_hashes_exclusions_and_totals(bundle):
    manifest = bundle.manifest
    assert manifest["dataset_id"] == "BANKING77"
    assert manifest["source_split"] == "official_train"
    assert manifest["raw_sha256"] == {
        "train.csv": _sha256_file(RAW_DIR / "train.csv"),
        "categories.json": _sha256_file(RAW_DIR / "categories.json"),
    }
    assert all(len(digest) == 64 for digest in manifest["raw_sha256"].values())

    exclusions = manifest["exclusions"]
    assert exclusions == {
        "empty_near_key": 0,
        "cross_dataset_near_key": 7,
        "same_text_conflict": 0,
    }
    totals = manifest["totals"]
    assert totals == {"raw": 10003, "multilabel": 0, "single": 9996, "groups": 9986}
    assert totals["single"] == len(bundle.items)
    assert totals["raw"] - sum(exclusions.values()) == totals["single"]


def test_label_inventory_and_eligibility(bundle):
    assert len(bundle.labels) == 77
    assert len(bundle.label_map()) == 77
    assert all(label.k_full_member for label in bundle.labels)
    assert sum(1 for label in bundle.labels if label.eligible) == 72
    assert all(
        count.multilabel_positions == 0 for count in bundle.label_counts.values()
    )
    assert sum(count.raw_positions for count in bundle.label_counts.values()) == 10003
    assert sum(count.single_instances for count in bundle.label_counts.values()) == 9996
    assert len({item.group_id for item in bundle.items}) == 9986


def test_items_match_raw_rows_and_group_rule(bundle):
    rows = _raw_rows()
    assert len(rows) == 10003
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    deleted_keys = set(registry["datasets"]["BANKING77"])
    assert len(deleted_keys) == 7

    deleted_indices = {
        index for index, (text, _category) in enumerate(rows) if near_key(text) in deleted_keys
    }
    assert len(deleted_indices) == 7
    assert deleted_indices.isdisjoint({item.record_index for item in bundle.items})

    assert len({item.record_index for item in bundle.items}) == len(bundle.items)
    for item in bundle.items:
        text, category = rows[item.record_index]
        assert item.raw_record_ref == "train.csv"
        assert item.object_key == ""
        assert item.context == text
        assert item.label_id == category
        assert item.group_id == hashlib.sha256(
            near_key(text).encode("utf-8")
        ).hexdigest()
        assert near_key(text) not in deleted_keys
