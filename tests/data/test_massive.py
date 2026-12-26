"""Acceptance tests for the MASSIVE_enUS adapter (contract "MASSIVE_enUS")."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from per_class_cert.data.adapters.massive import DATASET_ID, load
from per_class_cert.data.audit import assert_ok
from per_class_cert.data.pipeline import rebuild_rows
from per_class_cert.data.reference import load_intent_reference

REPO = Path(__file__).resolve().parents[2]
BOOK = REPO.parent
RAW_DIR = REPO / "artifacts" / "raw" / "MASSIVE_enUS"

pytestmark = pytest.mark.skipif(not RAW_DIR.exists(), reason="Requires downloaded third-party raw corpus in artifacts/raw/")
RAW_FILE = RAW_DIR / "en-US.jsonl"
REFERENCE_MD = REPO / "data" / "registries" / "intent_capacities.md"


@pytest.fixture(scope="module")
def bundle():
    return load(RAW_DIR)


def _spans(target):
    """Yield entity/event spans and relation head/tail spans from a target."""
    if target is None:
        return
    if target.get("head") is not None or target.get("tail") is not None:
        yield from target.get("head") or ()
        yield from target.get("tail") or ()
        return
    if "start" in target and "end" in target:
        yield target


def test_dataset_identity_and_split(bundle):
    assert DATASET_ID == "MASSIVE_enUS"
    assert bundle.dataset_id == DATASET_ID
    assert bundle.official_split == "official_train"
    assert len(bundle.labels) == 60
    assert len({label.label_id for label in bundle.labels}) == 60
    assert all(label.canonical_name == label.label_id for label in bundle.labels)
    for item in bundle.items:
        assert item.raw_record_ref == "en-US.jsonl"
        assert item.object_key == ""
        assert item.duplicate_group is None


def test_audit_matches_frozen_03a_reference(bundle):
    reference = load_intent_reference(REFERENCE_MD, DATASET_ID)
    result = assert_ok(bundle, reference)
    assert result.ok
    assert result.diffs == []
    assert result.checked_labels == 60


def test_every_target_surface_equals_context_slice(bundle):
    checked = 0
    for item in bundle.items:
        # Intent items carry no object target; the generic loop below still
        # enforces context[start:end] == surface for any span-bearing target.
        assert item.target is None
        assert item.offset_basis == "none"
        for span in _spans(item.target):
            start, end = span["start"], span["end"]
            assert isinstance(start, int) and isinstance(end, int)
            assert 0 <= start <= end <= len(item.context)
            assert item.context[start:end] == span["surface"]
            checked += 1
    assert checked == 0


def test_instance_ids_unique_and_well_formed(bundle):
    instance_ids = [item.instance_id for item in bundle.items]
    assert len(instance_ids) == 11391
    assert len(set(instance_ids)) == len(instance_ids)
    for instance_id in instance_ids:
        assert len(instance_id) == 64
        assert instance_id == instance_id.lower()
        int(instance_id, 16)


def test_record_index_reproduces_raw_line(bundle):
    with open(RAW_FILE, encoding="utf-8") as handle:
        lines = handle.readlines()
    assert len(lines) == 16521
    for item in bundle.items:
        record = json.loads(lines[item.record_index])
        assert record["partition"] == "train"
        assert record["utt"] == item.context
        assert record["intent"] == item.label_id
    indices = [item.record_index for item in bundle.items]
    assert len(set(indices)) == len(indices)


def test_manifest_provenance_and_totals(bundle):
    manifest = bundle.manifest
    assert manifest["dataset_id"] == DATASET_ID
    assert manifest["source_split"] == "official_train"
    assert manifest["adapter_version"]
    assert manifest["label_registry_source"]
    assert manifest["raw_sha256"]["en-US.jsonl"] == hashlib.sha256(
        RAW_FILE.read_bytes()
    ).hexdigest()
    assert (
        manifest["raw_sha256"]["en-US.jsonl"]
        == "c70f75c6a543a26e249ec383df67733ad9b1066f6c0406c2e04a3f03356e407e"
    )
    exclusions = manifest["exclusions"]
    assert exclusions["cross_dataset_near_key_deleted"] == 117
    assert exclusions["same_text_intent_conflict_deleted"] == 6
    totals = manifest["totals"]
    assert totals == {"raw": 11514, "multilabel": 0, "single": 11391, "groups": 660}


def test_label_counts_semantics(bundle):
    assert sum(c.raw_positions for c in bundle.label_counts.values()) == 11514
    assert sum(c.multilabel_positions for c in bundle.label_counts.values()) == 0
    assert sum(c.single_instances for c in bundle.label_counts.values()) == 11391
    items_per_label = Counter(item.label_id for item in bundle.items)
    for label_id, counts in bundle.label_counts.items():
        assert counts.single_instances == items_per_label[label_id]
        assert counts.single_instances <= counts.raw_positions
    assert set(items_per_label) == {label.label_id for label in bundle.labels}


def test_rebuilt_capacity_totals(bundle):
    rows = rebuild_rows(bundle)
    assert len(rows) == 60
    assert sum(1 for row in rows.values() if row.eligible) == 28
    assert sum(1 for label in bundle.labels if label.eligible) == 28
    assert sum(row.capped_total for row in rows.values()) == 3843
    assert len({item.group_id for item in bundle.items}) == 660
    for item in bundle.items:
        assert len(item.group_id) == 64
        assert item.group_id == item.group_id.lower()
        int(item.group_id, 16)
