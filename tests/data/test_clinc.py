"""Acceptance tests for the CLINC150 adapter against 03a.

The audit must reproduce every per-class `raw`/`kept`/Pilot/Target/Reserve/
eligible cell exactly; the provenance checks (raw SHA-256, exclusion counts,
totals, record indexes, instance ids, target surfaces) guard the frozen
data-lock contract.
"""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path

import pytest

from per_class_cert.data.adapters import clinc
from per_class_cert.data.audit import assert_ok
from per_class_cert.data.contract import make_instance_id
from per_class_cert.data.reference import load_intent_reference

REPO_ROOT = Path(__file__).resolve().parents[2]
BOOK_ROOT = REPO_ROOT.parent
RAW_DIR = REPO_ROOT / "artifacts" / "raw" / "CLINC150"

pytestmark = pytest.mark.skipif(not RAW_DIR.exists(), reason="Requires downloaded third-party raw corpus in artifacts/raw/")
REFERENCE_MD = REPO_ROOT / "data" / "registries" / "intent_capacities.md"

OFFICIAL_SHA256 = "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"
EXPECTED_TOTALS = {"raw": 15000, "multilabel": 0, "single": 14878, "groups": 14837}
EXPECTED_EXCLUSIONS = {
    "cross_dataset_near_key_rows": 122,
    "same_text_label_conflict_rows": 0,
    "empty_near_key_rows": 0,
    "oos_label_rows": 0,
}
EXPECTED_K_FULL = 150
EXPECTED_K_ELIGIBLE = 147


@pytest.fixture(scope="module")
def bundle():
    return clinc.load(RAW_DIR)


@pytest.fixture(scope="module")
def train_records():
    payload = json.loads((RAW_DIR / "data_full.json").read_text(encoding="utf-8"))
    return payload["train"]


def test_audit_matches_03a_reference(bundle):
    reference = load_intent_reference(REFERENCE_MD, "CLINC150")
    assert len(reference) == EXPECTED_K_FULL

    result = assert_ok(bundle, reference)

    assert result.ok
    assert result.diffs == []
    assert result.checked_labels == EXPECTED_K_FULL


def test_intent_targets_are_none_and_context_is_text(bundle):
    for item in bundle.items:
        assert item.dataset_id == "CLINC150"
        assert item.official_split == "official_train"
        assert item.raw_record_ref == "data_full.json"
        assert item.object_key == ""
        assert item.offset_basis == "none"
        assert item.target is None
        assert isinstance(item.context, str) and item.context


def test_every_item_target_surface_equals_context_slice(bundle):
    """Intent targets are None; the generic span rule must still be upheld."""
    checked_spans = 0
    for item in bundle.items:
        target = item.target
        if target is None:
            assert item.offset_basis == "none"
            continue
        spans = []
        if "start" in target:
            spans = [target]
        else:
            for side in ("head", "tail"):
                spans.extend(target[side])
        for span in spans:
            start, end = span["start"], span["end"]
            assert item.context[start:end] == span["surface"]
            checked_spans += 1
    assert checked_spans == 0  # all CLINC150 items are intent items


def test_instance_ids_unique_and_reproducible(bundle):
    ids = [item.instance_id for item in bundle.items]
    assert len(ids) == len(set(ids)) == EXPECTED_TOTALS["single"]
    for item in bundle.items:
        assert item.instance_id == make_instance_id(
            item.dataset_id,
            item.official_split,
            item.raw_record_ref,
            item.record_index,
            item.object_key,
        )


def test_manifest_raw_hash_exclusions_and_totals(bundle, train_records):
    manifest = bundle.manifest

    assert manifest["dataset_id"] == clinc.DATASET_ID
    assert manifest["source_split"] == "official_train"
    assert manifest["adapter_version"] == clinc.ADAPTER_VERSION
    assert manifest["label_registry_source"]
    assert manifest["notes"]

    raw_bytes = (RAW_DIR / "data_full.json").read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    assert manifest["raw_sha256"] == {"data_full.json": actual_sha}
    assert actual_sha == OFFICIAL_SHA256

    assert manifest["exclusions"] == EXPECTED_EXCLUSIONS
    assert manifest["totals"] == EXPECTED_TOTALS

    assert len(train_records) == EXPECTED_TOTALS["raw"]  # all in-scope rows


def test_label_counts_semantics(bundle):
    counts = bundle.label_counts

    assert len(counts) == EXPECTED_K_FULL
    assert all(c.raw_positions == 100 for c in counts.values())
    assert sum(c.raw_positions for c in counts.values()) == EXPECTED_TOTALS["raw"]
    assert sum(c.multilabel_positions for c in counts.values()) == 0
    assert sum(c.single_instances for c in counts.values()) == EXPECTED_TOTALS["single"]
    assert EXPECTED_TOTALS["single"] == len(bundle.items)

    item_counts = collections.Counter(item.label_id for item in bundle.items)
    for label_id, label_counts in counts.items():
        assert label_counts.single_instances == item_counts[label_id]
        assert label_counts.single_instances <= label_counts.raw_positions
        assert label_id != clinc.OOS_LABEL


def test_record_indexes_map_to_original_train_rows(bundle, train_records):
    for item in bundle.items:
        text, label = train_records[item.record_index]
        assert item.context == text
        assert item.label_id == label
        assert label != clinc.OOS_LABEL


def test_label_registry_k_full_and_eligible(bundle):
    labels = bundle.labels

    assert len(labels) == EXPECTED_K_FULL
    assert all(label.k_full_member for label in labels)
    assert all(label.label_id == label.canonical_name for label in labels)
    assert len({label.label_id for label in labels}) == EXPECTED_K_FULL
    assert all(label.label_id not in ("", clinc.OOS_LABEL) for label in labels)
    assert sum(1 for label in labels if label.eligible) == EXPECTED_K_ELIGIBLE


def test_groups_and_roles_are_consistent(bundle):
    group_ids = {item.group_id for item in bundle.items}

    assert len(group_ids) == EXPECTED_TOTALS["groups"]
    assert all(len(group_id) == 64 for group_id in group_ids)
    assert all(
        all(ch in "0123456789abcdef" for ch in group_id)
        for group_id in group_ids
    )
    assert clinc.DATASET_ID == "CLINC150"
