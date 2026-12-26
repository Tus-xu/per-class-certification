"""Acceptance tests for the MedMentions_full adapter against 03b.

The rebuild must reproduce every data cell of the 128-row 03b per-class TSV:
raw / multilabel / single-label positions, distinct PMIDs, P/T/R groups,
12/24/24 eligibility and the 48/96/96 caps.  Provenance checks (official raw
SHA-256, train PMID mapping, target surfaces, instance ids, K/K_e/inventory)
guard the frozen data-lock contract.

The audit-only ``UnknownType`` row has capacity eligibility 1
(155/220/248 groups) but ``semantic_primary_eligible=0`` and
``eligible_capped_total=0`` ("no formal prediction inventory").  The shared
pipeline is k_full_member-aware: it keeps the capacity cells but sets
``capped_total=0`` and excludes the label from semantic aggregates and
inventories.  The full 128-row audit must therefore be zero-diff, and the
audit-only items must never enter content requests.
"""
from __future__ import annotations

import collections
import hashlib
from pathlib import Path

import pytest

from per_class_cert.data.adapters import medmentions
from per_class_cert.data.audit import assert_ok, compare
from per_class_cert.data.contract import DatasetBundle, make_instance_id
from per_class_cert.data.pipeline import rebuild_rows
from per_class_cert.data.reference import load_doc_reference

REPO_ROOT = Path(__file__).resolve().parents[2]
BOOK_ROOT = REPO_ROOT.parent
RAW_DIR = REPO_ROOT / "artifacts" / "raw" / "medmentions_full"

pytestmark = pytest.mark.skipif(not RAW_DIR.exists(), reason="Requires downloaded third-party raw corpus in artifacts/raw/")
CORPUS_FILE = RAW_DIR / "corpus_pubtator.txt.gz"
PMID_FILE = RAW_DIR / "corpus_pubtator_pmids_trng.txt"
REFERENCE_TSV = REPO_ROOT / "data" / "registries" / "medmentions_labels.tsv"

EXPECTED_CORPUS_SHA256 = (
    "95bebda2776e4cd8f59456af3d977eb7c640fa7997db64c112a18fb09158b1ce"
)
EXPECTED_PMIDS_SHA256 = (
    "ab037fc5606588b4294fa1ead987a66652fe8f3c81e7832e6a02d0c1cdb1c7e6"
)
EXPECTED_REGISTRY_SHA256 = (
    "06c56be75ddfe0e0a4e970efa4667de5326bcdfc60e80ef92415443af18bf1c2"
)

EXPECTED_TOTALS = {"raw": 230475, "multilabel": 36632, "single": 193843, "groups": 2635}
EXPECTED_SEMANTIC = {"raw": 229072, "multilabel": 36632, "single": 192440}
EXPECTED_UNKNOWN = {
    "raw": 1403,
    "multilabel": 0,
    "single": 1403,
    "distinct_groups": 623,
    "pilot": 155,
    "target": 220,
    "reserve": 248,
}
EXPECTED_DOCUMENTS = {"corpus": 4392, "train": 2635, "non_train": 1757}
EXPECTED_EXCLUSIONS = {
    "non_train_documents": 1757,
    "non_train_entity_lines": 141467,
    "duplicate_entity_lines_merged": 114,
    "multilabel_positions": 17072,
    "unknown_type_positions_audit_only": 1403,
}
EXPECTED_K_FULL = 127
EXPECTED_K_ELIGIBLE = 94
EXPECTED_CAPPED_INVENTORY = 18692
EXPECTED_ROLE_INVENTORY = {"pilot": 3941, "target": 7228, "reserve": 7523}


@pytest.fixture(scope="module")
def bundle():
    return medmentions.load(RAW_DIR)


@pytest.fixture(scope="module")
def reference():
    return load_doc_reference(REFERENCE_TSV, medmentions.DATASET_ID)


@pytest.fixture(scope="module")
def train_pmids():
    return [
        line.strip()
        for line in PMID_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_dataset_identity_and_label_registry(bundle, reference):
    assert medmentions.DATASET_ID == "medmentions_full"
    assert bundle.dataset_id == medmentions.DATASET_ID
    assert bundle.official_split == "official_train"

    assert len(bundle.labels) == 128
    assert len({label.label_id for label in bundle.labels}) == 128
    assert {label.label_id for label in bundle.labels} == set(reference)
    assert sum(1 for label in bundle.labels if label.k_full_member) == EXPECTED_K_FULL

    for label in bundle.labels:
        assert label.canonical_name == reference[label.label_id].name
        assert isinstance(label.eligible, bool)
        if label.label_id == medmentions.UNKNOWN_TYPE:
            assert label.k_full_member is False
        else:
            assert label.k_full_member is True
    # K = the 127 semantic labels only; UnknownType is audit-only.
    assert set(reference) - {medmentions.UNKNOWN_TYPE} == {
        label.label_id for label in bundle.labels if label.k_full_member
    }


def test_semantic_reference_audit_zero_diffs(bundle, reference):
    """All 127 semantic 03b rows must match cell by cell.

    The audit-only ``UnknownType`` label is removed from this *view* only
    (items and counts are untouched), because the frozen shared audit has no
    representation for its semantic-primary cap cell; the full 128-row audit
    including that row is exercised in the next test.
    """
    semantic = {
        label_id: row
        for label_id, row in reference.items()
        if label_id != medmentions.UNKNOWN_TYPE
    }
    assert len(semantic) == EXPECTED_K_FULL

    semantic_bundle = DatasetBundle(
        dataset_id=bundle.dataset_id,
        official_split=bundle.official_split,
        labels=[label for label in bundle.labels if label.k_full_member],
        items=bundle.items,
        label_counts={
            label_id: counts
            for label_id, counts in bundle.label_counts.items()
            if label_id != medmentions.UNKNOWN_TYPE
        },
        manifest=bundle.manifest,
    )
    assert len(semantic_bundle.labels) == EXPECTED_K_FULL

    result = assert_ok(semantic_bundle, semantic)

    assert result.ok
    assert result.diffs == []
    assert result.checked_labels == EXPECTED_K_FULL


def test_full_reference_audit_is_zero_diff(bundle, reference):
    """The full 128-row 03b audit (including UnknownType) is exact."""
    result = assert_ok(bundle, reference)
    assert result.ok is True
    assert result.diffs == []
    assert result.checked_labels == 128


def test_unknown_type_audit_row_matches_every_other_03b_cell(bundle, reference):
    rows = rebuild_rows(bundle)
    row = rows[medmentions.UNKNOWN_TYPE]
    ref = reference[medmentions.UNKNOWN_TYPE]

    assert (row.raw, row.multilabel, row.single_instances) == (
        EXPECTED_UNKNOWN["raw"],
        EXPECTED_UNKNOWN["multilabel"],
        EXPECTED_UNKNOWN["single"],
    )
    assert (row.distinct_groups, row.pilot, row.target, row.reserve) == (
        EXPECTED_UNKNOWN["distinct_groups"],
        EXPECTED_UNKNOWN["pilot"],
        EXPECTED_UNKNOWN["target"],
        EXPECTED_UNKNOWN["reserve"],
    )
    for field in (
        "raw",
        "multilabel",
        "single_instances",
        "distinct_groups",
        "pilot",
        "target",
        "reserve",
        "eligible",
        "cap_pilot",
        "cap_target",
        "cap_reserve",
    ):
        assert getattr(row, field) == getattr(ref, field), field
    # Audit-only capacity evidence is kept, but the formal inventory is 0.
    assert ref.capped_total == 0
    assert row.capped_total == 0
    assert row.eligible is True and ref.eligible is True

    counts = bundle.label_counts[medmentions.UNKNOWN_TYPE]
    assert (counts.raw_positions, counts.multilabel_positions, counts.single_instances) == (
        1403,
        0,
        1403,
    )
    item_counts = collections.Counter(item.label_id for item in bundle.items)
    assert item_counts[medmentions.UNKNOWN_TYPE] == 1403


def test_every_target_surface_equals_context_slice(bundle):
    """Entity items always carry a {start,end,surface} span into the context."""
    checked = 0
    for item in bundle.items:
        assert item.offset_basis == "char"
        target = item.target
        assert isinstance(target, dict)
        assert set(target) == {"start", "end", "surface"}
        start, end, surface = target["start"], target["end"], target["surface"]
        assert isinstance(start, int) and isinstance(end, int)
        assert 0 <= start < end <= len(item.context)
        assert item.context[start:end] == surface
        assert item.object_key == f"{start}:{end}"
        checked += 1
    assert checked == EXPECTED_TOTALS["single"]


def test_instance_ids_unique_and_reproducible(bundle):
    instance_ids = [item.instance_id for item in bundle.items]
    assert len(instance_ids) == EXPECTED_TOTALS["single"]
    assert len(set(instance_ids)) == len(instance_ids)
    for item in bundle.items:
        assert item.instance_id == make_instance_id(
            item.dataset_id,
            item.official_split,
            item.raw_record_ref,
            item.record_index,
            item.object_key,
        )
        assert len(item.instance_id) == 64
        assert item.instance_id == item.instance_id.lower()
        int(item.instance_id, 16)


def test_manifest_raw_hash_exclusions_and_totals(bundle):
    manifest = bundle.manifest

    assert manifest["dataset_id"] == medmentions.DATASET_ID
    assert manifest["source_split"] == "official_train"
    assert manifest["adapter_version"] == medmentions.ADAPTER_VERSION
    assert manifest["label_registry_source"]
    assert manifest["label_registry_sha256"] == EXPECTED_REGISTRY_SHA256

    corpus_sha = hashlib.sha256(CORPUS_FILE.read_bytes()).hexdigest()
    pmid_sha = hashlib.sha256(PMID_FILE.read_bytes()).hexdigest()
    assert corpus_sha == EXPECTED_CORPUS_SHA256
    assert pmid_sha == EXPECTED_PMIDS_SHA256
    assert manifest["raw_sha256"] == {
        "corpus_pubtator.txt.gz": corpus_sha,
        "corpus_pubtator_pmids_trng.txt": pmid_sha,
    }

    assert manifest["exclusions"] == EXPECTED_EXCLUSIONS
    assert manifest["documents"] == EXPECTED_DOCUMENTS
    assert manifest["totals"] == EXPECTED_TOTALS
    assert manifest["k_full"] == EXPECTED_K_FULL
    assert manifest["k_eligible"] == EXPECTED_K_ELIGIBLE
    assert manifest["capped_inventory"] == EXPECTED_CAPPED_INVENTORY
    assert manifest["audit_only_capped_groups"] == 240


def test_label_counts_semantics(bundle):
    counts = bundle.label_counts
    assert len(counts) == 128
    assert sum(c.raw_positions for c in counts.values()) == EXPECTED_TOTALS["raw"]
    assert (
        sum(c.multilabel_positions for c in counts.values())
        == EXPECTED_TOTALS["multilabel"]
    )
    assert (
        sum(c.single_instances for c in counts.values())
        == EXPECTED_TOTALS["single"]
        == len(bundle.items)
    )

    item_counts = collections.Counter(item.label_id for item in bundle.items)
    for label_id, label_counts in counts.items():
        assert label_counts.single_instances == item_counts[label_id]
        assert label_counts.single_instances <= label_counts.raw_positions
        assert label_counts.multilabel_positions <= label_counts.raw_positions

    semantic_ids = {
        label.label_id for label in bundle.labels if label.k_full_member
    }
    assert sum(counts[label_id].raw_positions for label_id in semantic_ids) == (
        EXPECTED_SEMANTIC["raw"]
    )
    assert sum(counts[label_id].multilabel_positions for label_id in semantic_ids) == (
        EXPECTED_SEMANTIC["multilabel"]
    )
    assert sum(counts[label_id].single_instances for label_id in semantic_ids) == (
        EXPECTED_SEMANTIC["single"]
    )

    # T088 (Carbohydrate Sequence) is a frozen semantic label with zero
    # positions in the official train split; it stays in the registry with
    # zero counts and no items.
    t088 = counts["T088"]
    assert (t088.raw_positions, t088.multilabel_positions, t088.single_instances) == (
        0,
        0,
        0,
    )
    assert item_counts["T088"] == 0


def test_rebuilt_capacity_totals(bundle):
    rows = rebuild_rows(bundle)
    assert len(rows) == 128

    semantic = {
        label_id: row
        for label_id, row in rows.items()
        if bundle.label_map()[label_id].k_full_member
    }
    assert len(semantic) == EXPECTED_K_FULL
    assert sum(1 for row in semantic.values() if row.eligible) == EXPECTED_K_ELIGIBLE
    assert sum(
        1
        for label in bundle.labels
        if label.k_full_member and label.eligible
    ) == EXPECTED_K_ELIGIBLE
    assert sum(row.capped_total for row in semantic.values()) == EXPECTED_CAPPED_INVENTORY
    assert {
        role: sum(getattr(row, f"cap_{role}") for row in semantic.values() if row.eligible)
        for role in ("pilot", "target", "reserve")
    } == EXPECTED_ROLE_INVENTORY

    group_ids = {item.group_id for item in bundle.items}
    assert len(group_ids) == EXPECTED_TOTALS["groups"]


def test_record_indexes_and_objects_map_to_train_pmids(bundle, train_pmids):
    assert len(train_pmids) == EXPECTED_DOCUMENTS["train"]
    assert len(set(train_pmids)) == len(train_pmids)

    seen_groups = set()
    for item in bundle.items:
        assert item.raw_record_ref == "corpus_pubtator.txt.gz"
        assert train_pmids[item.record_index] == item.group_id
        assert item.group_id in train_pmids
        seen_groups.add(item.group_id)
        assert item.target is not None
        assert item.object_key == f"{item.target['start']}:{item.target['end']}"
    assert seen_groups == set(train_pmids)
