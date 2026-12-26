"""Acceptance tests for the Re-DocRED adapter against 03b.

The audit must reproduce every one of the 96 per-class 03b cells exactly
(``train_pairs_with_label_post_source_dedup`` /
``train_multirelation_pairs_with_label_post_source_dedup`` /
``train_single_relation_pairs_post_source_dedup`` / distinct titles / P/T/R /
eligible / caps).  Provenance checks (raw SHA-256, the three excluded
source-shared titles, document/record-index mapping, target surfaces,
instance ids, K/K_e/inventory) guard the frozen data-lock contract.
"""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path

import pytest

from per_class_cert.data.adapters import redocred
from per_class_cert.data.audit import assert_ok
from per_class_cert.data.contract import make_instance_id
from per_class_cert.data.pipeline import rebuild_rows
from per_class_cert.data.reference import load_doc_reference

REPO_ROOT = Path(__file__).resolve().parents[2]
BOOK_ROOT = REPO_ROOT.parent
RAW_DIR = REPO_ROOT / "artifacts" / "raw" / "redocred"

pytestmark = pytest.mark.skipif(not RAW_DIR.exists(), reason="Requires downloaded third-party raw corpus in artifacts/raw/")
RAW_FILE = RAW_DIR / "train_revised.json"
REFERENCE_TSV = REPO_ROOT / "data" / "registries" / "redocred_labels.tsv"

OFFICIAL_SHA256 = (
    "c40a137a1c57f3e2daaf5ebf511eaa1518f9305ffaa3052d46271921a91826f2"
)
EXPECTED_TOTALS = {"raw": 85844, "multilabel": 35446, "single": 50398, "groups": 3043}
EXPECTED_DOCUMENTS = 3053
EXPECTED_EXCLUDED_DOCUMENTS = 3
EXPECTED_K_FULL = 96
EXPECTED_K_ELIGIBLE = 66
EXPECTED_CAPPED_INVENTORY = 11083
EXPECTED_ROLE_INVENTORY = {"pilot": 2486, "target": 4147, "reserve": 4450}
EXCLUDED_TITLES = ("Hurricane Flora", "Tallinn Offensive", "Warped Tour")


@pytest.fixture(scope="module")
def bundle():
    return redocred.load(RAW_DIR)


@pytest.fixture(scope="module")
def documents():
    return json.loads(RAW_FILE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def reference():
    return load_doc_reference(REFERENCE_TSV, redocred.DATASET_ID)


def _canonical_context(sents):
    """Independent re-implementation of the canonical token-joined context."""
    texts = [" ".join(tokens) for tokens in sents]
    offsets = []
    cursor = 0
    for text in texts:
        offsets.append(cursor)
        cursor += len(text) + 1
    return " ".join(texts), offsets


def _mention_span(context, sentence_offsets, sents, mention):
    """Independent re-computation of one mention span from sent_id + pos."""
    sid = mention["sent_id"]
    start_token, end_token = mention["pos"]
    tokens = sents[sid]
    start = sentence_offsets[sid] + sum(
        len(token) + 1 for token in tokens[:start_token]
    )
    end = sentence_offsets[sid] + sum(
        len(token) + 1 for token in tokens[:end_token]
    ) - 1
    return start, end, context[start:end]


def _expected_indices(documents):
    """Kept documents that contribute at least one single-relation pair."""
    expected = set()
    for index, document in enumerate(documents):
        if document["title"] in EXCLUDED_TITLES:
            continue
        pairs = collections.defaultdict(set)
        for label in document["labels"]:
            pairs[(label["h"], label["t"])].add(label["r"])
        if any(len(codes) == 1 for codes in pairs.values()):
            expected.add(index)
    return expected


def test_dataset_identity_and_label_registry(bundle, reference):
    assert redocred.DATASET_ID == "redocred"
    assert bundle.dataset_id == redocred.DATASET_ID
    assert bundle.official_split == "official_train"
    assert len(bundle.labels) == EXPECTED_K_FULL
    assert len({label.label_id for label in bundle.labels}) == EXPECTED_K_FULL
    assert all(label.k_full_member for label in bundle.labels)
    assert {label.label_id for label in bundle.labels} == set(reference)
    for label in bundle.labels:
        assert label.canonical_name == reference[label.label_id].name
        assert isinstance(label.eligible, bool)


def test_audit_matches_frozen_03b_reference(bundle, reference):
    assert len(reference) == EXPECTED_K_FULL

    result = assert_ok(bundle, reference)

    assert result.ok
    assert result.diffs == []
    assert result.checked_labels == EXPECTED_K_FULL


def test_every_target_surface_equals_context_slice(bundle):
    """Relation items are never intent items: target is a head/tail pair."""
    checked_spans = 0
    for item in bundle.items:
        assert item.offset_basis == "char"
        target = item.target
        assert isinstance(target, dict)
        assert set(target) == {"head", "tail"}
        for side in ("head", "tail"):
            spans = target[side]
            assert isinstance(spans, list) and spans
            pairs = [(span["start"], span["end"]) for span in spans]
            assert pairs == sorted(pairs)
            for span in spans:
                assert set(span) == {"start", "end", "surface"}
                start, end = span["start"], span["end"]
                assert isinstance(start, int) and isinstance(end, int)
                assert 0 <= start < end <= len(item.context)
                assert item.context[start:end] == span["surface"]
                checked_spans += 1
    # 177,154 head/tail mentions across the 50,398 single-relation items.
    assert checked_spans == 177154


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


def test_manifest_raw_hash_exclusions_and_totals(bundle, documents):
    manifest = bundle.manifest

    assert manifest["dataset_id"] == redocred.DATASET_ID
    assert manifest["source_split"] == "official_train"
    assert manifest["adapter_version"] == redocred.ADAPTER_VERSION
    assert manifest["label_registry_source"]

    raw_sha = hashlib.sha256(RAW_FILE.read_bytes()).hexdigest()
    assert manifest["raw_sha256"] == {"train_revised.json": raw_sha}
    assert raw_sha == OFFICIAL_SHA256

    exclusions = manifest["exclusions"]
    assert exclusions["source_shared_titles"] == EXPECTED_EXCLUDED_DOCUMENTS
    for title in EXCLUDED_TITLES:
        assert exclusions[f"source_shared_title:{title}"] == 1
        actual = sum(1 for document in documents if document["title"] == title)
        assert actual == 1

    assert manifest["totals"] == EXPECTED_TOTALS
    assert manifest["k_full"] == EXPECTED_K_FULL
    assert manifest["k_eligible"] == EXPECTED_K_ELIGIBLE
    assert manifest["capped_inventory"] == EXPECTED_CAPPED_INVENTORY

    doc_totals = manifest["documents"]
    assert doc_totals["raw"] == EXPECTED_DOCUMENTS
    assert doc_totals["excluded"] == EXPECTED_EXCLUDED_DOCUMENTS
    assert doc_totals["kept"] == EXPECTED_DOCUMENTS - EXPECTED_EXCLUDED_DOCUMENTS
    assert doc_totals["kept_without_labels"] == 3
    assert doc_totals["kept_without_single_relation_pair"] == 7
    assert doc_totals["groups_with_single_relation_items"] == EXPECTED_TOTALS["groups"]


def test_label_counts_semantics(bundle):
    counts = bundle.label_counts
    assert len(counts) == EXPECTED_K_FULL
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
    # K=96 is the frozen registry; P607 has zero single-relation pairs (every
    # position is multi-relation), so it contributes no items.
    assert set(item_counts) <= {label.label_id for label in bundle.labels}
    assert sum(1 for label_id, c in counts.items() if c.single_instances == 0) == 1
    assert counts["P607"].single_instances == 0


def test_rebuilt_capacity_totals(bundle, documents):
    rows = rebuild_rows(bundle)
    assert len(rows) == EXPECTED_K_FULL
    assert sum(1 for row in rows.values() if row.eligible) == EXPECTED_K_ELIGIBLE
    assert sum(1 for label in bundle.labels if label.eligible) == EXPECTED_K_ELIGIBLE
    assert sum(row.capped_total for row in rows.values()) == EXPECTED_CAPPED_INVENTORY
    # The 2,486/4,147/4,450 inventory is the eligible classes' capped groups.
    assert {
        role: sum(
            getattr(row, f"cap_{role}") for row in rows.values() if row.eligible
        )
        for role in ("pilot", "target", "reserve")
    } == EXPECTED_ROLE_INVENTORY
    group_ids = {item.group_id for item in bundle.items}
    assert len(group_ids) == EXPECTED_TOTALS["groups"]
    assert group_ids <= {document["title"] for document in documents}


def test_record_indexes_map_to_official_documents(bundle, documents):
    assert len(documents) == EXPECTED_DOCUMENTS
    excluded_indices = {
        index
        for index, document in enumerate(documents)
        if document["title"] in EXCLUDED_TITLES
    }
    assert len(excluded_indices) == EXPECTED_EXCLUDED_DOCUMENTS

    seen_indices = set()
    for item in bundle.items:
        document = documents[item.record_index]
        assert document["title"] == item.group_id
        context, sentence_offsets = _canonical_context(document["sents"])
        assert item.context == context
        head_text, tail_text = item.object_key.split(":")
        head, tail = int(head_text), int(tail_text)
        assert item.object_key == f"{head}:{tail}"
        relations = {
            label["r"]
            for label in document["labels"]
            if (label["h"], label["t"]) == (head, tail)
        }
        assert relations == {item.label_id}
        for side, vertex_index in (("head", head), ("tail", tail)):
            mentions = document["vertexSet"][vertex_index]
            expected = sorted(
                (
                    _mention_span(context, sentence_offsets, document["sents"], mention)
                    for mention in mentions
                ),
                key=lambda span: (span[0], span[1]),
            )
            actual = [
                (span["start"], span["end"], span["surface"])
                for span in item.target[side]
            ]
            assert actual == expected
        seen_indices.add(item.record_index)

    assert seen_indices == _expected_indices(documents)
    assert not (seen_indices & excluded_indices)


def test_excluded_titles_contribute_no_items(bundle, documents):
    excluded_indices = {
        index
        for index, document in enumerate(documents)
        if document["title"] in EXCLUDED_TITLES
    }
    assert len(excluded_indices) == EXPECTED_EXCLUDED_DOCUMENTS
    assert not {item.group_id for item in bundle.items} & set(EXCLUDED_TITLES)

    manifest = bundle.manifest
    assert manifest["pre_exclusion_totals"] == {
        "raw": 85932,
        "multilabel": 35488,
        "single_positions": 50444,
    }
    for item in bundle.items:
        assert item.record_index not in excluded_indices
