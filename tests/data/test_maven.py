"""Acceptance tests for the MAVEN adapter (tacl-r1 data rebuild).

Gates: the frozen 03b per-class TSV must be reproduced cell by cell with zero
audit diffs; every item target must cut back from ``context``; instance ids
must be unique and recomputable; the manifest must pin the raw SHA-256,
exclusion counts and totals.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from per_class_cert.data.adapters import maven
from per_class_cert.data.audit import assert_ok
from per_class_cert.data.contract import make_instance_id
from per_class_cert.data.pipeline import rebuild_rows
from per_class_cert.data.reference import load_doc_reference

REPO_ROOT = Path(__file__).resolve().parents[2]
BOOK_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = REPO_ROOT / "artifacts" / "raw" / "MAVEN"

pytestmark = pytest.mark.skipif(not RAW_DIR.exists(), reason="Requires downloaded third-party raw corpus in artifacts/raw/")
REFERENCE_TSV = REPO_ROOT / "data" / "registries" / "maven_labels.tsv"

# Frozen official MAVEN_train.jsonl snapshot (03b / CHECKPOINTS).
OFFICIAL_TRAIN_SHA256 = (
    "232e88b1cdb5ce8d7042bca74586bcb01777d76babc5a5c27e351ea70b7995bb"
)
RAW_REF = "MAVEN_train.jsonl"

PTB_TO_SURFACE = {
    "-LRB-": "(",
    "-RRB-": ")",
    "-LSB-": "[",
    "-RSB-": "]",
    "-LCB-": "{",
    "-RCB-": "}",
    "``": '"',
    "''": '"',
}


@pytest.fixture(scope="module")
def bundle():
    return maven.load(RAW_DIR)


@pytest.fixture(scope="module")
def reference():
    return load_doc_reference(REFERENCE_TSV, "maven")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_dataset_identity(bundle):
    assert maven.DATASET_ID == "maven"
    assert bundle.dataset_id == "maven"
    assert bundle.official_split == "official_train"
    assert bundle.manifest["source_split"] == "official_train"
    assert len(bundle.items) == 77_993
    for item in bundle.items:
        assert item.dataset_id == "maven"
        assert item.official_split == "official_train"
        assert item.raw_record_ref == RAW_REF
        assert item.offset_basis == "char"


def test_label_registry(bundle, reference):
    labels = bundle.labels
    assert len(labels) == 168
    assert len(reference) == 168
    ids = [lab.label_id for lab in labels]
    assert ids == [str(i) for i in range(1, 169)]
    assert all(lab.k_full_member for lab in labels)
    names = [lab.canonical_name for lab in labels]
    assert len(set(names)) == 168
    for lab in labels:
        assert lab.canonical_name == reference[lab.label_id].name
        assert lab.source_code == lab.label_id
    assert set(bundle.label_counts) == set(ids)
    assert set(bundle.label_map()) == set(ids)


def test_audit_reproduces_03b_with_zero_diffs(bundle, reference):
    result = assert_ok(bundle, reference)
    assert result.ok
    assert result.diffs == []
    assert result.checked_labels == 168


def test_every_target_cuts_back_from_context(bundle):
    checked = 0
    for item in bundle.items:
        target = item.target
        # MAVEN is an event task: intent-style target=None must never appear.
        assert target is not None
        assert list(target) == ["start", "end", "surface"]
        start, end, surface = target["start"], target["end"], target["surface"]
        assert isinstance(start, int) and isinstance(end, int)
        assert isinstance(surface, str) and surface
        assert 0 <= start < end <= len(item.context)
        assert item.context[start:end] == surface
        checked += 1
    assert checked == 77_993


def test_instance_ids_unique_and_recomputable(bundle):
    seen: set[str] = set()
    for item in bundle.items:
        expected = make_instance_id(
            item.dataset_id,
            item.official_split,
            item.raw_record_ref,
            item.record_index,
            item.object_key,
        )
        assert item.instance_id == expected
        assert item.instance_id not in seen
        seen.add(item.instance_id)
    assert len(seen) == len(bundle.items) == 77_993


def test_object_keys_group_ids_and_contexts_track_raw_records(bundle):
    items_by_doc: dict[int, list] = defaultdict(list)
    for item in bundle.items:
        items_by_doc[item.record_index].append(item)

    checked = 0
    documents = 0
    with open(RAW_DIR / RAW_REF, encoding="utf-8") as handle:
        for record_index, line in enumerate(handle):
            doc = json.loads(line)
            documents += 1
            context = "\n".join(part["sentence"] for part in doc["content"])
            items = items_by_doc[record_index]
            assert items  # every official-train document contributes items
            for item in items:
                assert item.group_id == doc["id"]
                assert item.context == context
                fields = item.object_key.split(":")
                assert len(fields) == 3
                sent_id, token_start, token_end = (int(v) for v in fields)
                assert 0 <= sent_id < len(doc["content"])
                tokens = doc["content"][sent_id]["tokens"]
                assert 0 <= token_start < token_end <= len(tokens)
                norm_surface = " ".join(
                    PTB_TO_SURFACE.get(token, token)
                    for token in tokens[token_start:token_end]
                )
                assert norm_surface.lower() == item.target["surface"].lower()
                checked += 1

    assert documents == 2_913
    assert set(items_by_doc) == set(range(documents))
    assert checked == 77_993


def test_manifest_pins_raw_sha256_exclusions_and_totals(bundle):
    manifest = bundle.manifest
    assert manifest["dataset_id"] == "maven"
    assert manifest["source_split"] == "official_train"
    assert manifest["adapter_version"] == maven.ADAPTER_VERSION
    assert isinstance(manifest["label_registry_source"], str) and manifest[
        "label_registry_source"
    ]

    raw_path = RAW_DIR / RAW_REF
    raw_sha = _sha256(raw_path)
    assert manifest["raw_sha256"] == {RAW_REF: raw_sha}
    assert raw_sha == OFFICIAL_TRAIN_SHA256
    assert manifest["raw_bytes"] == raw_path.stat().st_size

    exclusions = manifest["exclusions"]
    assert isinstance(exclusions, dict) and exclusions
    assert all(isinstance(v, int) and v >= 0 for v in exclusions.values())
    assert exclusions["multi_type_positions_excluded"] == 0
    assert exclusions["duplicate_position_mentions_merged"] == 0
    assert exclusions["documents_excluded"] == 0
    assert exclusions["trigger_alignment_failures"] == 0

    totals = manifest["totals"]
    assert totals["raw"] == 77_993
    assert totals["multilabel"] == 0
    assert totals["single"] == len(bundle.items) == 77_993
    assert totals["groups"] == 2_913
    assert totals["raw"] == sum(c.raw_positions for c in bundle.label_counts.values())

    sources = manifest["source_annotations"]
    assert sources["documents"] == 2_913
    assert sources["events"] == 73_496
    assert sources["trigger_mentions"] == 77_993
    assert sources["negative_triggers"] == 323_992
    assert manifest["negative_triggers_used"] is False
    assert manifest["official_valid_file_used"] is False

    alignment = manifest["trigger_alignment"]
    assert alignment["failures"] == 0
    assert alignment["aligned_mentions"] == alignment["total_mentions"] == 77_993


def test_label_counts_and_single_attribution(bundle, reference):
    attribution: Counter[str] = Counter(item.label_id for item in bundle.items)
    for label_id, counts in bundle.label_counts.items():
        assert counts.multilabel_positions == 0
        assert counts.single_instances == attribution[label_id]
        assert counts.raw_positions == reference[label_id].raw
        assert counts.single_instances == reference[label_id].single_instances
    assert sum(attribution.values()) == 77_993
    assert set(attribution) == set(bundle.label_map())


def test_capacity_eligibility_and_inventory(bundle):
    rows = rebuild_rows(bundle)
    assert len(rows) == 168
    eligible = [row for row in rows.values() if row.eligible]
    assert len(eligible) == 128
    assert sum(1 for lab in bundle.labels if lab.k_full_member) == 168
    assert sum(1 for lab in bundle.labels if lab.eligible) == 128
    assert sum(row.single_instances for row in rows.values()) == 77_993
    assert sum(row.cap_pilot for row in eligible) == 5_315
    assert sum(row.cap_target for row in eligible) == 9_701
    assert sum(row.cap_reserve for row in eligible) == 9_844
    assert sum(row.capped_total for row in rows.values()) == 24_860
    assert sum(
        row.cap_pilot + row.cap_target + row.cap_reserve for row in eligible
    ) == 24_860
