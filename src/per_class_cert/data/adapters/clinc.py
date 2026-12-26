"""CLINC150 intent adapter (contract section "CLINC150"; 03a "CLINC150").

Official source: ``data_full.json`` from clinc/oos-eval commit
828f8093932c8fe6ca7936c3d2e52903b1c523de.  Only the ``train`` split is
used and label ``oos`` is dropped: out-of-scope intent detection is a
different task, so the frozen semantic label set is the 150 in-scope
intents.

Rule order (03a §1): every raw train row's ``near_key`` is looked up in the
frozen cross-dataset registry; matching rows are deleted first.  Rows sharing
one exact raw text across different gold intents would then be deleted
(none observed for CLINC150).  Each surviving row is one single-label intent
item; its group is ``sha256(near_key(text))``, a text near-duplicate proxy
because the official JSON carries no worker IDs.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..contract import (
    DatasetBundle,
    LabelCounts,
    LabelRecord,
    count_label_positions,
    make_item,
)
from ..pipeline import mark_eligibility
from ..textnorm import near_key

DATASET_ID = "CLINC150"
SOURCE_SPLIT = "official_train"
ADAPTER_VERSION = "clinc150-adapter-v1"
RAW_FILENAME = "data_full.json"
REGISTRY_FILENAME = "intent_cross_nearkeys.json"
OOS_LABEL = "oos"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_registry(raw_dir: Path) -> tuple[set[str], str]:
    """Load the frozen cross-dataset near-key list for CLINC150."""
    registry_path = raw_dir.parent / REGISTRY_FILENAME
    if not registry_path.is_file():
        raise FileNotFoundError(
            f"{DATASET_ID}: missing frozen near-key registry {registry_path}"
        )
    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    try:
        listed = payload["datasets"][DATASET_ID]
        declared = payload["counts"][DATASET_ID]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"{DATASET_ID}: malformed near-key registry {registry_path}"
        ) from exc
    if not isinstance(listed, list) or not all(isinstance(key, str) for key in listed):
        raise ValueError(f"{DATASET_ID}: registry keys must be strings")
    keys = set(listed)
    if len(keys) != len(listed):
        raise ValueError(f"{DATASET_ID}: duplicate near-key registry entries")
    if declared != len(keys):
        raise ValueError(
            f"{DATASET_ID}: registry count mismatch "
            f"(declared {declared}, actual {len(keys)})"
        )
    return keys, _sha256_file(registry_path)


def _load_train(raw_path: Path) -> list[tuple[str, str]]:
    payload = json.loads(raw_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "train" not in payload:
        raise ValueError(f"{RAW_FILENAME}: missing top-level 'train' list")
    raw_train = payload["train"]
    if not isinstance(raw_train, list):
        raise ValueError(f"{RAW_FILENAME}: 'train' must be a list")
    records: list[tuple[str, str]] = []
    for index, record in enumerate(raw_train):
        if (
            not isinstance(record, list)
            or len(record) != 2
            or not all(isinstance(value, str) for value in record)
        ):
            raise ValueError(
                f"{RAW_FILENAME}: malformed train record at index {index}"
            )
        text, label = record
        if not label:
            raise ValueError(f"{RAW_FILENAME}: empty label at index {index}")
        records.append((text, label))
    return records


def load(raw_dir: Path) -> DatasetBundle:
    raw_dir = Path(raw_dir)
    raw_path = raw_dir / RAW_FILENAME
    if not raw_path.is_file():
        raise FileNotFoundError(f"{DATASET_ID}: missing raw file {raw_path}")

    registry_keys, registry_sha256 = _load_registry(raw_dir)
    train = _load_train(raw_path)

    # Position counts are taken before any adapter exclusion (03a `raw`).
    counts: dict[str, LabelCounts] = {}
    in_scope: list[tuple[int, str, str]] = []
    oos_rows = 0
    for index, (text, label) in enumerate(train):
        if label == OOS_LABEL:
            oos_rows += 1
            continue
        count_label_positions([label], counts)
        in_scope.append((index, text, label))

    # 1) cross-dataset near-key deletion (frozen registry), then
    # 2) exact-raw-text gold-conflict deletion among survivors.
    survivors: list[tuple[int, str, str, str]] = []
    empty_near_key_rows = 0
    cross_dataset_rows = 0
    for index, text, label in in_scope:
        key = near_key(text)
        if not key:
            empty_near_key_rows += 1
            continue
        if key in registry_keys:
            cross_dataset_rows += 1
            continue
        survivors.append((index, text, label, key))

    labels_by_text: dict[str, set[str]] = {}
    for _, text, label, _ in survivors:
        labels_by_text.setdefault(text, set()).add(label)
    conflicting_texts = {
        text for text, labels in labels_by_text.items() if len(labels) > 1
    }
    conflict_rows = sum(1 for _, text, _, _ in survivors if text in conflicting_texts)
    kept = [
        row for row in survivors if row[1] not in conflicting_texts
    ]

    group_ids_by_row = [
        hashlib.sha256(key.encode("utf-8")).hexdigest()
        for _, _, _, key in kept
    ]

    items = []
    for (index, text, label, _), group_id in zip(kept, group_ids_by_row):
        items.append(
            make_item(
                dataset_id=DATASET_ID,
                official_split=SOURCE_SPLIT,
                raw_record_ref=RAW_FILENAME,
                record_index=index,
                object_key="",
                group_id=group_id,
                label_id=label,
                context=text,
                target=None,
                offset_basis="none",
            )
        )
        counts[label].single_instances += 1

    labels = [
        LabelRecord(
            label_id=label_id,
            canonical_name=label_id,
            source_code=None,
            aliases=(),
            k_full_member=True,
            eligible=False,
        )
        for label_id in sorted(counts)
    ]

    manifest = {
        "dataset_id": DATASET_ID,
        "raw_sha256": {RAW_FILENAME: _sha256_file(raw_path)},
        "adapter_version": ADAPTER_VERSION,
        "source_split": SOURCE_SPLIT,
        "label_registry_source": (
            "data_full.json 'train' intent labels "
            "(150 in-scope classes; 'oos' excluded)"
        ),
        "group_rule": "sha256(near_key(text).encode('utf-8')).hexdigest()",
        "near_key_registry": {
            "filename": REGISTRY_FILENAME,
            "sha256": registry_sha256,
            "keys": len(registry_keys),
        },
        "exclusions": {
            "cross_dataset_near_key_rows": cross_dataset_rows,
            "same_text_label_conflict_rows": conflict_rows,
            "empty_near_key_rows": empty_near_key_rows,
            "oos_label_rows": oos_rows,
        },
        "totals": {
            "raw": len(in_scope),
            "multilabel": sum(c.multilabel_positions for c in counts.values()),
            "single": len(items),
            "groups": len(set(group_ids_by_row)),
        },
        "notes": (
            "CLINC150 official train only; 150 in-scope intent classes; "
            "cross-dataset near_key deletion applied before the same-text "
            "conflict check; one item per surviving row; group_id = SHA-256 "
            "of near_key(text); intent targets are None (offset_basis='none')."
        ),
    }

    bundle = DatasetBundle(
        dataset_id=DATASET_ID,
        official_split=SOURCE_SPLIT,
        labels=labels,
        items=items,
        label_counts=counts,
        manifest=manifest,
    )
    return mark_eligibility(bundle)
