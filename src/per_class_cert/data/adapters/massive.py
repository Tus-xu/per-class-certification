"""MASSIVE 1.0 en-US intent adapter (contract section "MASSIVE_enUS").

Official raw bytes: ``en-US.jsonl`` from the MASSIVE 1.0 archive
(SHA-256 ``c70f75c6a543a26e249ec383df67733ad9b1066f6c0406c2e04a3f03356e407e``).
Only ``partition == "train"`` rows become source positions (11,514 rows, 60
intents).  Exclusions follow 03a §1 exactly and in this order:

1. cross-dataset near-key deletion using the frozen registry
   ``artifacts/raw/intent_cross_nearkeys.json`` (117 rows, 112 keys);
2. exact raw ``utt`` gold-intent conflict deletion among the surviving rows
   (6 rows; the conflicting text must still map to more than one intent after
   step 1).

Grouping is union-find over the retained rows sharing ``worker_id`` or
``near_key(utt)`` (660 components).  Each component is serialized as
``"MASSIVE-group-v1\\n"`` followed by lexicographically sorted ``w:<worker_id>``
lines and then lexicographically sorted ``t:<sha256(near_key)>`` lines, joined
with real newlines; ``group_id`` is the lower-case hex SHA-256 of that UTF-8
payload.  One single-label intent item is emitted per retained row with
``object_key=""`` (intent objects have no span), ``offset_basis="none"`` and
``record_index`` equal to the 0-based line index in ``en-US.jsonl``.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from ..contract import (
    DatasetBundle,
    LabelCounts,
    LabelRecord,
    count_label_positions,
    make_item,
)
from ..pipeline import mark_eligibility, rebuild_rows
from ..textnorm import near_key

DATASET_ID = "MASSIVE_enUS"
RAW_FILENAME = "en-US.jsonl"
REGISTRY_FILENAME = "intent_cross_nearkeys.json"
ADAPTER_VERSION = "massive-enus-v1"
SOURCE_SPLIT = "official_train"
GROUP_RULE_PREFIX = "MASSIVE-group-v1\n"
SOURCE_URI = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz"
LICENSE = "CC BY 4.0"


@dataclass(frozen=True)
class _TrainRow:
    """One official train position with its frozen grouping key."""

    line_index: int
    intent: str
    utt: str
    worker_id: str
    text_key: str


class _UnionFind:
    """Deterministic union-find over string-tagged component keys."""

    def __init__(self) -> None:
        self._parent: dict[tuple[str, str], tuple[str, str]] = {}

    def find(self, key: tuple[str, str]) -> tuple[str, str]:
        parent = self._parent.setdefault(key, key)
        root = key
        while parent != root:
            root = parent
            parent = self._parent.setdefault(root, root)
        while self._parent[key] != root:
            next_key = self._parent[key]
            self._parent[key] = root
            key = next_key
        return root

    def union(self, left: tuple[str, str], right: tuple[str, str]) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left != root_right:
            # Smaller root keeps the structure independent of input order.
            if root_left < root_right:
                self._parent[root_right] = root_left
            else:
                self._parent[root_left] = root_right


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _component_group_id(rows: Sequence[_TrainRow]) -> str:
    """Serialize one union-find component exactly as contract section MASSIVE_enUS."""
    workers = sorted({row.worker_id for row in rows})
    text_hashes = sorted(
        {_sha256_bytes(row.text_key.encode("utf-8")) for row in rows}
    )
    entries = [f"w:{worker}" for worker in workers] + [
        f"t:{text_hash}" for text_hash in text_hashes
    ]
    payload = GROUP_RULE_PREFIX + "\n".join(entries)
    return _sha256_bytes(payload.encode("utf-8"))


def _load_rows(raw_path: Path) -> tuple[list[_TrainRow], int]:
    """Read ``en-US.jsonl`` and return official-train rows plus non-train count.

    ``record_index`` must stay the 0-based line index in the file, so the
    enumeration advances over every line (including test/dev rows).
    """
    rows: list[_TrainRow] = []
    non_train = 0
    with open(raw_path, encoding="utf-8") as handle:
        for line_index, line in enumerate(handle):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("partition") != "train":
                non_train += 1
                continue
            utt = record["utt"]
            intent = record["intent"]
            worker_id = record["worker_id"]
            if not isinstance(utt, str) or not isinstance(intent, str):
                raise ValueError(f"bad train record at line {line_index}")
            if not isinstance(worker_id, str) or not worker_id:
                raise ValueError(f"missing worker_id at line {line_index}")
            text_key = near_key(utt)
            if not text_key:
                raise ValueError(f"empty near_key at line {line_index}")
            rows.append(
                _TrainRow(
                    line_index=line_index,
                    intent=intent,
                    utt=utt,
                    worker_id=worker_id,
                    text_key=text_key,
                )
            )
    return rows, non_train


def load(raw_dir: Path) -> DatasetBundle:
    """Convert official MASSIVE en-US bytes into a ``DatasetBundle``."""
    raw_dir = Path(raw_dir)
    raw_path = raw_dir / RAW_FILENAME
    registry_path = raw_dir.parent / REGISTRY_FILENAME
    if not raw_path.is_file():
        raise FileNotFoundError(f"MASSIVE raw file missing: {raw_path}")
    if not registry_path.is_file():
        raise FileNotFoundError(f"intent near-key registry missing: {registry_path}")

    raw_sha256 = _sha256_file(raw_path)
    registry_sha256 = _sha256_file(registry_path)
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    frozen_sha = registry.get("raw_sha256", {}).get(f"{DATASET_ID}/{RAW_FILENAME}")
    if frozen_sha is not None and frozen_sha != raw_sha256:
        raise ValueError(
            "en-US.jsonl SHA-256 does not match the frozen near-key registry: "
            f"{raw_sha256} != {frozen_sha}"
        )
    registry_keys = set(registry["datasets"][DATASET_ID])
    if registry.get("counts", {}).get(DATASET_ID) not in (None, len(registry_keys)):
        raise ValueError("near-key registry count is inconsistent with its key list")

    rows, non_train_rows = _load_rows(raw_path)

    raw_intents_by_text: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        raw_intents_by_text[row.utt].add(row.intent)
    raw_conflict_texts = {
        text for text, intents in raw_intents_by_text.items() if len(intents) > 1
    }

    # Rule 1: cross-dataset near-key deletion first.
    cross_deleted = [row for row in rows if row.text_key in registry_keys]
    remaining = [row for row in rows if row.text_key not in registry_keys]

    # Rule 2: exact raw ``utt`` gold-intent conflicts among surviving rows.
    intents_by_text: dict[str, set[str]] = defaultdict(set)
    for row in remaining:
        intents_by_text[row.utt].add(row.intent)
    conflict_texts = {text for text, intents in intents_by_text.items() if len(intents) > 1}
    conflict_deleted = [row for row in remaining if row.utt in conflict_texts]
    kept = [row for row in remaining if row.utt not in conflict_texts]

    # Union-find over retained rows sharing worker_id or near_key(utt).
    union_find = _UnionFind()
    for row in kept:
        union_find.union(("w", row.worker_id), ("t", row.text_key))
    components: dict[tuple[str, str], list[_TrainRow]] = defaultdict(list)
    for row in kept:
        components[union_find.find(("w", row.worker_id))].append(row)

    group_by_line: dict[int, str] = {}
    for component_rows in components.values():
        group_id = _component_group_id(component_rows)
        for row in component_rows:
            group_by_line[row.line_index] = group_id

    # Label universe is frozen on the raw train partition before exclusions.
    label_ids = sorted({row.intent for row in rows})
    labels = [
        LabelRecord(
            label_id=label_id,
            canonical_name=label_id,
            source_code=label_id,
            aliases=(),
            k_full_member=True,
            eligible=False,
        )
        for label_id in label_ids
    ]
    label_counts = {label_id: LabelCounts() for label_id in label_ids}
    for row in rows:
        count_label_positions([row.intent], label_counts)

    items = []
    for row in kept:
        items.append(
            make_item(
                dataset_id=DATASET_ID,
                official_split=SOURCE_SPLIT,
                raw_record_ref=RAW_FILENAME,
                record_index=row.line_index,
                object_key="",
                group_id=group_by_line[row.line_index],
                label_id=row.intent,
                context=row.utt,
                target=None,
                offset_basis="none",
            )
        )
        label_counts[row.intent].single_instances += 1

    unique_groups = len({item.group_id for item in items})
    totals = {
        "raw": len(rows),
        "multilabel": sum(counts.multilabel_positions for counts in label_counts.values()),
        "single": len(items),
        "groups": unique_groups,
    }
    manifest = {
        "dataset_id": DATASET_ID,
        "raw_sha256": {
            RAW_FILENAME: raw_sha256,
            REGISTRY_FILENAME: registry_sha256,
        },
        "adapter_version": ADAPTER_VERSION,
        "source_split": SOURCE_SPLIT,
        "source_uri": SOURCE_URI,
        "license": LICENSE,
        "label_registry_source": (
            "official en-US.jsonl train partition 'intent' field, frozen before "
            f"exclusions ({len(label_ids)} intents); cross-dataset near-key list "
            f"from artifacts/raw/{REGISTRY_FILENAME} ({len(registry_keys)} keys)"
        ),
        "exclusions": {
            "cross_dataset_near_key_deleted": len(cross_deleted),
            "same_text_intent_conflict_deleted": len(conflict_deleted),
            "non_train_partition_rows": non_train_rows,
        },
        "totals": totals,
        "group_rule": (
            "union-find over retained rows sharing worker_id or near_key(utt); "
            "component id = sha256('MASSIVE-group-v1\\n' + sorted 'w:<worker_id>' "
            "lines + sorted 't:<sha256(near_key)>' lines, joined with real newlines)"
        ),
        "independent_group_quality": (
            "worker_id + near_key proxy components; not independent authors or documents"
        ),
        "notes": {
            "ordering": (
                "cross-dataset near_key deletion precedes exact-utt intent "
                "conflict deletion; conflict rows are counted only after step 1"
            ),
            "conflict_texts_after_cross_deletion": len(conflict_texts),
            "conflict_texts_before_cross_deletion": len(raw_conflict_texts),
            "record_index": (
                "0-based line index in en-US.jsonl (all partitions share the file; "
                "excluded rows keep their index)"
            ),
            "object_key": "empty string for intent objects; offset_basis='none'",
            "multilabel": "intent task is single-label; no multilabel positions exist",
        },
    }
    bundle = DatasetBundle(
        dataset_id=DATASET_ID,
        official_split=SOURCE_SPLIT,
        labels=labels,
        items=items,
        label_counts=label_counts,
        manifest=manifest,
    )
    mark_eligibility(bundle)
    rebuilt = rebuild_rows(bundle)
    manifest["k_full"] = sum(1 for label in bundle.labels if label.k_full_member)
    manifest["k_eligible"] = sum(1 for row in rebuilt.values() if row.eligible)
    manifest["capped_inventory"] = sum(row.capped_total for row in rebuilt.values())
    return bundle
