"""BANKING77 intent adapter (03a section 5; contract section "BANKING77").

Official raw bytes in ``artifacts/raw/BANKING77``:

* ``train.csv`` -- author train CSV (SHA-256 ``b06e26ac...cbc664b``), header
  ``text,category``, 10,003 data rows, every row one single-label intent.
* ``categories.json`` -- official 77-category list (SHA-256 ``53261da8...32b63``).

Reproduction rules (03a section 1):

* one source position per CSV data row; ``raw_positions`` counts all 10,003
  rows before any exclusion and ``single_instances`` counts surviving rows;
* rows with an empty ``near_key`` are not groupable and are dropped first;
* rows whose ``near_key(text)`` occurs in the frozen cross-dataset registry
  ``artifacts/raw/intent_cross_nearkeys.json`` (7 keys for BANKING77) are
  deleted next;
* rows whose exact raw text maps to more than one gold category are deleted
  after the cross-dataset step (0 rows for BANKING77);
* ``group_id = sha256(near_key(text).encode("utf-8")).hexdigest()`` (text
  near-duplicate proxy; the author train file carries no worker ids);
* one item per surviving row: ``raw_record_ref="train.csv"``,
  ``record_index`` = 0-based CSV data-row index (deleted rows still consume
  their index), ``object_key=""``, context = raw ``text``, ``target=None``,
  ``offset_basis="none"``.

Reference target (03a "### BANKING77"): 10,003 raw rows -> 9,996 kept rows /
9,986 groups, K_e = 72.  10 near-key groups contain two same-label rows each.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from ..contract import (
    DatasetBundle,
    LabelCounts,
    LabelRecord,
    count_label_positions,
    make_item,
)
from ..pipeline import mark_eligibility
from ...roles import assign_role
from ..textnorm import near_key

DATASET_ID = "BANKING77"
ADAPTER_VERSION = "banking77-adapter-v1"
OFFICIAL_SPLIT = "official_train"
RAW_RECORD_REF = "train.csv"
CATEGORIES_FILENAME = "categories.json"
_REGISTRY_FILENAME = "intent_cross_nearkeys.json"

_SOURCE_URI = (
    "https://github.com/PolyAI-LDN/task-specific-datasets/blob/"
    "57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/train.csv"
)

# Frozen official bytes (03a section 4).  A mismatch means the raw snapshot is
# not the official one, so the rebuild must stop instead of auditing a
# different dataset.
_EXPECTED_RAW_SHA256 = {
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "categories.json": "53261da888122daf2d120d925458631d9619e15d82e56052e7a42e535ce32b63",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_categories(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"{path}: expected a non-empty JSON list of categories")
    if not all(isinstance(name, str) and name for name in payload):
        raise ValueError(f"{path}: category entries must be non-empty strings")
    if len(set(payload)) != len(payload):
        raise ValueError(f"{path}: duplicate category names")
    return list(payload)


def _read_train_csv(path: Path) -> list[tuple[int, str, str]]:
    """Return ``(record_index, text, category)`` for every CSV data row."""
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError(f"{path}: empty CSV") from None
        if header != ["text", "category"]:
            raise ValueError(f"{path}: unexpected header {header!r}")
        rows: list[tuple[int, str, str]] = []
        for record_index, cells in enumerate(reader):
            if len(cells) != 2:
                raise ValueError(
                    f"{path}: data row {record_index} has {len(cells)} fields, expected 2"
                )
            rows.append((record_index, cells[0], cells[1]))
    if not rows:
        raise ValueError(f"{path}: no data rows")
    return rows


def _load_deletion_keys(raw_dir: Path, train_sha256: str) -> tuple[Path, frozenset[str]]:
    """Load this dataset's frozen cross-dataset near-key deletion list."""
    path = raw_dir.parent / _REGISTRY_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"{DATASET_ID}: missing near-key registry {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    try:
        keys = payload["datasets"][DATASET_ID]
        declared = payload["counts"][DATASET_ID]
        recorded_train_sha = payload["raw_sha256"][f"{DATASET_ID}/{RAW_RECORD_REF}"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{path}: incomplete registry for {DATASET_ID}: {exc!r}") from exc
    if not isinstance(keys, list) or not all(isinstance(k, str) and k for k in keys):
        raise ValueError(f"{path}: {DATASET_ID} keys must be non-empty strings")
    if len(set(keys)) != len(keys):
        raise ValueError(f"{path}: duplicate {DATASET_ID} near keys")
    if declared != len(keys):
        raise ValueError(
            f"{path}: declared {DATASET_ID} count {declared} != {len(keys)} listed keys"
        )
    if recorded_train_sha != train_sha256:
        raise ValueError(
            f"{path}: registry was built from train.csv {recorded_train_sha}, "
            f"but raw bytes hash to {train_sha256}"
        )
    return path, frozenset(keys)


def load(raw_dir: Path) -> DatasetBundle:
    """Convert the official BANKING77 train files into a ``DatasetBundle``."""
    raw_dir = Path(raw_dir)
    train_path = raw_dir / RAW_RECORD_REF
    categories_path = raw_dir / CATEGORIES_FILENAME
    for path in (train_path, categories_path):
        if not path.is_file():
            raise FileNotFoundError(f"{DATASET_ID}: missing raw file {path}")

    raw_sha256 = {
        RAW_RECORD_REF: _sha256_file(train_path),
        CATEGORIES_FILENAME: _sha256_file(categories_path),
    }
    for filename, expected in _EXPECTED_RAW_SHA256.items():
        actual = raw_sha256[filename]
        if actual != expected:
            raise ValueError(
                f"{DATASET_ID}: {filename} is not the frozen official bytes "
                f"(expected {expected}, got {actual})"
            )

    categories = _read_categories(categories_path)
    label_ids = set(categories)
    ordered_label_ids = sorted(categories)  # matches the 03a table order
    rows = _read_train_csv(train_path)
    registry_path, deletion_keys = _load_deletion_keys(
        raw_dir, raw_sha256[RAW_RECORD_REF]
    )

    labels = [
        LabelRecord(
            label_id=name,
            canonical_name=name,
            source_code=None,
            aliases=(),
            k_full_member=True,
            eligible=False,
        )
        for name in ordered_label_ids
    ]
    counts = {name: LabelCounts() for name in ordered_label_ids}

    # 03a 1.1-1.2: every row contributes to raw_positions before exclusions;
    # an empty near_key is not usable and is dropped before any deletion rule.
    keys: dict[int, str] = {}
    empty_key_rows: list[int] = []
    cross_rows: list[int] = []
    conflict_rows: list[int] = []
    survivors: list[tuple[int, str, str]] = []
    for record_index, text, category in rows:
        if category not in label_ids:
            raise ValueError(
                f"{DATASET_ID}: category {category!r} at row {record_index} "
                "is not in categories.json"
            )
        count_label_positions([category], counts)
        key = near_key(text)
        keys[record_index] = key
        if not key:
            empty_key_rows.append(record_index)
            continue
        if key in deletion_keys:
            cross_rows.append(record_index)
            continue
        survivors.append((record_index, text, category))

    # 03a 1.3: exact raw text mapping to several gold labels -> delete all rows.
    text_categories: dict[str, set[str]] = defaultdict(set)
    for _record_index, text, category in survivors:
        text_categories[text].add(category)
    conflict_texts = {
        text for text, golds in text_categories.items() if len(golds) > 1
    }
    kept_rows: list[tuple[int, str, str]] = []
    for row in survivors:
        if row[1] in conflict_texts:
            conflict_rows.append(row[0])
        else:
            kept_rows.append(row)

    # 03a 1.4: group_id is the SHA-256 of the near_key (no worker ids exist).
    group_id_by_index: dict[int, str] = {}
    group_sizes: Counter[str] = Counter()
    for record_index, _text, _category in kept_rows:
        group_id = hashlib.sha256(keys[record_index].encode("utf-8")).hexdigest()
        group_id_by_index[record_index] = group_id
        group_sizes[group_id] += 1

    items = []
    for record_index, text, category in kept_rows:
        group_id = group_id_by_index[record_index]
        items.append(
            make_item(
                dataset_id=DATASET_ID,
                official_split=OFFICIAL_SPLIT,
                raw_record_ref=RAW_RECORD_REF,
                record_index=record_index,
                object_key="",
                group_id=group_id,
                label_id=category,
                context=text,
                target=None,
                offset_basis="none",
            )
        )
        counts[category].single_instances += 1

    raw_total = sum(count.raw_positions for count in counts.values())
    if raw_total != len(rows):
        raise AssertionError(
            f"{DATASET_ID}: raw position total {raw_total} != {len(rows)} rows"
        )
    single_total = sum(count.single_instances for count in counts.values())
    if single_total != len(items):
        raise AssertionError(
            f"{DATASET_ID}: single_instances total {single_total} != {len(items)} items"
        )
    excluded_total = len(empty_key_rows) + len(cross_rows) + len(conflict_rows)
    if len(rows) - excluded_total != len(items):
        raise AssertionError(
            f"{DATASET_ID}: {len(rows)} rows - {excluded_total} exclusions "
            f"!= {len(items)} items"
        )
    group_ids = set(group_id_by_index.values())
    if len(group_ids) != len(group_sizes):
        raise AssertionError(f"{DATASET_ID}: inconsistent distinct group count")
    if sum(group_sizes.values()) != len(items):
        raise AssertionError(f"{DATASET_ID}: group membership total mismatch")

    role_counts = Counter(
        assign_role(DATASET_ID, group_id) for group_id in group_ids
    )

    bundle = DatasetBundle(
        dataset_id=DATASET_ID,
        official_split=OFFICIAL_SPLIT,
        labels=labels,
        items=items,
        label_counts=counts,
    )
    mark_eligibility(bundle)

    k_eligible = sum(1 for label in bundle.labels if label.eligible)
    bundle.manifest = {
        "dataset_id": DATASET_ID,
        "source_split": OFFICIAL_SPLIT,
        "adapter_version": ADAPTER_VERSION,
        "raw_sha256": raw_sha256,
        "source_uri": _SOURCE_URI,
        "license": "CC BY 4.0",
        "label_registry_source": (
            f"{CATEGORIES_FILENAME}: official BANKING77 category list "
            f"({len(categories)} entries)"
        ),
        "label_registry_hash": raw_sha256[CATEGORIES_FILENAME],
        "group_rule": (
            "group_id = sha256(near_key(text).encode('utf-8')).hexdigest(); "
            "near_key = NFKC -> casefold -> delete Unicode P* -> collapse "
            "whitespace -> strip (03a section 1.4 text proxy, no worker ids)"
        ),
        "independent_group_quality": (
            "text near-key proxy only; the author train CSV has no worker ids, "
            "so author/conversation independence is not claimed"
        ),
        "cross_nearkey_registry": {
            "file": _REGISTRY_FILENAME,
            "sha256": _sha256_file(registry_path),
            "deleted_key_count": len(deletion_keys),
        },
        "exclusions": {
            "empty_near_key": len(empty_key_rows),
            "cross_dataset_near_key": len(cross_rows),
            "same_text_conflict": len(conflict_rows),
        },
        "totals": {
            "raw": len(rows),
            "multilabel": 0,
            "single": len(items),
            "groups": len(group_ids),
        },
        "role_group_counts": {
            role: role_counts[role] for role in ("pilot", "target", "reserve")
        },
        "k_full": len(labels),
        "k_eligible": k_eligible,
        "notes": (
            f"Official train.csv only; all {len(rows)} source rows are "
            f"single-label positions. Exclusions: {len(empty_key_rows)} empty "
            f"near_key, {len(cross_rows)} cross-dataset near_key, "
            f"{len(conflict_rows)} same-text conflict. {len(items)} items over "
            f"{len(group_ids)} near-key groups; "
            f"{sum(1 for size in group_sizes.values() if size > 1)} groups "
            "contain duplicate rows. Deleted rows keep their record_index."
        ),
    }
    return bundle
