"""MedMentions full (PubTator) UMLS semantic-type adapter.

Contract section ``docs/data_adapter_contract.md`` "MedMentions_full"; 03b
section "MedMentions Full".

Official raw bytes (``artifacts/raw/medmentions_full``):

* ``corpus_pubtator.txt.gz`` — the full PubTator corpus.  Document lines are
  ``PMID|t|title`` / ``PMID|a|abstract`` (``line.split("|", 2)`` so a title or
  abstract may itself contain ``|``); annotation lines are tab-separated
  ``PMID<TAB>start<TAB>end<TAB>mention<TAB>type1[,type2...]<TAB>CUI``.
* ``corpus_pubtator_pmids_trng.txt`` — the 2,635 official train PMIDs, one per
  line; its order defines ``record_index`` for every item of that document.

Only annotations of the official train PMIDs are source positions.  Context is
``title + " " + abstract`` and every annotation offset is a 0-based Unicode
codepoint offset into that context (validated line by line; the corpus offsets
are global over the title/abstract join, not per section).

Positions are merged by ``(PMID, start, end)`` and their type sets unioned:
a position with more than one type is one multi-label position (counted for
each type, never an item); a position with exactly one type becomes one
single-label item for that type.  ``UnknownType`` is a real annotation type in
the corpus but is not a UMLS semantic class: it is kept as an audit-only
``LabelRecord`` (``k_full_member=False``) so its 03b row reproduces, and
``pipeline.prediction_label_ids`` excludes it from M01/E01/D01.

Grouping is the PMID string itself.  ``object_key`` preserves the original
PubTator character coordinates ``"start:end"``; the item target re-states the
same span as a codepoint offset into ``context``.  Canonical label names and
``semantic_label`` membership are read from the frozen 03b label registry
TSV (SHA-256 pinned), because the PubTator corpus carries only type codes.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
from pathlib import Path

from ..contract import (
    DatasetBundle,
    LabelCounts,
    LabelRecord,
    count_label_positions,
    make_item,
)
from ..pipeline import mark_eligibility, rebuild_rows

DATASET_ID = "medmentions_full"
SOURCE_SPLIT = "official_train"
ADAPTER_VERSION = "medmentions-full-v1"
RAW_FILENAME = "corpus_pubtator.txt.gz"
PMID_FILENAME = "corpus_pubtator_pmids_trng.txt"
LABEL_REGISTRY_FILENAME = "medmentions_labels.tsv"
LEGACY_LABEL_REGISTRY_FILENAME = "03b_medmentions_full_\u9010\u7c7b\u5bb9\u91cf.tsv"
LABEL_REGISTRY_SHA256 = (
    "06c56be75ddfe0e0a4e970efa4667de5326bcdfc60e80ef92415443af18bf1c2"
)
UNKNOWN_TYPE = "UnknownType"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_label_registry(raw_dir: Path) -> Path:
    """Find the frozen 03b TSV next to or above the repo ``artifacts`` tree."""
    resolved = raw_dir.resolve()
    candidates = [resolved, *resolved.parents[:4]]
    for directory in candidates:
        for rel in (
            Path(LABEL_REGISTRY_FILENAME),
            Path("data") / "registries" / LABEL_REGISTRY_FILENAME,
            Path("registries") / LABEL_REGISTRY_FILENAME,
            Path(LEGACY_LABEL_REGISTRY_FILENAME),
        ):
            candidate = directory / rel
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(
        f"{DATASET_ID}: missing frozen label registry {LABEL_REGISTRY_FILENAME} "
        f"(looked in {', '.join(str(p) for p in candidates)})"
    )


def _load_label_registry(raw_dir: Path) -> tuple[list[dict[str, str]], str]:
    """Load and integrity-check the frozen 03b per-class table."""
    path = _resolve_label_registry(raw_dir)
    sha256 = _sha256_file(path)
    if sha256 != LABEL_REGISTRY_SHA256:
        raise ValueError(
            f"{DATASET_ID}: label registry SHA-256 mismatch: "
            f"{sha256} != frozen {LABEL_REGISTRY_SHA256}"
        )
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        raise ValueError(f"{DATASET_ID}: empty label registry {path}")
    required = {"label_id", "label_name", "semantic_label"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"{DATASET_ID}: label registry lacks columns {missing}")
    return rows, sha256


def _load_train_pmids(path: Path) -> list[str]:
    """Read the official train PMID list; its order fixes ``record_index``."""
    pmids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    pmids = [pmid for pmid in pmids if pmid]
    if not pmids:
        raise ValueError(f"{DATASET_ID}: empty train PMID list {path}")
    if len(set(pmids)) != len(pmids):
        raise ValueError(f"{DATASET_ID}: duplicate PMIDs in the train list")
    return pmids


def _document_context(sections: dict[str, str]) -> str:
    """Contract context: title + one ASCII space + abstract."""
    title = sections.get("t")
    abstract = sections.get("a")
    if title is not None and abstract is not None:
        return title + " " + abstract
    if title is not None:
        return title
    if abstract is not None:
        return abstract
    raise ValueError(f"{DATASET_ID}: document has neither title nor abstract")


def load(raw_dir: Path) -> DatasetBundle:
    """Convert the official MedMentions PubTator bytes into a ``DatasetBundle``."""
    raw_dir = Path(raw_dir)
    corpus_path = raw_dir / RAW_FILENAME
    pmid_path = raw_dir / PMID_FILENAME
    if not corpus_path.is_file():
        raise FileNotFoundError(f"{DATASET_ID}: missing raw file {corpus_path}")
    if not pmid_path.is_file():
        raise FileNotFoundError(f"{DATASET_ID}: missing train PMID list {pmid_path}")

    registry_rows, registry_sha256 = _load_label_registry(raw_dir)
    train_pmids = _load_train_pmids(pmid_path)
    train_set = set(train_pmids)
    pmid_index = {pmid: index for index, pmid in enumerate(train_pmids)}

    labels: list[LabelRecord] = []
    registry_ids: set[str] = set()
    unknown_type_entries = 0
    for row in registry_rows:
        label_id = row["label_id"]
        name = row["label_name"]
        semantic = row["semantic_label"]
        if not label_id or not name:
            raise ValueError(f"{DATASET_ID}: empty label registry cell: {row!r}")
        if label_id in registry_ids:
            raise ValueError(f"{DATASET_ID}: duplicate label_id {label_id!r}")
        registry_ids.add(label_id)
        if semantic not in ("0", "1"):
            raise ValueError(
                f"{DATASET_ID}: bad semantic_label {semantic!r} for {label_id!r}"
            )
        if semantic == "0":
            if label_id != UNKNOWN_TYPE:
                raise ValueError(
                    f"{DATASET_ID}: non-semantic row must be {UNKNOWN_TYPE}, "
                    f"got {label_id!r}"
                )
            unknown_type_entries += 1
        labels.append(
            LabelRecord(
                label_id=label_id,
                canonical_name=name,
                source_code=label_id,
                aliases=(),
                k_full_member=semantic == "1",
                eligible=False,
            )
        )
    if unknown_type_entries != 1:
        raise ValueError(
            f"{DATASET_ID}: expected exactly one {UNKNOWN_TYPE} audit-only row"
        )

    # Document sections and merged annotation positions over the official
    # train split only.  ``positions`` maps (pmid, start, end) -> type set.
    documents: dict[str, dict[str, str]] = {}
    positions: dict[tuple[str, int, int], set[str]] = {}
    mentions: dict[tuple[str, int, int], str] = {}

    corpus_document_pmids: set[str] = set()
    non_train_document_pmids: set[str] = set()
    non_train_entity_lines = 0
    train_entity_lines = 0
    entity_pmids: set[str] = set()

    with gzip.open(corpus_path, "rt", encoding="utf-8", newline="") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("|", 2)
            if len(parts) == 3 and parts[0].isdigit() and parts[1] in ("t", "a"):
                pmid, section, text = parts
                corpus_document_pmids.add(pmid)
                if pmid in train_set:
                    sections = documents.setdefault(pmid, {})
                    if section in sections:
                        raise ValueError(
                            f"{DATASET_ID}: duplicate {section!r} section for "
                            f"PMID {pmid} at corpus line {line_number}"
                        )
                    sections[section] = text
                else:
                    non_train_document_pmids.add(pmid)
                continue

            fields = line.split("\t")
            if len(fields) < 5:
                raise ValueError(
                    f"{DATASET_ID}: malformed annotation line {line_number}: "
                    f"{line!r}"
                )
            pmid = fields[0]
            entity_pmids.add(pmid)
            if pmid not in train_set:
                non_train_entity_lines += 1
                continue
            train_entity_lines += 1
            try:
                start = int(fields[1])
                end = int(fields[2])
            except ValueError as exc:
                raise ValueError(
                    f"{DATASET_ID}: non-integer offsets at line {line_number}: "
                    f"{line!r}"
                ) from exc
            mention = fields[3]
            types = [token.strip() for token in fields[4].split(",")]
            if not mention or any(not token for token in types):
                raise ValueError(
                    f"{DATASET_ID}: empty mention/type at line {line_number}: "
                    f"{line!r}"
                )
            if start < 0 or end <= start:
                raise ValueError(
                    f"{DATASET_ID}: bad span {start}:{end} at line {line_number}"
                )
            unknown_tokens = [token for token in types if token not in registry_ids]
            if unknown_tokens:
                raise ValueError(
                    f"{DATASET_ID}: annotation types missing from the frozen "
                    f"label registry: {sorted(unknown_tokens)}"
                )
            key = (pmid, start, end)
            current = positions.setdefault(key, set())
            current.update(types)
            kept_mention = mentions.setdefault(key, mention)
            if kept_mention != mention:
                raise ValueError(
                    f"{DATASET_ID}: span {start}:{end} of PMID {pmid} carries "
                    f"conflicting mention strings"
                )

    corpus_documents = len(corpus_document_pmids)
    non_train_documents = len(non_train_document_pmids)
    if (corpus_document_pmids & train_set) != set(documents):
        raise ValueError(f"{DATASET_ID}: inconsistent train document accounting")
    if non_train_documents != corpus_documents - len(documents):
        raise ValueError(
            f"{DATASET_ID}: inconsistent non-train document accounting"
        )

    missing_documents = train_set - set(documents)
    if missing_documents:
        raise ValueError(
            f"{DATASET_ID}: train PMIDs without corpus document sections: "
            f"{sorted(missing_documents)[:5]}"
        )
    orphan_entity_pmids = entity_pmids - corpus_document_pmids
    if orphan_entity_pmids:
        raise ValueError(
            f"{DATASET_ID}: annotations reference PMIDs without documents: "
            f"{sorted(orphan_entity_pmids)[:5]}"
        )

    contexts = {pmid: _document_context(sections) for pmid, sections in documents.items()}

    label_counts: dict[str, LabelCounts] = {
        label.label_id: LabelCounts() for label in labels
    }
    items = []
    multilabel_positions = 0
    for (pmid, start, end), type_set in positions.items():
        context = contexts[pmid]
        surface = context[start:end]
        if surface != mentions[(pmid, start, end)]:
            raise ValueError(
                f"{DATASET_ID}: target mismatch for PMID {pmid} span "
                f"{start}:{end}: {surface!r} != {mentions[(pmid, start, end)]!r}"
            )
        if len(type_set) > 1:
            multilabel_positions += 1
            count_label_positions(type_set, label_counts)
            continue
        label_id = next(iter(type_set))
        count_label_positions([label_id], label_counts)
        label_counts[label_id].single_instances += 1
        items.append(
            make_item(
                dataset_id=DATASET_ID,
                official_split=SOURCE_SPLIT,
                raw_record_ref=RAW_FILENAME,
                record_index=pmid_index[pmid],
                object_key=f"{start}:{end}",
                group_id=pmid,
                label_id=label_id,
                context=context,
                target={"start": start, "end": end, "surface": surface},
                offset_basis="char",
            )
        )

    total_raw = sum(counts.raw_positions for counts in label_counts.values())
    total_multilabel = sum(
        counts.multilabel_positions for counts in label_counts.values()
    )
    manifest = {
        "dataset_id": DATASET_ID,
        "raw_sha256": {
            RAW_FILENAME: _sha256_file(corpus_path),
            PMID_FILENAME: _sha256_file(pmid_path),
        },
        "adapter_version": ADAPTER_VERSION,
        "source_split": SOURCE_SPLIT,
        "label_registry_source": (
            f"{LABEL_REGISTRY_FILENAME} (03b per-class table, "
            f"sha256 {registry_sha256})"
        ),
        "label_registry_sha256": registry_sha256,
        "group_rule": "group_id = PMID string from corpus_pubtator_pmids_trng.txt",
        "context_rule": "context = title + ' ' + abstract (single ASCII space)",
        "coordinate_rule": (
            "0-based Unicode codepoint offsets into context, end-exclusive; "
            "corpus offsets validated against context[start:end] for every "
            "train annotation line"
        ),
        "object_key_rule": "original PubTator character coordinates 'start:end'",
        "exclusions": {
            "non_train_documents": non_train_documents,
            "non_train_entity_lines": non_train_entity_lines,
            "duplicate_entity_lines_merged": train_entity_lines - len(positions),
            "multilabel_positions": multilabel_positions,
            "unknown_type_positions_audit_only": label_counts[
                UNKNOWN_TYPE
            ].raw_positions,
        },
        "documents": {
            "corpus": corpus_documents,
            "train": len(train_pmids),
            "non_train": non_train_documents,
        },
        "totals": {
            "raw": total_raw,
            "multilabel": total_multilabel,
            "single": len(items),
            "groups": len({item.group_id for item in items}),
        },
        "notes": (
            "MedMentions full official train only (2,635 PMIDs). Annotation "
            "positions merge by (PMID, start, end) with type-set union; "
            "multi-type positions are counted per label but never itemised. "
            f"{UNKNOWN_TYPE} is audit-only (k_full_member=False) and excluded "
            "from M01/E01/D01 by pipeline.prediction_label_ids. record_index "
            "is the 0-based index of the PMID in the official train list; "
            "offset_basis='char'. 03b semantic single instances = 192,440 and "
            "UnknownType = 1,403 positions / 623 PMIDs are reproduced exactly."
        ),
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
    label_map = bundle.label_map()
    manifest["k_full"] = sum(1 for label in bundle.labels if label.k_full_member)
    manifest["k_eligible"] = sum(
        1
        for label in bundle.labels
        if label.k_full_member and rebuilt[label.label_id].eligible
    )
    manifest["capped_inventory"] = sum(
        row.capped_total
        for label_id, row in rebuilt.items()
        if label_map[label_id].k_full_member
    )
    # Audit-only capacity evidence (48+96+96=240): no formal inventory exists,
    # so report the role caps rather than a prediction-inventory total.
    manifest["audit_only_capped_groups"] = sum(
        row.cap_pilot + row.cap_target + row.cap_reserve
        for label_id, row in rebuilt.items()
        if not label_map[label_id].k_full_member
    )
    return bundle
