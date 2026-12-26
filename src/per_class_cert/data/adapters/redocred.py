"""Re-DocRED directed-relation adapter (contract section "Re-DocRED"; 03b).

Official source: ``train_revised.json`` from tonytan48/Re-DocRED commit
``ccfb54f5ddf5836027c87badda10f6dfc56efaac`` (SHA-256
``c40a137a1c57f3e2daaf5ebf511eaa1518f9305ffaa3052d46271921a91826f2``).
Only the official ``train`` list is used; the hidden-gold ``test`` split never
enters the experiment.

Rules implemented exactly as the frozen contract:

* The three source-shared titles (``Hurricane Flora``, ``Tallinn Offensive``,
  ``Warped Tour``) are deleted **before any counting** (03b
  ``post_source_dedup`` columns), as required by the contract section.
* Canonical context: every document's tokenized sentences are joined with
  single ASCII spaces (``" ".join`` of the per-sentence ``" ".join``).
* Relation positions are aggregated per document by the **ordered** entity
  pair ``(h, t)`` into a set of relation codes (P-codes):
  - every code in the set gets ``raw_positions += 1``;
  - if the set has size > 1 every code additionally gets
    ``multilabel_positions += 1`` and the pair never becomes an item;
  - a set of size 1 yields exactly one item for that code.
* ``group_id`` is the exact document ``title``.
* Head/tail mention spans are recomputed from ``sent_id`` + ``pos`` token
  offsets against the canonical context; ``global_pos`` is ignored.  All
  mentions of an entity are emitted, sorted by ``(start, end)``.
* Item ``object_key`` is ``f"{h}:{t}"`` (ordered numeric entity indices);
  ``record_index`` is the 0-based document index in the raw JSON list
  (excluded documents still consume their index); ``offset_basis="char"``.

Counts reproduce 03b exactly (raw 85,844 / multilabel 35,446 / single 50,398;
K=96, K_e=66, capped inventory 11,083).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..contract import DatasetBundle, LabelCounts, LabelRecord, make_item
from ..pipeline import mark_eligibility, rebuild_rows
from ..reference import load_doc_reference

DATASET_ID = "redocred"
OFFICIAL_SPLIT = "official_train"
ADAPTER_VERSION = "redocred-adapter-v1"
RAW_FILENAME = "train_revised.json"
RAW_RECORD_REF = RAW_FILENAME
REFERENCE_TSV_FILENAME = "redocred_labels.tsv"
LEGACY_REFERENCE_TSV_FILENAME = "03b_redocred_\u9010\u7c7b\u5bb9\u91cf.tsv"
EXPECTED_RAW_SHA256 = (
    "c40a137a1c57f3e2daaf5ebf511eaa1518f9305ffaa3052d46271921a91826f2"
)
EXPECTED_K_FULL = 96

#: Source-shared Wikipedia titles deleted before any counting (03b §Re-DocRED).
EXCLUDED_TITLES = ("Hurricane Flora", "Tallinn Offensive", "Warped Tour")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _locate_reference_tsv(raw_dir: Path) -> Path:
    """Find the frozen 03b per-class TSV next to (or above) the raw directory.

    ``load(raw_dir)`` receives only the raw directory, whereas the frozen
    label-name registry (``wikidata_english_property_name``) lives in the
    evidence book.  The file is searched at the raw directory and then at
    every ancestor so a mirrored workspace that keeps ``impl_20261211`` inside
    the book tree resolves the same frozen table.
    """
    searched = [raw_dir]
    searched.extend(raw_dir.resolve().parents)
    for base in searched:
        for rel in (
            Path(REFERENCE_TSV_FILENAME),
            Path("data") / "registries" / REFERENCE_TSV_FILENAME,
            Path("registries") / REFERENCE_TSV_FILENAME,
            Path(LEGACY_REFERENCE_TSV_FILENAME),
        ):
            candidate = base / rel
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(
        f"{DATASET_ID}: cannot find frozen label registry "
        f"{REFERENCE_TSV_FILENAME} in any ancestor of {raw_dir}"
    )


def _canonical_context(
    sents: Any, doc_index: int
) -> tuple[str, list[int]]:
    """Join all sentence token lists with single ASCII spaces.

    Returns the canonical context and the 0-based character offset of every
    sentence inside it.  Token lengths are measured in Unicode codepoints
    (``len``), so target offsets are codepoint offsets as the contract requires.
    """
    if not isinstance(sents, list):
        raise ValueError(f"{RAW_FILENAME}: doc {doc_index}: 'sents' must be a list")
    sentence_texts: list[str] = []
    sentence_offsets: list[int] = []
    cursor = 0
    for sent_id, tokens in enumerate(sents):
        if not isinstance(tokens, list) or not all(
            isinstance(token, str) for token in tokens
        ):
            raise ValueError(
                f"{RAW_FILENAME}: doc {doc_index}: sentence {sent_id} "
                "must be a list of strings"
            )
        text = " ".join(tokens)
        sentence_offsets.append(cursor)
        sentence_texts.append(text)
        cursor += len(text) + 1  # one ASCII space before the next sentence
    return " ".join(sentence_texts), sentence_offsets


def _mention_span(
    mention: Any,
    *,
    sents: list[list[str]],
    sentence_offsets: list[int],
    context: str,
    doc_index: int,
    vertex_index: int,
    mention_index: int,
) -> dict[str, Any]:
    """Recompute one mention's codepoint span from ``sent_id`` + ``pos``."""
    if not isinstance(mention, dict):
        raise ValueError(
            f"{RAW_FILENAME}: doc {doc_index}: vertex {vertex_index}: "
            f"mention {mention_index} is not an object"
        )
    sent_id = mention.get("sent_id")
    pos = mention.get("pos")
    if isinstance(sent_id, bool) or not isinstance(sent_id, int):
        raise ValueError(
            f"{RAW_FILENAME}: doc {doc_index}: vertex {vertex_index}: "
            f"mention {mention_index}: bad sent_id {sent_id!r}"
        )
    if not (0 <= sent_id < len(sents)):
        raise ValueError(
            f"{RAW_FILENAME}: doc {doc_index}: vertex {vertex_index}: "
            f"mention {mention_index}: sent_id {sent_id} out of range"
        )
    if (
        not isinstance(pos, list)
        or len(pos) != 2
        or any(isinstance(value, bool) or not isinstance(value, int) for value in pos)
    ):
        raise ValueError(
            f"{RAW_FILENAME}: doc {doc_index}: vertex {vertex_index}: "
            f"mention {mention_index}: bad pos {pos!r}"
        )
    start_token, end_token = pos
    tokens = sents[sent_id]
    if not (0 <= start_token < end_token <= len(tokens)):
        raise ValueError(
            f"{RAW_FILENAME}: doc {doc_index}: vertex {vertex_index}: "
            f"mention {mention_index}: pos {pos!r} outside sentence "
            f"of {len(tokens)} tokens"
        )

    prefix = 0
    for token in tokens[:end_token]:
        prefix += len(token) + 1
    start = sentence_offsets[sent_id] + sum(
        len(token) + 1 for token in tokens[:start_token]
    )
    # ``prefix - 1`` drops the trailing separator after the last token.
    end = sentence_offsets[sent_id] + prefix - 1
    surface = context[start:end]
    expected = " ".join(tokens[start_token:end_token])
    if surface != expected:
        raise ValueError(
            f"{RAW_FILENAME}: doc {doc_index}: vertex {vertex_index}: "
            f"mention {mention_index}: token-join span {expected!r} does not "
            f"equal context slice {surface!r}"
        )
    return {"start": start, "end": end, "surface": surface}


def _vertex_spans(
    vertex: Any,
    *,
    sents: list[list[str]],
    sentence_offsets: list[int],
    context: str,
    doc_index: int,
    vertex_index: int,
) -> list[dict[str, Any]]:
    """All mention spans of one vertex, sorted by ``(start, end)``."""
    if not isinstance(vertex, list) or not vertex:
        raise ValueError(
            f"{RAW_FILENAME}: doc {doc_index}: vertex {vertex_index} "
            "must be a non-empty mention list"
        )
    spans = [
        _mention_span(
            mention,
            sents=sents,
            sentence_offsets=sentence_offsets,
            context=context,
            doc_index=doc_index,
            vertex_index=vertex_index,
            mention_index=mention_index,
        )
        for mention_index, mention in enumerate(vertex)
    ]
    spans.sort(key=lambda span: (span["start"], span["end"]))
    return spans


def _relation_pairs(
    document: dict[str, Any],
    doc_index: int,
    known_codes: set[str],
) -> dict[tuple[int, int], set[str]]:
    """Aggregate document labels by ordered pair ``(h, t)`` -> relation codes."""
    vertex_set = document.get("vertexSet")
    labels = document.get("labels")
    if not isinstance(vertex_set, list) or not isinstance(labels, list):
        raise ValueError(
            f"{RAW_FILENAME}: doc {doc_index}: 'vertexSet'/'labels' must be lists"
        )
    pairs: dict[tuple[int, int], set[str]] = {}
    for label_index, label in enumerate(labels):
        if not isinstance(label, dict):
            raise ValueError(
                f"{RAW_FILENAME}: doc {doc_index}: label {label_index} "
                "is not an object"
            )
        head = label.get("h")
        tail = label.get("t")
        rel = label.get("r")
        for name, value in (("h", head), ("t", tail)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(
                    f"{RAW_FILENAME}: doc {doc_index}: label {label_index}: "
                    f"bad {name!r} {value!r}"
                )
            if not (0 <= value < len(vertex_set)):
                raise ValueError(
                    f"{RAW_FILENAME}: doc {doc_index}: label {label_index}: "
                    f"{name}={value} outside vertexSet of size {len(vertex_set)}"
                )
        if not isinstance(rel, str) or not rel:
            raise ValueError(
                f"{RAW_FILENAME}: doc {doc_index}: label {label_index}: "
                f"bad relation code {rel!r}"
            )
        if rel not in known_codes:
            raise ValueError(
                f"{RAW_FILENAME}: doc {doc_index}: label {label_index}: "
                f"relation code {rel!r} is not in the frozen 03b label registry"
            )
        pairs.setdefault((head, tail), set()).add(rel)
    return pairs


def _load_documents(raw_path: Path) -> list[dict[str, Any]]:
    payload = json.loads(raw_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"{RAW_FILENAME}: top-level JSON must be a list")
    documents: list[dict[str, Any]] = []
    for index, document in enumerate(payload):
        if not isinstance(document, dict):
            raise ValueError(f"{RAW_FILENAME}: document {index} is not an object")
        title = document.get("title")
        if not isinstance(title, str) or not title:
            raise ValueError(f"{RAW_FILENAME}: document {index} has no title")
        documents.append(document)
    return documents


def load(raw_dir: Path) -> DatasetBundle:
    """Convert the official Re-DocRED train bytes into a ``DatasetBundle``."""
    raw_dir = Path(raw_dir)
    raw_path = raw_dir / RAW_FILENAME
    if not raw_path.is_file():
        raise FileNotFoundError(f"{DATASET_ID}: missing raw file {raw_path}")
    raw_sha256 = _sha256_file(raw_path)
    if raw_sha256 != EXPECTED_RAW_SHA256:
        raise ValueError(
            f"{DATASET_ID}: {RAW_FILENAME} SHA-256 mismatch "
            f"({raw_sha256} != official {EXPECTED_RAW_SHA256})"
        )

    registry_path = _locate_reference_tsv(raw_dir)
    registry_sha256 = _sha256_file(registry_path)
    reference = load_doc_reference(registry_path, DATASET_ID)
    if len(reference) != EXPECTED_K_FULL:
        raise ValueError(
            f"{DATASET_ID}: frozen label registry has {len(reference)} rows, "
            f"expected {EXPECTED_K_FULL}"
        )
    known_codes = set(reference)
    labels = [
        LabelRecord(
            label_id=label_id,
            canonical_name=reference[label_id].name,
            source_code=None,
            aliases=(),
            k_full_member=True,
            eligible=False,
        )
        for label_id in sorted(known_codes)
    ]
    label_counts = {label_id: LabelCounts() for label_id in sorted(known_codes)}

    documents = _load_documents(raw_path)

    items = []
    excluded_counts: dict[str, int] = {title: 0 for title in EXCLUDED_TITLES}
    kept_documents = 0
    documents_without_labels = 0
    documents_without_single_relation_pair = 0
    pre_exclusion_raw = 0
    pre_exclusion_multilabel = 0
    pre_exclusion_single_positions = 0

    for record_index, document in enumerate(documents):
        title = document["title"]
        if title in EXCLUDED_TITLES:
            # Excluded before any counting; the index is still preserved for
            # every later document.  Pre-exclusion tallies are recorded in the
            # manifest for transparency only.
            excluded_counts[title] += 1
            pairs = _relation_pairs(document, record_index, known_codes)
            for relation_codes in pairs.values():
                pre_exclusion_raw += len(relation_codes)
                if len(relation_codes) > 1:
                    pre_exclusion_multilabel += len(relation_codes)
                else:
                    pre_exclusion_single_positions += 1
            continue

        kept_documents += 1
        sents = document.get("sents")
        context, sentence_offsets = _canonical_context(sents, record_index)
        pairs = _relation_pairs(document, record_index, known_codes)
        if not document.get("labels"):
            documents_without_labels += 1
        single_pairs = [
            (head, tail, next(iter(relation_codes)))
            for (head, tail), relation_codes in sorted(pairs.items())
            if len(relation_codes) == 1
        ]
        if not single_pairs:
            documents_without_single_relation_pair += 1

        span_cache: dict[int, list[dict[str, Any]]] = {}

        def spans_for(vertex_index: int) -> list[dict[str, Any]]:
            if vertex_index not in span_cache:
                span_cache[vertex_index] = _vertex_spans(
                    document["vertexSet"][vertex_index],
                    sents=sents,
                    sentence_offsets=sentence_offsets,
                    context=context,
                    doc_index=record_index,
                    vertex_index=vertex_index,
                )
            return span_cache[vertex_index]

        # Count every source position before deciding whether it is itemised.
        for (head, tail), relation_codes in sorted(pairs.items()):
            for relation_code in relation_codes:
                label_counts[relation_code].raw_positions += 1
            if len(relation_codes) > 1:
                for relation_code in relation_codes:
                    label_counts[relation_code].multilabel_positions += 1
                continue

            relation_code = next(iter(relation_codes))
            label_counts[relation_code].single_instances += 1
            items.append(
                make_item(
                    dataset_id=DATASET_ID,
                    official_split=OFFICIAL_SPLIT,
                    raw_record_ref=RAW_RECORD_REF,
                    record_index=record_index,
                    object_key=f"{head}:{tail}",
                    group_id=title,
                    label_id=relation_code,
                    context=context,
                    target={
                        "head": spans_for(head),
                        "tail": spans_for(tail),
                    },
                    offset_basis="char",
                )
            )

    totals = {
        "raw": sum(counts.raw_positions for counts in label_counts.values()),
        "multilabel": sum(
            counts.multilabel_positions for counts in label_counts.values()
        ),
        "single": len(items),
        "groups": len({item.group_id for item in items}),
    }
    manifest = {
        "dataset_id": DATASET_ID,
        "raw_sha256": {RAW_RECORD_REF: raw_sha256},
        "official_sha256": EXPECTED_RAW_SHA256,
        "adapter_version": ADAPTER_VERSION,
        "source_split": OFFICIAL_SPLIT,
        "source_uri": (
            "https://github.com/tonytan48/Re-DocRED/blob/"
            "ccfb54f5ddf5836027c87badda10f6dfc56efaac/data/train_revised.json"
        ),
        "license": "MIT (underlying Wikipedia/Wikidata terms separately reviewed)",
        "label_registry_source": {
            "filename": REFERENCE_TSV_FILENAME,
            "column": "wikidata_english_property_name",
            "rows": len(reference),
            "sha256": registry_sha256,
        },
        "group_rule": "exact document title",
        "object_key_rule": (
            "f\"{h}:{t}\" ordered numeric entity indices from the raw labels list"
        ),
        "record_index_rule": (
            "0-based document index in train_revised.json; excluded documents "
            "still consume their index"
        ),
        "target_rule": (
            "head/tail = every mention of vertexSet[h]/vertexSet[t], spans "
            "recomputed from sent_id + pos token offsets against the canonical "
            "space-joined token context; sorted by (start, end); codepoint "
            "offsets, end-exclusive; global_pos ignored"
        ),
        "context_rule": (
            "all sentences' token lists joined with single ASCII spaces; "
            "sent_id + pos token offsets converted to codepoint offsets"
        ),
        "exclusions": {
            "source_shared_titles": sum(excluded_counts.values()),
            **{
                f"source_shared_title:{title}": count
                for title, count in excluded_counts.items()
            },
        },
        "documents": {
            "raw": len(documents),
            "kept": kept_documents,
            "excluded": sum(excluded_counts.values()),
            "kept_without_labels": documents_without_labels,
            "kept_without_single_relation_pair": documents_without_single_relation_pair,
            "groups_with_single_relation_items": len(
                {item.group_id for item in items}
            ),
        },
        "pre_exclusion_totals": {
            "raw": totals["raw"] + pre_exclusion_raw,
            "multilabel": totals["multilabel"] + pre_exclusion_multilabel,
            "single_positions": totals["single"] + pre_exclusion_single_positions,
        },
        "totals": totals,
        "notes": (
            "Re-DocRED official train only; the three source-shared titles are "
            "excluded before any counting (03b post_source_dedup), so totals are "
            "post-exclusion and pre-exclusion tallies are reported separately. "
            "Relation positions aggregate labels by ordered entity pair (h, t); "
            "only single-relation pairs become items; multi-relation pairs are "
            "counted but never itemised. record_index is the 0-based document "
            "index in train_revised.json (excluded documents keep their index); "
            "object_key is the ordered numeric entity pair h:t; offset_basis='char'."
        ),
    }

    bundle = DatasetBundle(
        dataset_id=DATASET_ID,
        official_split=OFFICIAL_SPLIT,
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
