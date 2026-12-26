"""MAVEN event-trigger adapter for the tacl-r1 data rebuild.

Official raw file: ``MAVEN_train.jsonl`` (one JSON document per line).  Each
document carries ``content`` (tokenised sentences) and ``events``; every
event has a numeric ``type_id`` and one or more ``mention`` objects whose
``offset`` is the gold trigger token interval ``[token_start, token_end)``
inside sentence ``sent_id``.  The adapter converts every single-type trigger
position into one event-classification item, exactly as required by
``docs/data_adapter_contract.md`` (section ``MAVEN``).

Canonical context: all ``content[*].sentence`` strings joined with ``"\n"``.
Trigger character offsets are recovered with the frozen trigger-focused
alignment: case-insensitive search of ``trigger_word`` (with PTB token
spellings such as ``-LRB-`` mapped to their surface form as a fallback), the
occurrence closest to the expected position
``(token_start / len(tokens)) * len(sentence)`` is selected, and
``context[start:end].lower() == trigger_word.lower()`` is required.  All
77,993 official-train mentions align.  Original token coordinates are kept
in ``object_key`` as ``sent_id:token_start:token_end``.

Only the official *train* split is read; the official valid file is a
reference for capacity evidence, never a source of this view.  Negative
triggers are not annotations of a type and are not used.
"""
from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

from ..contract import (
    DatasetBundle,
    ItemRecord,
    LabelCounts,
    LabelRecord,
    count_label_positions,
    make_item,
)
from ..pipeline import mark_eligibility

DATASET_ID = "maven"
ADAPTER_VERSION = "maven-adapter-v1"
OFFICIAL_SPLIT = "official_train"
RAW_FILENAME = "MAVEN_train.jsonl"

# Data-lock invariants of the frozen official train snapshot (03b MAVEN).
EXPECTED_DOCUMENT_COUNT = 2913
EXPECTED_LABEL_COUNT = 168

# PTB token spellings that may stand for a literal character in the raw
# sentence.  Used only when the literal trigger_word is not found.
_PTB_TO_SURFACE = {
    "-LRB-": "(",
    "-RRB-": ")",
    "-LSB-": "[",
    "-RSB-": "]",
    "-LCB-": "{",
    "-RCB-": "}",
    "``": '"',
    "''": '"',
}


@lru_cache(maxsize=None)
def _ci_pattern(needle: str) -> re.Pattern[str]:
    """Compiled case-insensitive literal pattern for one trigger surface."""
    return re.compile(re.escape(needle), re.IGNORECASE)


def _trigger_variants(trigger_word: str) -> tuple[str, ...]:
    """Literal trigger surface plus a PTB-spelling variant when it differs."""
    variants = [trigger_word]
    mapped = " ".join(_PTB_TO_SURFACE.get(tok, tok) for tok in trigger_word.split())
    if mapped != trigger_word:
        variants.append(mapped)
    return tuple(variants)


def _trigger_span(
    sentence: str,
    tokens: list[str],
    token_start: int,
    trigger_word: str,
) -> tuple[int, int]:
    """Recover the character span of one trigger inside its sentence."""
    if not trigger_word:
        raise ValueError("empty trigger_word")
    expected = (token_start / len(tokens)) * len(sentence) if tokens else 0.0
    trigger_lower = trigger_word.lower()
    candidates: set[tuple[int, int]] = set()
    for variant in _trigger_variants(trigger_word):
        if not variant:
            continue
        for match in _ci_pattern(variant).finditer(sentence):
            start, end = match.start(), match.end()
            if sentence[start:end].lower() == trigger_lower:
                candidates.add((start, end))
    if not candidates:
        raise ValueError(
            f"cannot align trigger {trigger_word!r} in sentence {sentence[:160]!r}"
        )
    # Closest occurrence to the token-proportional expected position; ties
    # fall back to the earliest occurrence for determinism.
    return min(candidates, key=lambda span: (abs(span[0] - expected), span[0], span[1]))


def _registry_sha256(labels: list[LabelRecord]) -> str:
    """Deterministic hash of the (label_id, canonical_name) registry."""
    payload = json.dumps(
        [[lab.label_id, lab.canonical_name] for lab in labels],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_document(doc: object, record_index: int) -> dict:
    if not isinstance(doc, dict):
        raise ValueError(f"record {record_index}: document is not a JSON object")
    for key in ("id", "content", "events"):
        if key not in doc:
            raise ValueError(f"record {record_index}: missing key {key!r}")
    if not isinstance(doc["id"], str) or not doc["id"]:
        raise ValueError(f"record {record_index}: invalid document id")
    return doc


def load(raw_dir: Path) -> DatasetBundle:
    """Convert the official MAVEN train JSONL into a ``DatasetBundle``."""
    raw_dir = Path(raw_dir)
    raw_path = raw_dir / RAW_FILENAME
    if not raw_path.is_file():
        raise FileNotFoundError(f"{DATASET_ID}: missing raw file {raw_path}")

    raw_bytes = raw_path.read_bytes()
    raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if not lines:
        raise ValueError(f"{DATASET_ID}: empty raw file {raw_path}")
    if any(not line.strip() for line in lines):
        raise ValueError(f"{DATASET_ID}: blank lines in {RAW_FILENAME}")
    if len(lines) != EXPECTED_DOCUMENT_COUNT:
        raise ValueError(
            f"{DATASET_ID}: expected {EXPECTED_DOCUMENT_COUNT} documents, "
            f"found {len(lines)}"
        )

    type_names: dict[int, set[str]] = {}
    counts: dict[str, LabelCounts] = {}
    items: list[ItemRecord] = []
    total_events = 0
    total_mentions = 0
    total_positions = 0
    aligned_mentions = 0
    negative_triggers = 0
    multi_positions = 0
    duplicate_mentions_merged = 0

    for record_index, line in enumerate(lines):
        doc = _validate_document(json.loads(line), record_index)
        doc_id = doc["id"]

        content = doc["content"]
        if not isinstance(content, list):
            raise ValueError(f"record {record_index}: content is not a list")
        sentences: list[str] = []
        tokens_per_sentence: list[list[str]] = []
        for sentence_index, sent in enumerate(content):
            if (
                not isinstance(sent, dict)
                or "sentence" not in sent
                or "tokens" not in sent
            ):
                raise ValueError(
                    f"record {record_index}: sentence {sentence_index} malformed"
                )
            if not isinstance(sent["sentence"], str):
                raise ValueError(f"record {record_index}: non-string sentence")
            sentences.append(sent["sentence"])
            tokens_per_sentence.append(sent["tokens"])
        context = "\n".join(sentences)
        sentence_offsets: list[int] = []
        cursor = 0
        for sentence in sentences:
            sentence_offsets.append(cursor)
            cursor += len(sentence) + 1  # separator between sentences

        negative_triggers += len(doc.get("negative_triggers", []))

        # One source position = (sent_id, token_start, token_end) in this doc.
        positions: dict[tuple[int, int, int], dict] = {}
        for event in doc["events"]:
            total_events += 1
            if not isinstance(event, dict) or "type_id" not in event or "type" not in event:
                raise ValueError(f"record {record_index}: malformed event")
            type_id = event["type_id"]
            if isinstance(type_id, bool) or not isinstance(type_id, int):
                raise ValueError(f"record {record_index}: non-integer type_id")
            type_name = event["type"]
            if not isinstance(type_name, str) or not type_name:
                raise ValueError(f"record {record_index}: empty event type name")
            type_names.setdefault(type_id, set()).add(type_name)
            for mention in event["mention"]:
                total_mentions += 1
                sent_id = mention["sent_id"]
                token_start, token_end = mention["offset"]
                trigger_word = mention["trigger_word"]
                if not isinstance(sent_id, int) or isinstance(sent_id, bool):
                    raise ValueError(f"record {record_index}: bad sent_id")
                if not 0 <= sent_id < len(sentences):
                    raise ValueError(f"record {record_index}: sent_id out of range")
                tokens = tokens_per_sentence[sent_id]
                if not (0 <= token_start < token_end <= len(tokens)):
                    raise ValueError(f"record {record_index}: token span out of range")
                local_start, local_end = _trigger_span(
                    sentences[sent_id], tokens, token_start, trigger_word
                )
                char_start = sentence_offsets[sent_id] + local_start
                char_end = sentence_offsets[sent_id] + local_end
                if context[char_start:char_end].lower() != trigger_word.lower():
                    raise ValueError(
                        f"record {record_index}: trigger surface mismatch at "
                        f"{sent_id}:{token_start}:{token_end}"
                    )
                aligned_mentions += 1

                key = (sent_id, token_start, token_end)
                existing = positions.get(key)
                if existing is None:
                    positions[key] = {
                        "type_ids": {str(type_id)},
                        "span": (char_start, char_end),
                    }
                else:
                    duplicate_mentions_merged += 1
                    existing["type_ids"].add(str(type_id))
                    if existing["span"] != (char_start, char_end):
                        raise ValueError(
                            f"record {record_index}: conflicting char spans for "
                            f"position {sent_id}:{token_start}:{token_end}"
                        )

        total_positions += len(positions)
        for key in sorted(positions, key=lambda k: (k[0], k[1], k[2])):
            entry = positions[key]
            type_ids = entry["type_ids"]
            count_label_positions(type_ids, counts)
            if len(type_ids) > 1:
                multi_positions += 1
                continue
            label_id = next(iter(type_ids))
            char_start, char_end = entry["span"]
            items.append(
                make_item(
                    dataset_id=DATASET_ID,
                    official_split=OFFICIAL_SPLIT,
                    raw_record_ref=RAW_FILENAME,
                    record_index=record_index,
                    object_key=f"{key[0]}:{key[1]}:{key[2]}",
                    group_id=doc_id,
                    label_id=label_id,
                    context=context,
                    target={
                        "start": char_start,
                        "end": char_end,
                        "surface": context[char_start:char_end],
                    },
                    offset_basis="char",
                )
            )

    # Full official label space: numeric type_ids 1..168, one name each.
    observed_ids = sorted(type_names)
    if observed_ids != list(range(1, EXPECTED_LABEL_COUNT + 1)):
        raise ValueError(
            f"{DATASET_ID}: official label ids are not 1..{EXPECTED_LABEL_COUNT}: "
            f"{observed_ids}"
        )
    for type_id, names in type_names.items():
        if len(names) != 1:
            raise ValueError(
                f"{DATASET_ID}: type_id {type_id} has several names {sorted(names)}"
            )
    canonical_names = [next(iter(type_names[type_id])) for type_id in observed_ids]
    if len(set(canonical_names)) != len(canonical_names):
        raise ValueError(f"{DATASET_ID}: canonical event type names are not unique")

    labels = [
        LabelRecord(
            label_id=str(type_id),
            canonical_name=next(iter(type_names[type_id])),
            source_code=str(type_id),
            aliases=(),
            k_full_member=True,
            eligible=False,
        )
        for type_id in observed_ids
    ]
    label_ids = {lab.label_id for lab in labels}
    for label_id in label_ids:
        counts.setdefault(label_id, LabelCounts())
    for item in items:
        counts[item.label_id].single_instances += 1
    if any(item.label_id not in label_ids for item in items):
        raise ValueError(f"{DATASET_ID}: item label outside the registry")

    raw_total = sum(c.raw_positions for c in counts.values())
    group_ids = {item.group_id for item in items}
    if len(items) != total_positions - multi_positions:
        raise ValueError(f"{DATASET_ID}: single-item total inconsistent")

    manifest = {
        "dataset_id": DATASET_ID,
        "raw_sha256": {RAW_FILENAME: raw_sha256},
        "raw_bytes": len(raw_bytes),
        "adapter_version": ADAPTER_VERSION,
        "source_split": OFFICIAL_SPLIT,
        "label_registry_source": (
            "MAVEN_train.jsonl events[].type_id (official numeric code) and "
            "events[].type (canonical name)"
        ),
        "label_registry_sha256": _registry_sha256(labels),
        "group_rule": "group_id = official document id (document `id`)",
        "context_rule": "all content[*].sentence strings joined with '\\n'",
        "target_rule": (
            "single event trigger char span {start,end,surface}; 0-based Unicode "
            "codepoint offsets into context, end-exclusive"
        ),
        "original_annotation_coordinates": (
            "token interval (sent_id, token_start, token_end), end-exclusive; "
            "preserved in object_key as 'sent_id:token_start:token_end'"
        ),
        "trigger_alignment": {
            "method": (
                "trigger-focused: case-insensitive occurrences of trigger_word "
                "(PTB surface variants as fallback), choose the occurrence "
                "closest to (token_start/len(tokens))*len(sentence); require "
                "context[start:end].lower() == trigger_word.lower()"
            ),
            "aligned_mentions": aligned_mentions,
            "total_mentions": total_mentions,
            "failures": 0,
        },
        "exclusions": {
            "multi_type_positions_excluded": multi_positions,
            "duplicate_position_mentions_merged": duplicate_mentions_merged,
            "documents_excluded": 0,
            "trigger_alignment_failures": 0,
        },
        "totals": {
            "raw": raw_total,
            "multilabel": multi_positions,
            "single": len(items),
            "groups": len(group_ids),
        },
        "source_annotations": {
            "documents": len(lines),
            "events": total_events,
            "trigger_mentions": total_mentions,
            "negative_triggers": negative_triggers,
        },
        "negative_triggers_used": False,
        "official_valid_file_used": False,
        "notes": (
            "Official MAVEN train only; valid split is reference-only. "
            "Positions are doc-scoped (sent_id, token_start, token_end); a "
            "position with >1 type_id is multi-label and yields no item "
            f"({multi_positions} in train). No document/title exclusions are "
            "applied to MAVEN (the three titles shared with Re-DocRED stay in "
            "MAVEN per 03b). Negative triggers are not type annotations and "
            "are unused. Roles/eligibility are assigned downstream by "
            "per_class_cert.data.pipeline."
        ),
    }

    bundle = DatasetBundle(
        dataset_id=DATASET_ID,
        official_split=OFFICIAL_SPLIT,
        labels=labels,
        items=items,
        label_counts=counts,
        manifest=manifest,
    )
    return mark_eligibility(bundle)
