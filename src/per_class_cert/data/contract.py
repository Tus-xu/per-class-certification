"""Logical data contract shared by all six dataset adapters (05, 08).

An adapter converts official raw bytes into ``ItemRecord`` objects.  One
``ItemRecord`` is one single-label, given-object classification instance.
Multi-label positions are never items; they are counted in ``LabelCounts`` so
the audit can reproduce 03a/03b exactly.

``instance_id`` is the SHA-256 of the length-prefix encoding of
``(dataset_id, official_split, raw_record_ref, record_index, object_key)``
(unified data contract). ``object_key`` is the original annotation object:
empty for intent, ``start:end`` for entity (original coordinates),
``sentence_id:start:end`` for event (original token coordinates), and
``h:t`` for relation (ordered numeric entity indices).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from ..encoding import length_prefix, sha256_hex

SPLITS = ("official_train",)


@dataclass(frozen=True)
class LabelRecord:
    label_id: str
    canonical_name: str
    source_code: str | None = None
    aliases: tuple[str, ...] = ()
    k_full_member: bool = True
    eligible: bool = False

    def __post_init__(self) -> None:
        if not self.label_id:
            raise ValueError("label_id must be non-empty")
        if not self.canonical_name:
            raise ValueError(f"canonical_name missing for {self.label_id!r}")


@dataclass(frozen=True)
class ItemRecord:
    dataset_id: str
    official_split: str
    raw_record_ref: str
    record_index: int
    object_key: str
    group_id: str
    label_id: str
    context: str
    target: dict[str, Any] | None
    offset_basis: str  # "none" | "char" | "token"
    instance_id: str
    duplicate_group: str | None = None

    def __post_init__(self) -> None:
        if self.official_split not in SPLITS:
            raise ValueError(f"unsupported official_split {self.official_split!r}")
        if self.offset_basis not in ("none", "char", "token"):
            raise ValueError(f"bad offset_basis {self.offset_basis!r}")
        if self.record_index < 0:
            raise ValueError("record_index must be >= 0")
        if not self.group_id:
            raise ValueError("group_id must be non-empty")
        if len(self.instance_id) != 64:
            raise ValueError("instance_id must be a 64-char sha256 hex digest")


@dataclass
class LabelCounts:
    """Per-label source counts before role assignment.

    ``raw_positions`` counts every source annotation position carrying the
    label (including positions that are multi-label and therefore excluded).
    ``single_instances`` counts positions surviving as single-label items.
    """

    raw_positions: int = 0
    multilabel_positions: int = 0
    single_instances: int = 0
    exclusion_reason: str | None = None


@dataclass
class DatasetBundle:
    dataset_id: str
    official_split: str
    labels: list[LabelRecord]
    items: list[ItemRecord]
    label_counts: dict[str, LabelCounts]
    manifest: dict[str, Any] = field(default_factory=dict)

    def label_map(self) -> dict[str, LabelRecord]:
        return {lab.label_id: lab for lab in self.labels}

    def item_label_ids(self) -> set[str]:
        return {it.label_id for it in self.items}


def make_instance_id(
    dataset_id: str,
    official_split: str,
    raw_record_ref: str,
    record_index: int,
    object_key: str,
) -> str:
    """05 instance_id: sha256 of the length-prefix tuple, lowercase hex."""
    return sha256_hex(
        length_prefix([dataset_id, official_split, raw_record_ref, record_index, object_key])
    )


def make_item(
    *,
    dataset_id: str,
    official_split: str,
    raw_record_ref: str,
    record_index: int,
    object_key: str,
    group_id: str,
    label_id: str,
    context: str,
    target: dict[str, Any] | None,
    offset_basis: str,
    duplicate_group: str | None = None,
) -> ItemRecord:
    return ItemRecord(
        dataset_id=dataset_id,
        official_split=official_split,
        raw_record_ref=raw_record_ref,
        record_index=record_index,
        object_key=object_key,
        group_id=group_id,
        label_id=label_id,
        context=context,
        target=target,
        offset_basis=offset_basis,
        instance_id=make_instance_id(
            dataset_id, official_split, raw_record_ref, record_index, object_key
        ),
        duplicate_group=duplicate_group,
    )


def count_label_positions(
    label_ids: Iterable[str], counts: dict[str, LabelCounts]
) -> None:
    """Accumulate one source position's label set into ``counts``."""
    ids = list(label_ids)
    if not ids:
        return
    for lid in ids:
        counts.setdefault(lid, LabelCounts()).raw_positions += 1
    if len(ids) > 1:
        for lid in ids:
            counts[lid].multilabel_positions += 1
