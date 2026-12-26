"""Load the frozen 03a markdown tables and 03b TSVs as reference counts.

These tables are the acceptance target for the rebuild (08 task A): the
rebuilt per-class raw/kept/single/P/T/R/eligible/cap values must match them
exactly.  A mismatch is a STOP, not something to smooth over.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ReferenceRow:
    label_id: str
    name: str
    raw: int | None = None
    multilabel: int | None = None
    single_instances: int | None = None
    distinct_groups: int | None = None
    pilot: int | None = None
    target: int | None = None
    reserve: int | None = None
    eligible: bool | None = None
    cap_pilot: int | None = None
    cap_target: int | None = None
    cap_reserve: int | None = None
    capped_total: int | None = None
    extra: dict[str, str] | None = None


_INTENT_HEADINGS = {
    "CLINC150": "### CLINC150",
    "BANKING77": "### BANKING77",
    "MASSIVE_enUS": "### MASSIVE_enUS",
}

_INTENT_CELLS = ("label", "raw", "kept", "Pilot", "Target", "Reserve", "eligible")
_INTENT_CELLS_LEGACY = ("\u6807\u7b7e", "raw", "kept", "Pilot", "Target", "Reserve", "eligible")

_DOC_COLUMNS = {
    "medmentions_full": {
        "label_id": "label_id",
        "name": "label_name",
        "raw": "train_raw_positions_with_label",
        "multilabel": "train_multilabel_positions_with_label",
        "single_instances": "train_single_label_instances",
        "distinct_groups": "train_single_label_distinct_PMID",
        "pilot": "pilot_groups",
        "target": "target_groups",
        "reserve": "reserve_groups",
        "eligible": "eligible_12_24_24",
        "cap_pilot": "cap_pilot_48",
        "cap_target": "cap_target_96",
        "cap_reserve": "cap_reserve_96",
        "capped_total": "eligible_capped_total",
    },
    "maven": {
        "label_id": "label_id",
        "name": "official_label",
        "raw": "train_raw_trigger_positions_with_label",
        "multilabel": "train_multilabel_positions_with_label",
        "single_instances": "train_single_label_instances",
        "distinct_groups": "train_single_label_distinct_docids",
        "pilot": "pilot_groups",
        "target": "target_groups",
        "reserve": "reserve_groups",
        "eligible": "eligible_12_24_24",
        "cap_pilot": "cap_pilot_48",
        "cap_target": "cap_target_96",
        "cap_reserve": "cap_reserve_96",
        "capped_total": "eligible_capped_total",
    },
    "redocred": {
        "label_id": "label_id",
        "name": "wikidata_english_property_name",
        "raw": "train_pairs_with_label_post_source_dedup",
        "multilabel": "train_multirelation_pairs_with_label_post_source_dedup",
        "single_instances": "train_single_relation_pairs_post_source_dedup",
        "distinct_groups": "train_distinct_doc_titles_post_source_dedup",
        "pilot": "pilot_groups",
        "target": "target_groups",
        "reserve": "reserve_groups",
        "eligible": "eligible_12_24_24",
        "cap_pilot": "cap_pilot_48",
        "cap_target": "cap_target_96",
        "cap_reserve": "cap_reserve_96",
        "capped_total": "eligible_capped_total",
    },
}


def load_intent_reference(md_path: str | Path, dataset_id: str) -> dict[str, ReferenceRow]:
    """Parse one intent dataset's per-class capacity Markdown table."""
    if dataset_id not in _INTENT_HEADINGS:
        raise ValueError(f"unknown intent dataset {dataset_id!r}")
    heading = _INTENT_HEADINGS[dataset_id]
    lines = Path(md_path).read_text(encoding="utf-8").splitlines()
    rows: dict[str, ReferenceRow] = {}
    in_section = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("### "):
            in_section = stripped == heading
            continue
        if not in_section or not stripped.startswith("|"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if len(cells) != len(_INTENT_CELLS) or cells[0] in (_INTENT_CELLS[0], _INTENT_CELLS_LEGACY[0]):
            continue
        if set(cells[0]) == {"-"}:
            continue
        label, raw, kept, pilot, target, reserve, eligible = cells
        rows[label] = ReferenceRow(
            label_id=label,
            name=label,
            raw=int(raw),
            single_instances=int(kept),
            pilot=int(pilot),
            target=int(target),
            reserve=int(reserve),
            eligible=eligible.lower() == "yes",
        )
    if not rows:
        raise ValueError(f"no reference rows found for {dataset_id} under {heading}")
    return rows


def load_doc_reference(tsv_path: str | Path, dataset_id: str) -> dict[str, ReferenceRow]:
    """Parse one 03b per-class TSV."""
    if dataset_id not in _DOC_COLUMNS:
        raise ValueError(f"unknown document dataset {dataset_id!r}")
    cmap = _DOC_COLUMNS[dataset_id]
    rows: dict[str, ReferenceRow] = {}
    with open(tsv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for rec in reader:
            def _int(key: str) -> int | None:
                col = cmap.get(key)
                if col is None or rec.get(col) in (None, ""):
                    return None
                return int(rec[col])

            lid = rec[cmap["label_id"]]
            rows[lid] = ReferenceRow(
                label_id=lid,
                name=rec[cmap["name"]],
                raw=_int("raw"),
                multilabel=_int("multilabel"),
                single_instances=_int("single_instances"),
                distinct_groups=_int("distinct_groups"),
                pilot=_int("pilot"),
                target=_int("target"),
                reserve=_int("reserve"),
                eligible=bool(_int("eligible")),
                cap_pilot=_int("cap_pilot"),
                cap_target=_int("cap_target"),
                cap_reserve=_int("cap_reserve"),
                capped_total=_int("capped_total"),
                extra={k: v for k, v in rec.items()},
            )
    if not rows:
        raise ValueError(f"empty reference TSV for {dataset_id}")
    return rows
