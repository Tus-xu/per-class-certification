"""Rebuild audit against 03a/03b references.

The audit is the acceptance gate for task A (08): every non-None reference
field must match the rebuilt table exactly.  Any mismatch raises
``AuditMismatch`` with a complete diff; nothing is silently adjusted.
"""
from __future__ import annotations

from dataclasses import dataclass

from .contract import DatasetBundle
from .pipeline import RebuiltRow, rebuild_rows
from .reference import ReferenceRow


class AuditMismatch(RuntimeError):
    def __init__(self, dataset_id: str, diffs: list[dict]):
        self.dataset_id = dataset_id
        self.diffs = diffs
        super().__init__(f"{dataset_id}: {len(diffs)} audit mismatches")


FIELDS = (
    "raw",
    "multilabel",
    "single_instances",
    "distinct_groups",
    "pilot",
    "target",
    "reserve",
    "eligible",
    "cap_pilot",
    "cap_target",
    "cap_reserve",
    "capped_total",
)


@dataclass
class AuditResult:
    dataset_id: str
    checked_labels: int
    diffs: list[dict]

    @property
    def ok(self) -> bool:
        return not self.diffs


def compare(
    bundle: DatasetBundle, reference: dict[str, ReferenceRow]
) -> AuditResult:
    rebuilt = rebuild_rows(bundle)
    diffs: list[dict] = []
    missing = [lid for lid in reference if lid not in rebuilt]
    extra = [lid for lid in rebuilt if lid not in reference]

    for lid, ref in reference.items():
        row = rebuilt.get(lid)
        if row is None:
            diffs.append({"label_id": lid, "field": "missing_rebuilt_label"})
            continue
        for field in FIELDS:
            want = getattr(ref, field)
            if want is None:
                continue
            got = getattr(row, field)
            if isinstance(want, bool):
                want = bool(int(want)) if isinstance(want, int) else want
            if got != want:
                diffs.append(
                    {
                        "label_id": lid,
                        "field": field,
                        "expected": want,
                        "actual": got,
                    }
                )
    for lid in extra:
        diffs.append({"label_id": lid, "field": "unexpected_rebuilt_label"})
    return AuditResult(bundle.dataset_id, len(reference), diffs)


def assert_ok(bundle: DatasetBundle, reference: dict[str, ReferenceRow]) -> AuditResult:
    result = compare(bundle, reference)
    if not result.ok:
        raise AuditMismatch(bundle.dataset_id, result.diffs)
    return result


def aggregate(bundle: DatasetBundle, rows: dict[str, RebuiltRow] | None = None) -> dict:
    """Semantic (K_full) aggregates plus audit-only transparency fields.

    ``single_instances`` and ``capped_inventory`` are over ``k_full_member``
    labels only, so they match 03b's semantic totals; ``single_instances_all``
    includes audit-only positions (MedMentions UnknownType).
    """
    rows = rows or rebuild_rows(bundle)
    k_full_ids = {lab.label_id for lab in bundle.labels if lab.k_full_member}
    k_full = len(k_full_ids)
    k_eligible = sum(1 for lid in k_full_ids if rows[lid].eligible)
    return {
        "k_full": k_full,
        "k_eligible": k_eligible,
        "labels": len(rows),
        "single_instances": sum(rows[lid].single_instances for lid in k_full_ids),
        "single_instances_all": sum(r.single_instances for r in rows.values()),
        "capped_inventory": sum(r.capped_total for r in rows.values()),
        "distinct_groups": sum(rows[lid].distinct_groups for lid in k_full_ids),
    }
