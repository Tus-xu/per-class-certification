"""Role assignment, eligibility, cap inventory and rebuilt per-class rows.

All six adapters share this step.  The rebuilt row fields mirror 03a/03b so
``audit`` can compare them cell by cell.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from ..config import load_protocol
from ..encoding import length_prefix, sha256_hex
from ..rand import derive_seed_u64
from ..roles import assign_role, cap_representatives, eligible_class, permuted_prefix
from .contract import DatasetBundle, LabelRecord

REPRESENTATIVE_DOMAIN = "tacl-r1"

CAPS = {"pilot": 48, "target": 96, "reserve": 96}
MIN_GROUPS = {"pilot": 12, "target": 24, "reserve": 24}


@dataclass(frozen=True)
class RebuiltRow:
    label_id: str
    name: str
    raw: int
    multilabel: int
    single_instances: int
    distinct_groups: int
    pilot: int
    target: int
    reserve: int
    eligible: bool
    cap_pilot: int
    cap_target: int
    cap_reserve: int
    capped_total: int


def rebuild_rows(bundle: DatasetBundle) -> dict[str, RebuiltRow]:
    """Assign roles to every item's group and compute per-label rebuilt rows."""
    groups_by_label: dict[str, set[str]] = {lab.label_id: set() for lab in bundle.labels}
    for item in bundle.items:
        groups_by_label.setdefault(item.label_id, set()).add(item.group_id)

    rows: dict[str, RebuiltRow] = {}
    for lab in bundle.labels:
        counts = bundle.label_counts.get(lab.label_id)
        raw = counts.raw_positions if counts else 0
        multi = counts.multilabel_positions if counts else 0
        instances = counts.single_instances if counts else 0
        groups = groups_by_label.get(lab.label_id, set())
        role_counts = {role: 0 for role in ("pilot", "target", "reserve")}
        for gid in groups:
            role_counts[assign_role(bundle.dataset_id, gid)] += 1
        eligible = eligible_class(role_counts)
        caps = {role: min(role_counts[role], CAPS[role]) for role in role_counts}
        # Audit-only labels (k_full_member=False, e.g. MedMentions UnknownType)
        # keep their capacity evidence but have no formal prediction inventory;
        # 03b's eligible_capped_total is 0 for them.
        capped_total = sum(caps.values()) if (eligible and lab.k_full_member) else 0
        rows[lab.label_id] = RebuiltRow(
            label_id=lab.label_id,
            name=lab.canonical_name,
            raw=raw,
            multilabel=multi,
            single_instances=instances,
            distinct_groups=len(groups),
            pilot=role_counts["pilot"],
            target=role_counts["target"],
            reserve=role_counts["reserve"],
            eligible=eligible,
            cap_pilot=caps["pilot"],
            cap_target=caps["target"],
            cap_reserve=caps["reserve"],
            capped_total=capped_total,
        )
    return rows


def mark_eligibility(bundle: DatasetBundle) -> DatasetBundle:
    """Set ``LabelRecord.eligible`` from rebuilt rows (labels are immutable)."""
    rows = rebuild_rows(bundle)
    bundle.labels = [
        LabelRecord(
            label_id=lab.label_id,
            canonical_name=lab.canonical_name,
            source_code=lab.source_code,
            aliases=lab.aliases,
            k_full_member=lab.k_full_member,
            eligible=rows[lab.label_id].eligible,
        )
        for lab in bundle.labels
    ]
    return bundle


def prediction_label_ids(bundle: DatasetBundle) -> list[str]:
    """K_full labels only; audit-only labels (e.g. MedMentions UnknownType) excluded."""
    return [lab.label_id for lab in bundle.labels if lab.k_full_member]


def representative_key(
    dataset_id: str, group_id: str, label_id: str, instance_id: str
) -> str:
    """05 representative order key for one (group,class) item.

    The representative is the item with the minimum SHA-256 of the
    length-prefix tuple (data_split_version, dataset_id, group_id, label_id,
    instance_id).
    """
    return sha256_hex(
        length_prefix([REPRESENTATIVE_DOMAIN, dataset_id, group_id, label_id, instance_id])
    )


def inventory_by_role(
    bundle: DatasetBundle, *, cap_method: str = "legacy_sorted", root_seed: int = 20261210
) -> dict[str, dict[str, list[str]]]:
    """Per-role, per-label capped **representative instance** lists.

    Only common-eligible, ``k_full_member`` labels enter the inventory (05:
    "at most 48/96/96 group representatives per eligible class enter the inference inventory").

    Step 1 (05): for every (group,class) choose the representative item with
    the minimum ``representative_key`` (tie: smaller instance_id bytes).
    The historical lock used a sorted prefix. The written 05 protocol uses
    the separate PCG64 cap substream before truncation. The latter is an
    explicit candidate until the lock is superseded.
    """
    if cap_method not in ("legacy_sorted", "protocol_pcg64"):
        raise ValueError(f"unknown cap method: {cap_method}")
    rows = rebuild_rows(bundle)
    label_map = bundle.label_map()
    formal_ids = {
        lid for lid, row in rows.items()
        if row.eligible and label_map[lid].k_full_member
    }
    representatives: dict[tuple[str, str], tuple[str, str, str]] = {}
    for item in bundle.items:
        if item.label_id not in formal_ids:
            continue
        key = representative_key(
            bundle.dataset_id, item.group_id, item.label_id, item.instance_id
        )
        slot = (item.label_id, item.group_id)
        current = representatives.get(slot)
        if current is None or (key, item.instance_id) < (current[0], current[1]):
            representatives[slot] = (key, item.instance_id, item.group_id)
    role_by_label: dict[str, dict[str, list[str]]] = {
        "pilot": {}, "target": {}, "reserve": {}
    }
    for (label_id, group_id), (_key, instance_id, _gid) in representatives.items():
        role = assign_role(bundle.dataset_id, group_id)
        role_by_label[role].setdefault(label_id, []).append(instance_id)
    out: dict[str, dict[str, list[str]]] = {"pilot": {}, "target": {}, "reserve": {}}
    for role, by_label in role_by_label.items():
        for label_id, instance_ids in by_label.items():
            if cap_method == "protocol_pcg64":
                seed = derive_seed_u64(root_seed, "cap", bundle.dataset_id, role, label_id, 0)
                keep = permuted_prefix(instance_ids, seed, min(len(instance_ids), CAPS[role]))
            else:
                keep = cap_representatives(
                    sorted(instance_ids, key=lambda s: s.encode("utf-8")), role, CAPS
                )
            out[role][label_id] = sorted(keep, key=lambda s: s.encode("utf-8"))
    return out


def protocol_params(protocol_path: str) -> Mapping[str, object]:
    """Convenience accessor used by adapters that only need frozen n values."""
    p = load_protocol(protocol_path)
    return {
        "pilot_n": p.pilot_n,
        "pilot_secondary_n": p.pilot_secondary_n,
        "target_ns": p.target_ns,
        "reserve_base": p.reserve_base,
    }
