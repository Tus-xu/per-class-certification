"""Dataset lock: the single authoritative data manifest (03b §4 / 08 task A).

The lock pins raw file hashes, the label registry, every rebuilt per-class
row, role/eligibility/cap inventory, exclusion counts and the adapter version.
Its canonical-JSON hash is the ``data_revision`` consumed by run ids and
request identities.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from typing import Mapping

from ..encoding import sha256_hex
from ..locks import canonical_json
from .contract import DatasetBundle
from .pipeline import inventory_by_role, rebuild_rows


def build_dataset_lock(
    bundle: DatasetBundle,
    *,
    raw_files: Mapping[str, str],
    reference_source: str,
    adapter_version: str,
    cap_method: str = "legacy_sorted",
) -> dict:
    rows = rebuild_rows(bundle)
    role_inventory = inventory_by_role(bundle, cap_method=cap_method)
    k_full_ids = {lab.label_id for lab in bundle.labels if lab.k_full_member}
    lock = {
        "dataset_id": bundle.dataset_id,
        "official_split": bundle.official_split,
        "adapter_version": adapter_version,
        "reference_source": reference_source,
        "raw_files_sha256": dict(sorted(raw_files.items())),
        "label_registry": [
            {
                "label_id": lab.label_id,
                "canonical_name": lab.canonical_name,
                "source_code": lab.source_code,
                "aliases": list(lab.aliases),
                "k_full_member": lab.k_full_member,
                "eligible": rows[lab.label_id].eligible,
            }
            for lab in sorted(bundle.labels, key=lambda x: x.label_id)
        ],
        "label_rows": [
            asdict(rows[lid]) for lid in sorted(rows)
        ],
        "inventory_kind": "representative_instance_id (05 representative rule)",
        "inventory": {
            role: {
                lid: list(groups)
                for lid, groups in sorted(role_inventory[role].items())
                if lid in k_full_ids
            }
            for role in ("pilot", "target", "reserve")
        },
        "exclusions": bundle.manifest.get("exclusions", {}),
        "totals": {
            "labels": len(bundle.labels),
            "k_full": len(k_full_ids),
            "k_eligible": sum(1 for lid in k_full_ids if rows[lid].eligible),
            "items": len(bundle.items),
            "items_k_full": sum(1 for item in bundle.items if item.label_id in k_full_ids),
            "single_instances": sum(rows[lid].single_instances for lid in k_full_ids),
            "single_instances_all": sum(r.single_instances for r in rows.values()),
            "capped_inventory": sum(r.capped_total for r in rows.values()),
            "distinct_groups": sum(rows[lid].distinct_groups for lid in k_full_ids),
        },
        "manifest": dict(bundle.manifest),
    }
    if cap_method != "legacy_sorted":
        lock["cap_method"] = cap_method
    lock["dataset_lock_hash"] = sha256_hex(canonical_json(lock).encode("utf-8"))
    return lock


def write_dataset_lock(lock: dict, path: str) -> None:
    if "dataset_lock_hash" not in lock:
        raise ValueError("lock is missing dataset_lock_hash")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(lock, ensure_ascii=False, sort_keys=True, indent=1) + "\n")
