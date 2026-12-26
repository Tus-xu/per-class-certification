"""Raw structural audit using the published 03a/03b evidence per label."""
from __future__ import annotations

import json
from pathlib import Path

from .adapters import banking, clinc, maven, massive, medmentions, redocred
from .audit import aggregate, assert_ok
from .lock import build_dataset_lock
from .reference import load_doc_reference, load_intent_reference
from ..encoding import sha256_hex
from ..locks import canonical_json

EXPECTED = {
    "CLINC150": dict(k_full=150, k_eligible=147, single=14878, inventory=14539),
    "BANKING77": dict(k_full=77, k_eligible=72, single=9996, inventory=9690),
    "MASSIVE_enUS": dict(k_full=60, k_eligible=28, single=11391, inventory=3843),
    "medmentions_full": dict(k_full=127, k_eligible=94, single=192440, inventory=18692),
    "redocred": dict(k_full=96, k_eligible=66, single=50398, inventory=11083),
    "maven": dict(k_full=168, k_eligible=128, single=77993, inventory=24860),
}


def audit_raw(
    raw: Path, book: Path, *, cap_method: str, compare: Path | None = None,
    group_out: dict | None = None,
) -> tuple[dict, dict]:
    """Rebuild and compare against the audited per-class reference without writes."""
    summary = {}
    rebuilt_locks = {}
    for ds, mod, kind, ref_name in (
        ("CLINC150", clinc, "intent", "03a"),
        ("BANKING77", banking, "intent", "03a"),
        ("MASSIVE_enUS", massive, "intent", "03a"),
        ("medmentions_full", medmentions, "doc", "03b"),
        ("redocred", redocred, "doc", "03b"),
        ("maven", maven, "doc", "03b"),
    ):
        bundle = mod.load(raw / ds)
        if kind == "intent":
            intent_md = book / "intent_capacities.md"
            if not intent_md.is_file():
                intent_md = book / "03a_\u610f\u56fe\u5bb9\u91cf\u8bc1\u636e.md"
            ref = load_intent_reference(intent_md, ds)
            ref_source = intent_md.name
        else:
            tsv_map = {
                "medmentions_full": ("medmentions_labels.tsv", "03b_medmentions_full_\u9010\u7c7b\u5bb9\u91cf.tsv"),
                "redocred": ("redocred_labels.tsv", "03b_redocred_\u9010\u7c7b\u5bb9\u91cf.tsv"),
                "maven": ("maven_labels.tsv", "03b_maven_\u9010\u7c7b\u5bb9\u91cf.tsv"),
            }[ds]
            tsv_path = book / tsv_map[0]
            if not tsv_path.is_file():
                tsv_path = book / tsv_map[1]
            ref = load_doc_reference(tsv_path, ds)
            ref_source = tsv_path.name
        result = assert_ok(bundle, ref)
        if result.diffs:
            raise SystemExit(f"{ds}: audit diffs {result.diffs[:3]}")
        agg = aggregate(bundle)
        exp = EXPECTED[ds]
        got = dict(
            k_full=agg["k_full"],
            k_eligible=agg["k_eligible"],
            single=agg["single_instances"],
            inventory=agg["capped_inventory"],
        )
        if got != exp:
            raise SystemExit(f"{ds}: expected {exp}, got {got}")
        lock = build_dataset_lock(
            bundle,
            raw_files=bundle.manifest.get("raw_sha256", {}),
            reference_source=ref_source,
            adapter_version=getattr(mod, "ADAPTER_VERSION", "v1"),
            cap_method=cap_method,
        )
        entry = {
            "dataset_lock_hash": lock["dataset_lock_hash"],
            "totals": lock["totals"],
            "audit_rows": result.checked_labels,
        }
        if compare is not None:
            old = json.loads((compare / f"{ds}.lock.json").read_text(encoding="utf-8"))
            stats = {}
            for role, labels in lock["inventory"].items():
                by_label = old["inventory"][role]
                stats[role] = sum(len(set(ids) - set(by_label[label])) for label, ids in labels.items())
            entry["replaced_by_role"] = stats
        summary[ds] = entry
        rebuilt_locks[ds] = lock
        if group_out is not None:
            chosen = {instance for labels in lock["inventory"].values()
                      for ids in labels.values() for instance in ids}
            group_out[ds] = {item.instance_id: item.group_id for item in bundle.items
                             if item.instance_id in chosen}
            if group_out[ds].keys() != chosen:
                raise ValueError(f"missing selected group provenance: {ds}")
    rev = sha256_hex(
        canonical_json(
            {ds: v["dataset_lock_hash"] for ds, v in sorted(summary.items())}
        ).encode("utf-8")
    )
    payload = {
        "protocol_version": "tacl-r1.1",
        "data_split_version": "tacl-r1",
        "data_revision": rev,
        "datasets": summary,
    }
    payload["cap_method"] = cap_method
    return payload, rebuilt_locks
