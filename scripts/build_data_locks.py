"""Build deterministic PCG64 split locks from downloaded official raw corpora."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from per_class_cert.data.adapters import banking, clinc, maven, massive, medmentions, redocred
from per_class_cert.data.audit import aggregate
from per_class_cert.data.lock import build_dataset_lock, write_dataset_lock
from per_class_cert.encoding import sha256_hex
from per_class_cert.locks import canonical_json

EXPECTED = {
    "CLINC150": dict(k_full=150, k_eligible=147, single=14878, inventory=14539),
    "BANKING77": dict(k_full=77, k_eligible=72, single=9996, inventory=9690),
    "MASSIVE_enUS": dict(k_full=60, k_eligible=28, single=11391, inventory=3843),
    "medmentions_full": dict(k_full=127, k_eligible=94, single=192440, inventory=18692),
    "redocred": dict(k_full=96, k_eligible=66, single=50398, inventory=11083),
    "maven": dict(k_full=168, k_eligible=128, single=77993, inventory=24860),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("artifacts/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/locks"))
    parser.add_argument("--cap-method", default="protocol_pcg64", choices=("protocol_pcg64", "legacy_sorted"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for ds, mod in (
        ("CLINC150", clinc),
        ("BANKING77", banking),
        ("MASSIVE_enUS", massive),
        ("medmentions_full", medmentions),
        ("redocred", redocred),
        ("maven", maven),
    ):
        bundle = mod.load(args.raw_dir / ds)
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
            reference_source="data/registries",
            adapter_version=getattr(mod, "ADAPTER_VERSION", "v1"),
            cap_method=args.cap_method,
        )
        path = args.out_dir / f"{ds}.lock.json"
        write_dataset_lock(lock, str(path))
        summary[ds] = {
            "dataset_lock_hash": lock["dataset_lock_hash"],
            "totals": lock["totals"],
        }
        print(f"{ds:18s} K={agg['k_full']:3d} K_e={agg['k_eligible']:3d} inv={agg['capped_inventory']:5d} hash={lock['dataset_lock_hash'][:12]}")

    rev = sha256_hex(
        canonical_json({ds: v["dataset_lock_hash"] for ds, v in sorted(summary.items())}).encode("utf-8")
    )
    payload = {
        "protocol_version": "tacl-r1.1",
        "data_split_version": "tacl-r1",
        "cap_method": args.cap_method,
        "data_revision": rev,
        "datasets": summary,
    }
    (args.out_dir / "data_locks_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print("DATA_REVISION", rev)


if __name__ == "__main__":
    main()
