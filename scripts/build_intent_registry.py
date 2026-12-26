"""Build the shared near-key deletion registry for the three intent datasets.

Cross-dataset deduplication rule: build each dataset's near_key set from its official train rows
(in-scope intents only for CLINC150; partition=train for MASSIVE).  A key that
occurs in at least two datasets is deleted from every involved dataset before
any further processing.  Writes ``artifacts/raw/intent_cross_nearkeys.json``
so the three adapters share one immutable registry.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "artifacts" / "raw"
sys.path.insert(0, str(ROOT / "src"))
from per_class_cert.data.textnorm import near_key  # noqa: E402


def clinc_rows():
    d = json.loads((RAW / "CLINC150" / "data_full.json").read_text(encoding="utf-8"))
    return [(t, l) for t, l in d["train"] if l != "oos"]


def bank_rows():
    with open(RAW / "BANKING77" / "train.csv", newline="", encoding="utf-8") as f:
        return [(r["text"], r["category"]) for r in csv.DictReader(f)]


def massive_rows():
    out = []
    with open(RAW / "MASSIVE_enUS" / "en-US.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["partition"] == "train":
                out.append(r)
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    sets = {
        "CLINC150": {near_key(t) for t, _ in clinc_rows()},
        "BANKING77": {near_key(t) for t, _ in bank_rows()},
        "MASSIVE_enUS": {near_key(r["utt"]) for r in massive_rows()},
    }
    sets = {k: {x for x in v if x} for k, v in sets.items()}
    registry = {}
    counts = {}
    for ds, own in sets.items():
        others = set().union(*(s for other, s in sets.items() if other != ds))
        shared = sorted(own & others)
        registry[ds] = shared
        counts[ds] = len(shared)
    payload = {
        "rule": "cross-dataset near_key deletion; official train rows only",
        "datasets": registry,
        "counts": counts,
        "raw_sha256": {
            "CLINC150/data_full.json": sha256_file(RAW / "CLINC150" / "data_full.json"),
            "BANKING77/train.csv": sha256_file(RAW / "BANKING77" / "train.csv"),
            "MASSIVE_enUS/en-US.jsonl": sha256_file(RAW / "MASSIVE_enUS" / "en-US.jsonl"),
        },
    }
    out = RAW / "intent_cross_nearkeys.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("registry", counts, "->", out)
    assert counts == {"CLINC150": 119, "BANKING77": 7, "MASSIVE_enUS": 112}, counts


if __name__ == "__main__":
    main()
