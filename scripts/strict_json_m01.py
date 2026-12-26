"""Offline strict-bare-JSON M01 appendix from archived r1.2 raw outputs."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from per_class_cert.assets import DATASET_IDS  # noqa: E402
from per_class_cert.eval.analysis import AnalysisSettings, build_pilot_view, commit_panel  # noqa: E402
from per_class_cert.infer.workflow import read_jsonl  # noqa: E402
from per_class_cert.workflow import _completed_shards, _run_id, _state, load_run, score_requests  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--artifacts", type=Path, required=True)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--run-lock", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise SystemExit("output directory must be fresh")
    record, locks, assets = load_run(args.config, args.artifacts, args.run_lock, args.model)
    settings = AnalysisSettings.from_protocol((args.config / "protocol.yaml" if (args.config / "protocol.yaml").is_file() else args.config / "protocol_tacl_r1_1.yaml"))
    run = _run_id(record, args.model)
    paths = _completed_shards(args.run_root, record, args.model, _state(args.run_root), len(assets.prompts))
    terminal = {}
    for path in paths:
        for row in read_jsonl(path):
            terminal[row["content_request_id"]] = row["raw_output"]
    strict = score_requests(
        locks, assets.membership, terminal, selected_roles=("pilot",), accept_fence=False,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {"model_id": args.model, "run_lock_sha256": record["run_lock_sha256"],
               "scoring": "strict_bare_json_offline_appendix"}
    for dataset in DATASET_IDS:
        lock = locks[dataset]
        view = build_pilot_view(lock)
        panel = commit_panel(view, strict[dataset]["pilot"], model_id=args.model, settings=settings)
        result = {"dataset_id": dataset, "model_id": args.model,
                  "M01": panel["M01"], "strict_scores_sha256": panel["pilot_scores_sha256"]}
        path = args.output / (dataset + ".json")
        path.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=1) + "\n",
                        encoding="utf-8")
        summary[dataset] = {"primary12": panel["M01"]["primary12"],
                            "low6": panel["M01"]["low6"]}
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"model_id": args.model, "datasets": len(DATASET_IDS)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
