"""Technical GPU preflight for the scoped formal run (single card or TP=2).

Unlike the historical TP=2-only probe this script reads the model scope and
tensor-parallel size from ``configs/<scope>/models.yaml``.  It writes one
immutable ``<model>.tp<N>.json`` report per model, which the freeze step binds
to the run lock.  It emits no request text or gold labels.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import threading
import time
from dataclasses import asdict
from importlib.metadata import version
from itertools import cycle, islice
from pathlib import Path

from per_class_cert.assets import file_hash, load_data_locks, load_generation, read_json, verified_request_assets
from per_class_cert.infer.engine import VLLMEngine
from per_class_cert.infer.workflow import read_jsonl
from per_class_cert.parse import parse_label
from per_class_cert.workflow import (
    SERVER_STATE, _check_gpu, _exclusive, _write_once, local_engine_config,
    prepare_offline_environment,
)


def memory_used(visible: str) -> list[int]:
    output = subprocess.check_output([
        "nvidia-smi", "--id", visible, "--query-gpu=memory.used",
        "--format=csv,noheader,nounits",
    ], text=True)
    return [int(row) for row in output.splitlines()]


def shadow_single_fence(raw: str, allowed: set[str]) -> bool:
    match = re.fullmatch(r"```json\r?\n(.*)\r?\n```", raw.strip(), re.DOTALL)
    return parse_label(match[1] if match else raw, allowed).status == "ok"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chunk-size", required=True, type=int)
    parser.add_argument("--per-dataset", type=int, default=8)
    args = parser.parse_args()
    if not 2 <= args.chunk_size <= 4096 or args.output.exists():
        raise SystemExit("provide a new output path and the intended formal shard size")
    model_id = args.model
    locks, revision, _ = load_data_locks(args.artifacts / "locks")
    models, recipe, generation = load_generation(args.config)
    if model_id not in models:
        raise SystemExit(f"{model_id} is outside the scoped model set")
    request_root = args.artifacts / "requests" / model_id
    requests = verified_request_assets(
        request_root, model_id, models[model_id]["model_lock_hash"], generation, locks
    )
    tokens = read_json(args.artifacts / "preflight" / "tokenizer_report.json")[model_id]
    if tokens["request_manifest"] != requests.manifest or not tokens.get("longest_request_id"):
        raise SystemExit("rerun tokenizer preflight on this exact snapshot")
    legal_names = {
        ds: {label["canonical_name"] for label in lock["label_registry"] if label["k_full_member"]}
        for ds, lock in locks.items()
    }
    rows = read_jsonl(request_root / "content_requests.jsonl")
    rows_by_dataset = {dataset: [] for dataset in locks}
    for row in rows:
        rows_by_dataset[row["dataset_id"]].append(row["content_request_id"])
    dataset_by_id = {row["content_request_id"]: row["dataset_id"] for row in rows}
    sample = [
        item for ds in locks
        for item in islice(rows_by_dataset[ds], args.per_dataset)
    ]
    sample = list(dict.fromkeys([tokens["longest_request_id"], *sample]))
    workload = list(islice(cycle(sample), args.chunk_size))
    config = local_engine_config(model_id, models[model_id], recipe)

    with _exclusive(SERVER_STATE, "gpu.lock"):
        _check_gpu(recipe)
        prepare_offline_environment(recipe)
        stop = threading.Event()
        observations = []

        visible = str(recipe.get("cuda_visible_devices", "0,1"))

        def monitor() -> None:
            while not stop.is_set():
                observations.append(memory_used(visible))
                stop.wait(.25)

        thread = threading.Thread(target=monitor)
        values = None
        engine = VLLMEngine(config)
        thread.start()
        try:
            def generate_meta(keys):
                return [engine.generate_with_metadata([requests.prompts[key]])[0] for key in keys]
            single_meta = generate_meta(sample)
            reverse_meta = generate_meta(list(reversed(sample)))[::-1]
            t0 = time.perf_counter()
            batch_meta = engine.generate_with_metadata([requests.prompts[key] for key in workload])
            elapsed = time.perf_counter() - t0
            head_meta = generate_meta(sample)
            single = [item.text for item in single_meta]
            reverse = [item.text for item in reverse_meta]
            head = [item.text for item in head_meta]
            variants = zip(single, reverse, head)
            raw_differences = label_differences = invalid = shadow_invalid = prompt_mismatches = 0
            for key, outputs in zip(sample, variants):
                raw_differences += len(set(outputs)) > 1
                allowed = legal_names[dataset_by_id[key]]
                parsed = [parse_label(output, allowed) for output in outputs]
                label_differences += len({(value.status, value.label) for value in parsed}) > 1
                invalid += parsed[0].status == "invalid"
                shadow_invalid += not shadow_single_fence(outputs[0], allowed)
            for key, meta in zip(sample, single_meta):
                prompt_mismatches += meta.prompt_token_ids_sha256 != requests.rendered_hashes[key]
            batch = [item.text for item in batch_meta]
            values = {
                "schema": "tacl4.gpu-technical-preflight.v1", "model_id": model_id,
                "status": "pass",
                "data_revision": revision, "generation_lock_hash": generation,
                "tensor_parallel_size": int(recipe["tensor_parallel_size"]),
                "cuda_visible_devices": recipe.get("cuda_visible_devices"),
                "config": asdict(config),
                "request_manifest_sha256": file_hash(request_root / "request_manifest.json"),
                "chunk_size": args.chunk_size, "n_replay_probe": len(sample),
                "raw_replay_differences": raw_differences,
                "label_replay_differences": label_differences,
                "strict_invalid_probe": invalid,
                "strict_invalid_fraction": invalid / len(sample),
                "prompt_token_id_mismatches": prompt_mismatches,
                "shadow_single_fence_invalid_probe": shadow_invalid,
                "requests_per_second": len(batch) / elapsed,
                "max_json_output_bytes": max(
                    len(json.dumps(raw, ensure_ascii=False).encode("utf-8")) for raw in batch
                ),
                "environment": {
                    "platform": platform.platform(), "python": platform.python_version(),
                    "vllm": version("vllm"), "torch": version("torch"),
                },
            }
        finally:
            stop.set()
            thread.join()
            engine.close()
        if not observations:
            raise RuntimeError("no GPU memory observations were captured")
        values["peak_mib"] = list(map(max, zip(*observations)))
        _write_once(args.output, values)


if __name__ == "__main__":
    main()
