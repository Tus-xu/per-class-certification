"""Build SHA-256 model locks from locally downloaded checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import yaml

from per_class_cert.locks import ModelLock, generation_lock_hash


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--output", type=Path, default=Path("configs/model_locks.json"))
    args = parser.parse_args()

    models_yaml = yaml.safe_load((args.config / "models.yaml").read_text(encoding="utf-8"))
    engine = models_yaml["engine"]
    settings = {
        "engine": engine["name"],
        "engine_version": engine["version"],
        "tensor_parallel_size": engine["tensor_parallel_size"],
        "max_model_len": engine["max_model_len"],
        "max_new_tokens": engine["max_new_tokens"],
        "gpu_memory_utilization": engine["gpu_memory_utilization"],
        "generation_config": engine["generation_config"],
        **models_yaml["decode"],
    }
    gen = generation_lock_hash(settings)
    locks, checks = {}, []
    for mid, meta in models_yaml["models"].items():
        base = args.models_dir / Path(meta["local_path"]).name
        files = {}
        for root, dirs, names in os.walk(base):
            dirs[:] = [d for d in dirs if d not in (".cache", ".git")]
            for name in names:
                p = Path(root) / name
                files[p.relative_to(base).as_posix()] = sha256_file(p)
        if not files:
            raise SystemExit(f"missing model files under {base}")
        thinking = "false" if meta["thinking"] is False else str(meta["thinking"])
        lock = ModelLock(mid, meta["repo"], meta["revision"], meta["precision"], thinking, files, meta["local_path"])
        entry = {
            **lock.identity(),
            "local_path": meta["local_path"],
            "file_count": len(files),
            "files": files,
            "model_lock_hash": lock.model_lock_hash(),
            "enforce_eager": meta.get("enforce_eager", False),
        }
        if meta.get("limit_mm_per_prompt"):
            entry["limit_mm_per_prompt"] = meta["limit_mm_per_prompt"]
        locks[mid] = entry
        checks.append({"model_id": mid, "file_count": len(files), "tree_sha256": lock.tree, "model_lock_hash": lock.model_lock_hash()})

    out = {"models": locks, "generation": settings, "generation_lock_hash": gen, "checks": checks}
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
