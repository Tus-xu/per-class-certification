"""Download the four pinned open-source BF16 checkpoints and verify LFS hashes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml
from huggingface_hub import HfApi, snapshot_download

IGNORE = ["*.bin", "*.pth", "*.gguf", "*.onnx", "*.msgpack", "*.h5", "*.ot"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--cache-dir", type=Path, default=Path("hf_cache"))
    parser.add_argument("--manifest-out", type=Path, default=Path("artifacts/model_download_manifest.json"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    api = HfApi()
    args.models_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for mid, meta in cfg["models"].items():
        repo = meta["repo"]
        revision = meta["revision"]
        target = args.models_dir / Path(meta["local_path"]).name
        print(f"Downloading {mid}: {repo}@{revision[:10]} -> {target}", flush=True)
        snapshot_download(
            repo_id=repo,
            revision=revision,
            local_dir=target,
            cache_dir=args.cache_dir,
            max_workers=8,
            ignore_patterns=IGNORE,
        )
        info = api.model_info(repo, revision=revision, files_metadata=True)
        expected = {
            sib.rfilename: (sib.lfs.get("sha256") or sib.lfs.get("oid"), sib.lfs.get("size"))
            for sib in info.siblings
            if getattr(sib, "lfs", None)
        }
        files, mismatches = {}, []
        for path in sorted(target.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(target).as_posix()
            if rel.startswith(".cache/"):
                continue
            digest = sha256_file(path)
            files[rel] = {"sha256": digest, "bytes": path.stat().st_size}
            if rel in expected:
                want, size = expected[rel]
                if digest != want or (size is not None and path.stat().st_size != size):
                    mismatches.append({"file": rel, "want": want, "got": digest})
        if mismatches:
            raise SystemExit(f"LFS hash mismatch for {mid}: {mismatches[:5]}")
        manifest[mid] = {"repo": repo, "revision": revision, "path": str(target), "files": files}
        print(f"Verified {mid}: {len(files)} files ({len(expected)} LFS)", flush=True)

    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
