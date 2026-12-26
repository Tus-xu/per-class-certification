"""Model, generation and engine lock identities (05/04/08).

A model lock pins the model identity (repo, revision, precision, thinking mode,
per-file SHA-256 tree).  A generation lock pins decode/engine parameters.  The
content-request identity in prompts.py consumes both hashes.  Nothing here
touches model weights; it only canonicalizes manifests.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Mapping

from .encoding import sha256_hex


def tree_sha256(files: Mapping[str, str]) -> str:
    """SHA-256 of sorted ``"<hash>  <path>"`` lines (LF, trailing LF)."""
    if not files:
        raise ValueError("empty file manifest")
    lines = [f"{h}  {p}" for p, h in sorted(files.items())]
    return sha256_hex(("\n".join(lines) + "\n").encode("utf-8"))


def canonical_json(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class ModelLock:
    model_id: str
    repo: str
    revision: str
    precision: str
    thinking: str
    files: Mapping[str, str]
    local_path: str = ""
    tree: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "tree", tree_sha256(self.files))

    def identity(self) -> dict:
        return {
            "model_id": self.model_id,
            "repo": self.repo,
            "revision": self.revision,
            "precision": self.precision,
            "thinking": self.thinking,
            "tree_sha256": self.tree,
        }

    def model_lock_hash(self) -> str:
        return sha256_hex(canonical_json(self.identity()).encode("utf-8"))


GEN_FIELDS = (
    "engine", "engine_version", "tensor_parallel_size", "max_model_len",
    "max_new_tokens", "gpu_memory_utilization", "generation_config",
    "temperature", "top_p", "top_k", "min_p", "repetition_penalty",
    "presence_penalty", "frequency_penalty", "seed", "n",
)


def generation_lock_hash(gen: Mapping[str, object]) -> str:
    missing = [k for k in GEN_FIELDS if k not in gen]
    if missing:
        raise ValueError(f"generation lock missing fields: {missing}")
    payload = {k: gen[k] for k in GEN_FIELDS}
    return sha256_hex(canonical_json(payload).encode("utf-8"))
