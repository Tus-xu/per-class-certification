"""Validate six data locks, four model locks and their request membership."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from .data.rebuild import EXPECTED
from .infer.workflow import read_jsonl
from .locks import ModelLock, canonical_json, generation_lock_hash
from .prompts import content_request_id, rendered_prompt_hash
from .roles import ROLES

KNOWN_MODEL_IDS = ("Model01", "Model02", "Model03", "Model04")
# Backward-compatible name for callers that validate the known model universe.
MODEL_IDS = KNOWN_MODEL_IDS
DATASET_IDS = tuple(EXPECTED)
DATA_COUNT = sum(row["inventory"] for row in EXPECTED.values())


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def object_hash(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(
            hashlib, "file_digest"
        ) else _stream_hash(stream)


def _stream_hash(stream) -> str:
    hasher = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        hasher.update(block)
    return hasher.hexdigest()


def load_data_locks(path: Path) -> tuple[dict, str, str]:
    summary = read_json(path / "data_locks_summary.json")
    locks = {ds: read_json(path / f"{ds}.lock.json") for ds in DATASET_IDS}
    hashes = {}
    methods = set()
    for ds, lock in locks.items():
        digest = lock["dataset_lock_hash"]
        totals = lock["totals"]
        expected = EXPECTED[ds]
        if (lock["dataset_id"] != ds
                or object_hash({k: v for k, v in lock.items() if k != "dataset_lock_hash"}) != digest
                or summary["datasets"][ds]["dataset_lock_hash"] != digest
                or totals["k_full"] != expected["k_full"]
                or totals["k_eligible"] != expected["k_eligible"]
                or totals["capped_inventory"] != expected["inventory"]):
            raise ValueError(f"invalid frozen dataset lock: {ds}")
        hashes[ds] = digest
        methods.add(lock.get("cap_method", "legacy_sorted"))
    revision = object_hash(hashes)
    if revision != summary["data_revision"] or len(methods) != 1:
        raise ValueError("dataset locks disagree with the common revision or cap rule")
    return locks, revision, methods.pop()


def load_generation(config: Path) -> tuple[dict, dict, str]:
    """Load the active model set, engine recipe and generation hash.

    The scope is the model list in ``models.yaml``.  The original four-model
    configuration keeps all four; a single-card scope may declare only the
    models whose identities and serving configuration were preflighted.
    """
    model_config = yaml.safe_load((config / "models.yaml").read_text(encoding="utf-8"))
    recorded = read_json(config / "engine_lock.json")
    engine = model_config["engine"]
    settings = {
        "engine": engine["name"], "engine_version": recorded["version"],
        **{key: engine[key] for key in (
            "tensor_parallel_size", "max_model_len", "max_new_tokens",
            "gpu_memory_utilization", "generation_config",
        )},
        **model_config["decode"],
    }
    digest = generation_lock_hash(settings)
    if engine["version"] != recorded["version"] or digest != recorded["generation_lock_hash"]:
        raise ValueError("recorded generation lock does not match the configured engine/decode")
    # Serving placement is scoped by the run configuration but is not part of
    # the generation identity (which pins engine/decode only).
    settings["cuda_visible_devices"] = str(engine.get("cuda_visible_devices", "0,1"))
    for key in ("max_num_seqs", "max_num_batched_tokens"):
        if engine.get(key) is not None:
            settings[key] = int(engine[key])
    active = tuple(model_config["models"])
    unknown = set(active) - set(KNOWN_MODEL_IDS)
    if not active or unknown:
        raise ValueError(f"scope declares unknown or empty model set: {sorted(unknown)}")
    all_locks = read_json(config / "model_locks.json")["models"]
    if set(all_locks) != set(active):
        raise ValueError("scoped model locks do not match the configured model scope")
    models = {model_id: all_locks[model_id] for model_id in active}
    for model_id in active:
        frozen, recipe = models[model_id], model_config["models"][model_id]
        lock = ModelLock(
            model_id, frozen["repo"], frozen["revision"], frozen["precision"],
            frozen["thinking"], frozen["files"], frozen["local_path"],
        )
        if (lock.model_lock_hash() != frozen["model_lock_hash"]
                or lock.tree != frozen["tree_sha256"]
                or any(frozen[key] != recipe[key] for key in ("repo", "revision", "precision", "local_path"))
                or ("false" if recipe["thinking"] is False else recipe["thinking"]) != frozen["thinking"]):
            raise ValueError(f"invalid model identity: {model_id}")
    return models, settings, digest


@dataclass(frozen=True)
class RequestAssets:
    prompts: dict[str, str]
    membership: dict[tuple[str, str, str], str]
    manifest: dict
    rendered_hashes: dict[str, str]


def verified_request_assets(
    path: Path,
    model_id: str,
    model_lock_hash: str,
    generation_hash: str,
    locks: dict,
) -> RequestAssets:
    manifest = read_json(path / "request_manifest.json")
    content = path / "content_requests.jsonl"
    membership = path / "request_membership.jsonl"
    if (file_hash(content) != manifest["requests_sha256"]
            or file_hash(membership) != manifest["membership_sha256"]):
        raise ValueError(f"request bytes mismatch: {model_id}")
    prompts, request_dataset, rendered_hashes = {}, {}, {}
    for row in read_jsonl(content):
        request = row["content_request_id"]
        expected = content_request_id(
            model_id, model_lock_hash, row["semantic_hash"], row["rendered_prompt_hash"], generation_hash
        )
        if (request in prompts or not isinstance(row["rendered_prompt_hash"], str)
                or len(row["rendered_prompt_hash"]) != 64
                or request != expected or row["prompt_version"] != "tacl-r1.1-prompt-v1"
                or row.keys() != {
                    "content_request_id", "dataset_id", "prompt", "semantic_hash",
                    "rendered_prompt_hash", "prompt_version",
                }):
            raise ValueError(f"request identity or projection mismatch: {model_id}/{request}")
        prompts[request] = row["prompt"]
        request_dataset[request] = row["dataset_id"]
        rendered_hashes[request] = row["rendered_prompt_hash"]
    expected_members = {
        (ds, role, instance)
        for ds, lock in locks.items()
        for role in ROLES
        for ids in lock["inventory"][role].values()
        for instance in ids
    }
    member = {}
    for row in read_jsonl(membership):
        key = row["dataset_id"], row["role"], row["instance_id"]
        request = row["content_request_id"]
        if key in member or request_dataset.get(request) != key[0]:
            raise ValueError(f"duplicate or unmatched request membership: {model_id}")
        member[key] = request
    if (member.keys() != expected_members or set(member.values()) != prompts.keys()
            or len(prompts) != manifest["n_requests"] or len(member) != manifest["n_memberships"]):
        raise ValueError(f"request inventory does not match frozen membership: {model_id}")
    return RequestAssets(prompts, member, manifest, rendered_hashes)
