"""Formal preflight binding, serial orchestration, and evaluator-only scoring."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from .assets import (
    DATA_COUNT, DATASET_IDS, MODEL_IDS, file_hash, load_data_locks, load_generation,
    object_hash, read_json, verified_request_assets,
)
from .config import load_protocol
from .infer.engine import VLLMConfig, VLLMEngine
from .infer.workflow import commit_rows, infer_shards, read_jsonl
from .locks import canonical_json
from .parse import parse_label, parse_label_accept_fence
from .roles import ROLES
from .scoring import score
from .state import StateError, StateStore

PROTOCOL_FILE = "protocol.yaml"
SERVER_STATE = Path(os.environ.get("PCC_STATE_DIR", os.environ.get("TACL_SERVER_STATE", ".pcc_state")))


def resolve_protocol_path(config_dir: Path) -> Path:
    primary = config_dir / PROTOCOL_FILE
    if primary.is_file():
        return primary
    legacy = config_dir / "protocol_tacl_r1_1.yaml"
    return legacy if legacy.is_file() else primary
FORMAL_CHECKS = (
    "data_scope", "cap_rule", "d01_independent_confirmation", "triage_rule",
    "scoring_policy", "permissions", "blind_fs_probe", "offline_dry_run",
)


def _code_hash() -> str:
    here = Path(__file__).resolve().parent
    return object_hash({
        path.relative_to(here).as_posix(): file_hash(path)
        for path in here.rglob("*.py")
    })


def _approval_check(
    evidence: dict, revision: str, generation: str, method: str,
    *, models: dict | None = None, recipe: dict | None = None,
) -> None:
    """Validate a GO record against the actual scoped model set and serving recipe.

    The historical four-model TP=2 run and the single-card two-model scope use
    the same checks; ``models`` and ``recipe`` make the evidence explicit
    instead of assuming a fixed matrix.
    """
    models = models or {model: {} for model in MODEL_IDS}
    model_ids = tuple(models)
    tp = int((recipe or {}).get("tensor_parallel_size", 2))
    if (evidence.get("data_revision") != revision
            or evidence.get("generation_lock_hash") != generation
            or evidence.get("code_hash") != _code_hash()
            or evidence.get("cap_method") != method
            or evidence.get("decision") != "GO"
            or not evidence.get("approved_by")):
        raise ValueError("approval must bind GO, approver, cap rule, data, generation and code")
    if list(evidence.get("model_ids", model_ids)) != list(model_ids):
        raise ValueError("approval model scope does not match models.yaml")
    for check in FORMAL_CHECKS:
        entry = evidence["checks"].get(check, {})
        if entry.get("status") != "pass" or not entry.get("evidence"):
            raise ValueError(f"preflight or scope decision pending: {check}")
    if not isinstance(evidence.get("chunk_size"), int) or not 1 <= evidence["chunk_size"] <= 4096:
        raise ValueError("freeze an explicitly preflighted scheduler chunk size")
    if type(evidence.get("output_bytes_bound")) is not int or evidence["output_bytes_bound"] <= 0:
        raise ValueError("record a storage allowance from the measured preflight artifacts")
    gpu_root = evidence.get("gpu") or evidence.get("tp2") or {}
    if set(gpu_root) != set(model_ids):
        raise ValueError("approval GPU evidence must cover exactly the scoped models")
    for model in model_ids:
        gpu = gpu_root[model]
        if (gpu.get("status") != "pass" or gpu.get("tensor_parallel_size") != tp
                or not gpu.get("log_sha256") or not gpu.get("request_manifest_sha256")
                or not gpu.get("environment")
                or len(gpu.get("peak_mib", [])) != tp
                or any(not 0 < value <= 24576 for value in gpu["peak_mib"])
                or not math.isfinite(gpu.get("requests_per_second", 0))
                or gpu["requests_per_second"] <= 0
                or gpu.get("replay_status") not in {"matched", "differences_reviewed"}):
            raise ValueError(f"{tp}-GPU preflight evidence missing: {model}")


def freeze(config: Path, artifacts: Path, evidence_file: Path, output: Path) -> dict:
    locks, revision, method = load_data_locks(artifacts / "locks")
    models, recipe, generation = load_generation(config)
    active = tuple(models)
    tp = int(recipe["tensor_parallel_size"])
    evidence = read_json(evidence_file)
    _approval_check(evidence, revision, generation, method, models=models, recipe=recipe)
    protocol = load_protocol(resolve_protocol_path(config))
    registry_file = artifacts / "locks" / "private_group_registry.json"
    groups = read_json(registry_file) if registry_file.exists() else None
    if groups is not None:
        if (groups["data_revision"] != revision
                or object_hash({key: value for key, value in groups.items() if key != "sha256"})
                != groups["sha256"]):
            raise ValueError("group metadata does not bind the frozen inventory")
        for dataset, lock in locks.items():
            chosen = {item for labels in lock["inventory"].values()
                      for inventory in labels.values() for item in inventory}
            if groups["groups_by_dataset"][dataset].keys() != chosen:
                raise ValueError(f"group metadata does not cover the locked requests: {dataset}")
    request_hashes = {}
    tokens = read_json(artifacts / "preflight" / "tokenizer_report.json")
    gpu_evidence = evidence.get("gpu") or evidence.get("tp2") or {}
    for model_id in active:
        path = artifacts / "requests" / model_id
        request_hashes[model_id] = file_hash(path / "request_manifest.json")
        approval = gpu_evidence[model_id]
        gpu_report = artifacts / "preflight" / f"{model_id}.tp{tp}.json"
        if approval["log_sha256"] != file_hash(gpu_report):
            raise ValueError(f"TP={tp} preflight artifact differs from evidence: {model_id}")
        gpu_probe = read_json(gpu_report)
        if (gpu_probe["schema"] not in (
                    "tacl4.gpu-technical-preflight.v1", "tacl4.tp2-technical-preflight.v1")
                or gpu_probe["model_id"] != model_id or gpu_probe["data_revision"] != revision
                or gpu_probe["generation_lock_hash"] != generation
                or gpu_probe["chunk_size"] != evidence["chunk_size"]
                or gpu_probe["tensor_parallel_size"] != tp
                or any(approval[key] != gpu_probe[key] for key in (
                    "peak_mib", "environment", "tensor_parallel_size",
                    "requests_per_second", "request_manifest_sha256",
                ))
                or approval["request_manifest_sha256"] != request_hashes[model_id]
                or (approval["replay_status"] == "matched" and gpu_probe["label_replay_differences"] != 0)):
            raise ValueError(f"TP={tp} preflight used a different request snapshot: {model_id}")
        request = verified_request_assets(
            path, model_id, models[model_id]["model_lock_hash"], generation, locks
        )
        token_check = tokens[model_id]
        if (token_check["request_manifest"] != request.manifest
                or token_check["over_limit"] or token_check["n_label_too_long"]
                or token_check.get("error") or len(request.prompts) != DATA_COUNT):
            raise ValueError(f"full tokenizer preflight missing or mismatched: {model_id}")
    frozen = {
        "schema": "tacl4.run-lock.v1", "protocol_version": protocol.protocol_version,
        "protocol_file_sha256": file_hash(resolve_protocol_path(config)), "data_revision": revision,
        "code_hash": _code_hash(), "cap_method": method, "generation_lock_hash": generation,
        "model_ids": list(active), "tensor_parallel_size": tp,
        "cuda_visible_devices": recipe.get("cuda_visible_devices", "0,1"),
        "generation_recipe": recipe, "model_locks": models, "request_manifests": request_hashes,
        "approval": evidence, "group_registry_sha256": file_hash(registry_file) if groups else None,
    }
    frozen["run_lock_sha256"] = object_hash(frozen)
    _write_once(output, frozen)
    return frozen


def _write_once(path: Path, value: dict) -> None:
    content = (canonical_json(value) + "\n").encode("utf-8")
    if path.exists():
        if path.read_bytes() != content:
            raise StateError(f"immutable output already exists: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name("." + path.name + "." + os.urandom(8).hex())
    try:
        with temp.open("xb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temp, path)
        except FileExistsError:
            if path.read_bytes() != content:
                raise StateError(f"immutable output already exists: {path}") from None
    finally:
        temp.unlink(missing_ok=True)


def load_run(config: Path, artifacts: Path, run_lock: Path, model_id: str):
    record = read_json(run_lock)
    digest = record["run_lock_sha256"]
    if (object_hash({k: v for k, v in record.items() if k != "run_lock_sha256"}) != digest
            or record["schema"] != "tacl4.run-lock.v1"
            or record["code_hash"] != _code_hash()
            or record["protocol_file_sha256"] != file_hash(resolve_protocol_path(config))):
        raise ValueError("formal run lock no longer matches the protocol or implementation")
    locks, revision, method = load_data_locks(artifacts / "locks")
    models, recipe, generation = load_generation(config)
    if (record["data_revision"] != revision or record["generation_lock_hash"] != generation
            or record["cap_method"] != method or record["model_locks"] != models
            or record["generation_recipe"] != recipe
            or list(record.get("model_ids", [])) != list(models)
            or record.get("tensor_parallel_size") != int(recipe["tensor_parallel_size"])):
        raise ValueError("formal run lock does not bind the current data or model assets")
    _approval_check(record["approval"], revision, generation, method, models=models, recipe=recipe)
    request_path = artifacts / "requests" / model_id
    if file_hash(request_path / "request_manifest.json") != record["request_manifests"][model_id]:
        raise ValueError(f"request manifest changed: {model_id}")
    assets = verified_request_assets(
        request_path, model_id, models[model_id]["model_lock_hash"], generation, locks
    )
    return record, locks, assets


def _run_id(record: dict, model_id: str) -> str:
    return f"run_{model_id}_{record['run_lock_sha256']}"


def _state(root: Path) -> StateStore:
    return StateStore(root / "run_state.db", artifact_root=root)


def _require_order(root: Path, store: StateStore, record: dict, model_id: str) -> None:
    order = tuple(record.get("model_ids") or MODEL_IDS)
    if model_id not in order:
        raise StateError(f"model {model_id} is outside the frozen run scope")
    for previous in order[:order.index(model_id)]:
        run = _run_id(record, previous)
        manifest = root / run / "ARCHIVED" / "accepted.jsonl"
        if not store.verify_commit(run, "ARCHIVED", "accepted.jsonl", manifest):
            raise StateError(f"archive {previous} before starting {model_id}")
        for row in read_jsonl(manifest):
            name = row["dataset_id"] + ".jsonl"
            panel = root / run / "ANALYZED" / name
            if (not store.verify_commit(run, "ANALYZED", name, panel)
                    or file_hash(panel) != row["sha256"]):
                raise StateError(f"prior model analysis is no longer intact: {previous}/{name}")


@contextmanager
def _exclusive(root: Path, name: str = "workflow.lock"):
    if sys.platform != "linux":
        raise RuntimeError("the formal workflow runs on the Linux inference server")
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    with (root / name).open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise StateError("another project process holds the workflow lock") from None
        yield


def _check_gpu(recipe: dict) -> None:
    visible = str(recipe.get("cuda_visible_devices", "0,1")).split(",")
    tp = int(recipe["tensor_parallel_size"])
    if tp != len(visible) or tp not in (1, 2):
        raise StateError("tensor_parallel_size must match the scoped visible GPU devices")
    gpu = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,name,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ], text=True)
    cards = {row[0]: row for row in (
        tuple(field.strip() for field in line.split(",")) for line in gpu.splitlines()
    )}
    if any(index not in cards for index in visible):
        raise StateError("a scoped GPU device is not present on this host")
    for index in visible:
        _, name, total, free = cards[index]
        if (("RTX 3090" not in name and "RTX 4090" not in name)
                or int(free) < math.ceil(int(total) * recipe["gpu_memory_utilization"])):
            raise StateError(f"scoped GPU {index} lacks the required RTX free VRAM")
    current = os.environ.get("CUDA_VISIBLE_DEVICES")
    if current not in (None, "", ",".join(visible)):
        raise StateError("CUDA_VISIBLE_DEVICES disagrees with the frozen run scope")


def local_engine_config(model_id: str, model: dict, recipe: dict) -> VLLMConfig:
    return VLLMConfig(
        model_id=model_id, model_path=model["local_path"],
        tensor_parallel_size=recipe["tensor_parallel_size"],
        max_model_len=recipe["max_model_len"], max_new_tokens=recipe["max_new_tokens"],
        gpu_memory_utilization=recipe["gpu_memory_utilization"], seed=recipe["seed"],
        generation_config=recipe["generation_config"],
        chat_template_kwargs={"enable_thinking": False} if model_id == "Model01" else None,
        dtype="bfloat16" if model["precision"] == "bf16" else None,
        tokenizer_mode="mistral" if model_id == "Model04" else "auto",
        config_format="mistral" if model_id == "Model04" else None,
        load_format="mistral" if model_id == "Model04" else None,
        enforce_eager=bool(model.get("enforce_eager", False)),
        limit_mm_per_prompt=model.get("limit_mm_per_prompt"),
        max_num_seqs=recipe.get("max_num_seqs"),
        max_num_batched_tokens=recipe.get("max_num_batched_tokens"),
    )


def prepare_offline_environment(recipe: dict | None = None) -> None:
    visible = (recipe or {}).get("cuda_visible_devices", "0,1")
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES=str(visible),
        VLLM_NO_USAGE_STATS="1",
    )


def infer(config: Path, artifacts: Path, root: Path, run_lock: Path, model_id: str) -> dict:
    record, _, assets = load_run(config, artifacts, run_lock, model_id)
    recipe, model = record["generation_recipe"], record["model_locks"][model_id]
    with _exclusive(root), _exclusive(SERVER_STATE, "gpu.lock"):
        store, run = _state(root), _run_id(record, model_id)
        _require_order(root, store, record, model_id)
        done = root / run / "INFER_COMPLETE" / "shards.jsonl"
        if store.verify_commit(run, "INFER_COMPLETE", done.name, done):
            files = _completed_shards(root, record, model_id, store, len(assets.prompts))
            return {"model_id": model_id, "shards": len(files), "requests": len(assets.prompts)}
        _check_gpu(recipe)
        if shutil.disk_usage(root).free < record["approval"]["output_bytes_bound"]:
            raise StateError("run directory lacks the approved storage allowance")
        if not Path(model["local_path"]).is_dir():
            raise ValueError("locked model path is not local")
        for filename, digest in model["files"].items():
            if file_hash(Path(model["local_path"]) / filename) != digest:
                raise ValueError(f"local model file differs from the lock: {model_id}/{filename}")
        prepare_offline_environment(recipe)
        engine = VLLMEngine(local_engine_config(model_id, model, recipe))
        try:
            paths = infer_shards(
                engine, assets.prompts, store, root, run,
                chunk_size=record["approval"]["chunk_size"],
            )
        finally:
            engine.close()
        commit_rows(store, run, "INFER_COMPLETE", root, "shards.jsonl", [
            {"name": path.name, "sha256": file_hash(path)} for path in paths
        ])
    return {"model_id": model_id, "shards": len(paths), "requests": len(assets.prompts)}


def _completed_shards(root: Path, record: dict, model_id: str, store: StateStore, expected: int):
    run = _run_id(record, model_id)
    manifest = root / run / "INFER_COMPLETE" / "shards.jsonl"
    if not store.verify_commit(run, "INFER_COMPLETE", manifest.name, manifest):
        raise StateError(f"{model_id} has no completed inference manifest")
    paths = []
    rows = read_jsonl(manifest)
    chunk = record["approval"]["chunk_size"]
    if len(rows) != (expected + chunk - 1) // chunk:
        raise StateError("unexpected number of inference shards")
    for index, row in enumerate(rows):
        name = f"{index:08d}.jsonl"
        path = root / run / "INFER" / name
        if (row["name"] != name or not store.verify_commit(run, "INFER", name, path)
                or file_hash(path) != row["sha256"]):
            raise StateError(f"invalid terminal shard: {path}")
        paths.append(path)
    return paths


def score_requests(
    locks: dict, membership: dict, terminal: dict[str, str],
    *, selected_roles: tuple[str, ...] = ROLES, accept_fence: bool = False,
) -> dict:
    if terminal.keys() != set(membership.values()):
        raise StateError("terminal requests are missing, unexpected or incomplete")
    scored = {}
    for dataset, lock in locks.items():
        names = {row["label_id"]: row["canonical_name"] for row in lock["label_registry"]
                 if row["k_full_member"]}
        allowed = set(names.values())
        parsed = {}
        roles = {}
        for role in selected_roles:
            roles[role] = {}
            for gold, ids in lock["inventory"][role].items():
                for instance in ids:
                    request_id = membership[dataset, role, instance]
                    if request_id not in parsed:
                        parser = parse_label_accept_fence if accept_fence else parse_label
                        parsed[request_id] = parser(terminal[request_id], allowed)
                    roles[role][instance] = score(parsed[request_id], names[gold])
        scored[dataset] = roles
    return scored


def _blind_call(operation: str, payload: object) -> dict:
    src = str(Path(__file__).resolve().parents[1])
    bootstrap = (
        "import sys; sys.path.insert(0, sys.argv.pop(1)); "
        "from per_class_cert.private_worker import main; raise SystemExit(main())"
    )
    environment = {"PATH": os.defpath, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    completed = subprocess.run(
        [sys.executable, "-IB", "-X", "utf8", "-c", bootstrap, src, operation],
        input=canonical_json(payload), text=True, encoding="utf-8", capture_output=True,
        close_fds=True, env=environment, cwd="/", check=False,
    )
    if completed.returncode:
        raise StateError(f"blind {operation} worker failed: {completed.stderr[-3000:]}")
    return json.loads(completed.stdout)


def blind_probe(paths: list[Path]) -> dict:
    for path in paths:
        with path.open("rb") as stream:
            stream.read(1)
    return _blind_call("probe", [str(path.absolute()) for path in paths])


def analyze(config: Path, artifacts: Path, root: Path, run_lock: Path, model_id: str) -> dict:
    from .eval.analysis import (
        AnalysisSettings, build_pilot_view, evaluate_panel, release_panel, verify_commitment,
    )
    from .eval.triage_flow import archive_scored

    record, locks, assets = load_run(config, artifacts, run_lock, model_id)
    settings = AnalysisSettings.from_protocol(resolve_protocol_path(config))
    with _exclusive(root):
        store, run = _state(root), _run_id(record, model_id)
        _require_order(root, store, record, model_id)
        paths = _completed_shards(root, record, model_id, store, len(assets.prompts))
        terminal = {}
        for path in paths:
            for row in read_jsonl(path):
                request = row["content_request_id"]
                if (request in terminal or row["status"] != "terminal"
                        or not isinstance(row["raw_output"], str)):
                    raise StateError(f"duplicate or nonterminal request: {request}")
                terminal[request] = row["raw_output"]
        pilot = score_requests(
            locks, assets.membership, terminal, selected_roles=("pilot",), accept_fence=True,
        )
        plans = {}
        for dataset in DATASET_IDS:
            lock, roles = locks[dataset], pilot[dataset]
            archive_scored(store, root, run, dataset, roles)
            filename = dataset + ".jsonl"
            plan_path = root / run / "COMMITTED_PLAN" / filename
            if not store.verify_commit(run, "COMMITTED_PLAN", filename, plan_path):
                plan = _blind_call("plan", {
                    "pilot_view": build_pilot_view(lock),
                    "scores": {key: asdict(value) for key, value in roles["pilot"].items()},
                    "model_id": model_id, "settings": asdict(settings),
                })
                commit_rows(store, run, "COMMITTED_PLAN", root, filename, [plan])
            plan, = read_jsonl(plan_path)
            verify_commitment(lock, plan)
            plans[dataset] = plan_path
        hidden = score_requests(
            locks, assets.membership, terminal, selected_roles=("target", "reserve"),
            accept_fence=True,
        )
        acceptance = []
        for dataset in DATASET_IDS:
            filename = dataset + ".jsonl"
            lock, roles = locks[dataset], hidden[dataset]
            archive_scored(store, root, run, dataset, roles)
            panel_path = root / run / "ANALYZED" / filename
            if not store.verify_commit(run, "ANALYZED", filename, panel_path):
                plan, = read_jsonl(plans[dataset])
                result = evaluate_panel(lock, plan, roles["target"], roles["reserve"])
                commit_rows(store, run, "ANALYZED", root, filename, [result])
            acceptance.append({"dataset_id": dataset, "sha256": file_hash(panel_path)})
            panel, = read_jsonl(panel_path)
            release = release_panel(panel)
            release["data_revision"] = record["data_revision"]
            release["model_revision"] = record["model_locks"][model_id]["revision"]
            commit_rows(store, run, "RELEASE_CELL", root, filename, [release])
        commit_rows(store, run, "ARCHIVED", root, "accepted.jsonl", acceptance)
    return {"model_id": model_id, "accepted_datasets": len(acceptance)}


def release(
    config: Path, artifacts: Path, root: Path, run_lock: Path, directory: Path,
    *, include_diagnostics: bool = False,
) -> Path:
    from .eval.analysis import AnalysisSettings
    from .eval.real_sensitivity import confusion_sensitivity, shared_group_influence
    from .eval.triage_flow import read_scored, triage_matrix

    record = read_json(run_lock)
    locks, revision, _ = load_data_locks(artifacts / "locks")
    if (record["data_revision"] != revision or record["code_hash"] != _code_hash()
            or object_hash({k: v for k, v in record.items() if k != "run_lock_sha256"})
            != record["run_lock_sha256"]):
        raise ValueError("paper release must bind the current code and data")
    model_ids = tuple(record.get("model_ids") or MODEL_IDS)
    with _exclusive(root):
        store = _state(root)
        members = []
        for model_id in model_ids:
            run = _run_id(record, model_id)
            archive = root / run / "ARCHIVED" / "accepted.jsonl"
            if not store.verify_commit(run, "ARCHIVED", archive.name, archive):
                raise StateError(f"cannot release paper tables before archiving {model_id}")
            for dataset in DATASET_IDS:
                filename = dataset + ".jsonl"
                path = root / run / "RELEASE_CELL" / filename
                if not store.verify_commit(run, "RELEASE_CELL", filename, path):
                    raise StateError(f"missing accepted released cell: {model_id}/{dataset}")
                cell, = read_jsonl(path)
                name = f"cells/{model_id}/{dataset}.json"
                _write_once(directory / name, cell)
                members.append({
                    "model_id": model_id, "dataset_id": dataset, "path": name,
                    "sha256": file_hash(directory / name), "status": "accepted",
                })
        base_manifest = {
            "schema": "tacl4.paper-release.v1", "kind": "formal",
            "protocol_version": record["protocol_version"],
            "data_revision": record["data_revision"], "model_ids": list(model_ids),
            "cells": members, "triage": None,
        }
        base_path = directory / "release_manifest.json"
        _write_once(base_path, base_manifest)
        if not include_diagnostics:
            return base_path
        model_runs = {model_id: _run_id(record, model_id) for model_id in model_ids}
        aggregate_run = "aggregate_" + record["run_lock_sha256"]
        settings = AnalysisSettings.from_protocol(resolve_protocol_path(config))
        triage = triage_matrix(locks, settings, model_runs, store, root, aggregate_run, _blind_call)
        triage_path = directory / "triage.json"
        _write_once(triage_path, triage)
        group_registry = None
        if record["group_registry_sha256"] is not None:
            group_file = artifacts / "locks" / "private_group_registry.json"
            if file_hash(group_file) != record["group_registry_sha256"]:
                raise ValueError("group metadata changed after freeze")
            group_registry = read_json(group_file)["groups_by_dataset"]
        robustness = []
        for model_id, run in model_runs.items():
            for dataset, lock in locks.items():
                pilot = read_scored(store, root, run, dataset, "pilot")
                target = read_scored(store, root, run, dataset, "target")
                robustness.append({
                    "model_id": model_id, "dataset_id": dataset,
                    "confusion": confusion_sensitivity(
                        lock, pilot, target, root_seed=settings.root_seed, repeats=settings.paired_repeats,
                    ),
                    "known_group_influence": (
                        shared_group_influence(
                            lock, target, group_registry[dataset], root_seed=settings.root_seed,
                        ) if group_registry is not None else {"status": "group_registry_unavailable"}
                    ),
                })
        _write_once(directory / "appendix_real.json", {
            "data_revision": revision, "run_lock_sha256": record["run_lock_sha256"],
            "provenance": "archived_formal_pilot_and_target_scores", "cells": robustness,
        })
        manifest = directory / "release_manifest_extended.json"
        _write_once(manifest, {
            **base_manifest,
            "triage": {"path": "triage.json", "sha256": file_hash(triage_path)},
        })
    return manifest
