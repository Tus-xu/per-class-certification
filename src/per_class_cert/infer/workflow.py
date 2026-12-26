"""Transactional, resumable inference over an already-frozen ordered request set."""

from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

from ..locks import canonical_json
from ..state import ShardValidationError, StateError, StateStore, temp_path_for
from .engine import Engine
from .runner import run_batch


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def commit_rows(
    state: StateStore, run_id: str, stage: str, root: Path, name: str, rows: list[dict]
) -> Path:
    """Commit already-computed deterministic rows or verify an identical replay."""
    path = root / run_id / stage / name
    content = "".join(canonical_json(row) + "\n" for row in rows).encode("utf-8")
    if state.verify_commit(run_id, stage, name, path):
        if path.read_bytes() != content:
            raise ShardValidationError(f"replay would change committed artifact: {path}")
        return path
    owner = secrets.token_hex(16)
    if not state.claim(run_id, stage, name, owner, ttl_s=90):
        raise StateError(f"stage already claimed: {stage}/{name}")
    try:
        _publish(state, run_id, stage, path, owner, content, len(rows))
    finally:
        state.release(run_id, stage, name, owner)
    return path


def _publish(state, run_id, stage, path, owner, content, count):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = temp_path_for(path)
    if path.exists():
        # A process can stop after filesystem publish and before SQLite commit.
        # Only an exact match to the expected payload is adoptable.
        if path.read_bytes() != content:
            raise ShardValidationError(f"uncommitted output requires inspection: {path}")
        receipt = state.commit(
            run_id, stage, path.name, path, hashlib.sha256(content).hexdigest(),
            count, owner_token=owner, already_published=True,
        )
    else:
        pending.write_bytes(content)
        receipt = state.commit(
            run_id, stage, path.name, path, hashlib.sha256(content).hexdigest(),
            count, owner_token=owner,
        )
    if not receipt:
        raise StateError(f"commit declined: {path}")
    state.append_manifest({
        "run_id": run_id,
        "stage": stage,
        "shard": path.name,
        "status": "COMMITTED",
        "committed_hash": hashlib.sha256(content).hexdigest(),
        "n_items": count,
        "time_utc": datetime.now(timezone.utc).isoformat(),
    })


def infer_shards(
    engine: Engine,
    requests: Mapping[str, str],
    state: StateStore,
    root: Path,
    run_id: str,
    *,
    chunk_size: int,
) -> list[Path]:
    if chunk_size < 1 or not requests:
        raise ValueError("a nonempty request set and positive chunk size are required")
    ordered = sorted(requests.items())
    state.recover_orphans(run_id)
    results = []
    for offset in range(0, len(ordered), chunk_size):
        chunk = ordered[offset : offset + chunk_size]
        name = f"{offset // chunk_size:08d}.jsonl"
        success = root / run_id / "INFER" / name
        failure = root / run_id / "INFER_FAILED" / name
        if state.verify_commit(run_id, "INFER_FAILED", name, failure) or failure.exists():
            raise StateError(f"infrastructure_failed: {failure}")
        if state.verify_commit(run_id, "INFER", name, success):
            _verify_order(success, chunk)
            results.append(success)
            continue
        owner = secrets.token_hex(16)
        # The enclosing runner holds the project GPU lock. The lease cannot be
        # retaken after expiry while this PID remains alive.
        if not state.claim(run_id, "INFER", name, owner, ttl_s=90):
            raise StateError(f"inference shard already claimed: {name}")
        try:
            if success.is_file():
                _verify_order(success, chunk)
                _publish(state, run_id, "INFER", success, owner, success.read_bytes(), len(chunk))
            else:
                state.heartbeat(run_id, "INFER", name, owner)
                finals = run_batch(engine, chunk)
                rows = [asdict(record) for record in finals]
                if any(row["status"] != "terminal" for row in rows):
                    commit_rows(state, run_id, "INFER_FAILED", root, name, rows)
                    raise StateError(f"infrastructure_failed: {failure}")
                payload = "".join(canonical_json(row) + "\n" for row in rows).encode("utf-8")
                _publish(state, run_id, "INFER", success, owner, payload, len(rows))
        finally:
            state.release(run_id, "INFER", name, owner)
        results.append(success)
    return results


def _verify_order(path: Path, chunk: list[tuple[str, str]]) -> None:
    rows = read_jsonl(path)
    if ([row.get("content_request_id") for row in rows] != [key for key, _ in chunk]
            or any(row.get("status") != "terminal"
                   or not isinstance(row.get("raw_output"), str) for row in rows)):
        raise ShardValidationError(f"unexpected terminal request set: {path}")
