"""Content requests and request-membership rows (05 r1.1 contract).

One content request per distinct
``(model_id, model_lock_hash, semantic_prompt_hash, rendered_prompt_hash,
generation_lock_hash)``.  A request can serve several `(view, role, instance)`
memberships; the model output is stored once and joined back to members.

Candidates are the bundle's `k_full_member` labels only (MedMentions
UnknownType is audit-only).  Every item target is checked against its context
before a request is formed; a mismatch raises ``DataContractError``.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from .data.contract import DatasetBundle
from .data.pipeline import inventory_by_role
from .prompts import build_request
from .roles import assign_role


class DataContractError(RuntimeError):
    pass


TASK_KIND_BY_DATASET = {
    "CLINC150": "intent",
    "BANKING77": "intent",
    "MASSIVE_enUS": "intent",
    "medmentions_full": "entity",
    "redocred": "relation",
    "maven": "event",
}


@dataclass(frozen=True)
class RequestRecord:
    dataset_id: str
    content_request_id: str
    prompt: str
    semantic_hash: str
    rendered_hash: str
    prompt_version: str


@dataclass(frozen=True)
class Membership:
    content_request_id: str
    dataset_id: str
    role: str
    instance_id: str


@dataclass
class RequestSet:
    requests: dict[str, RequestRecord] = field(default_factory=dict)
    memberships: list[Membership] = field(default_factory=list)

    def stats(self) -> dict:
        by_dataset: dict[str, dict[str, int]] = {}
        for m in self.memberships:
            d = by_dataset.setdefault(m.dataset_id, {"memberships": 0, "requests": 0})
            d["memberships"] += 1
        for r in self.requests.values():
            by_dataset[r.dataset_id]["requests"] += 1
        return {"requests": len(self.requests), "memberships": len(self.memberships), "by_dataset": by_dataset}


def _target_mentions(target: Mapping | None) -> Iterable[Mapping]:
    if target is None:
        return ()
    if "head" in target:
        return list(target["head"]) + list(target["tail"])
    return (target,)


def validate_item_context(bundle: DatasetBundle) -> int:
    """Check every target surface equals its context slice; return item count."""
    checked = 0
    for item in bundle.items:
        for m in _target_mentions(item.target):
            s, e, surface = int(m["start"]), int(m["end"]), str(m["surface"])
            if not (0 <= s < e <= len(item.context)):
                raise DataContractError(
                    f"{bundle.dataset_id}/{item.instance_id}: target span out of range"
                )
            if item.context[s:e] != surface:
                raise DataContractError(
                    f"{bundle.dataset_id}/{item.instance_id}: surface mismatch"
                )
        checked += 1
    return checked


def build_request_set(
    bundles: Mapping[str, DatasetBundle],
    *,
    model_id: str,
    model_lock_hash: str,
    generation_lock_hash: str,
    prompt_version: str = "tacl-r1.1-prompt-v1",
    restrict_to_inventory: bool = True,
    cap_method: str = "legacy_sorted",
    render_fn: Callable[[str], str] | None = None,
) -> RequestSet:
    """Build content requests for the formal inference inventory.

    ``restrict_to_inventory=True`` (protocol default) keeps only one selected
    representative per eligible (role,label) group, i.e. the 48/96/96 cap
    inventory (82,707 memberships across the six datasets).  Unit tests on
    tiny synthetic panels may disable this.
    """
    out = RequestSet()
    for dataset_id, bundle in bundles.items():
        inventory = inventory_by_role(bundle, cap_method=cap_method) if restrict_to_inventory else None
        task_kind = TASK_KIND_BY_DATASET.get(dataset_id)
        if task_kind is None:
            raise DataContractError(f"unknown dataset {dataset_id!r}")
        labels = [lab for lab in bundle.labels if lab.k_full_member]
        names = [lab.canonical_name for lab in labels]
        if len(set(names)) != len(names):
            raise DataContractError(f"{dataset_id}: duplicate canonical label names")
        k_full_ids = {lab.label_id for lab in bundle.labels if lab.k_full_member}
        label_ids = {lab.label_id for lab in bundle.labels}
        validate_item_context(bundle)
        for item in bundle.items:
            if item.label_id not in label_ids:
                raise DataContractError(f"{dataset_id}: label {item.label_id!r} not registered")
            if item.label_id not in k_full_ids:
                # Audit-only single positions (MedMentions UnknownType) never
                # enter the prediction/request panel.
                continue
            role = assign_role(dataset_id, item.group_id)
            if inventory is not None and item.instance_id not in inventory[role].get(
                item.label_id, ()
            ):
                continue
            req = build_request(
                task_kind,
                item.context,
                item.target,
                labels,
                model_id=model_id,
                model_lock_hash=model_lock_hash,
                generation_lock_hash=generation_lock_hash,
                render_fn=render_fn,
            )
            existing = out.requests.get(req.content_request_id)
            if existing is not None and existing.prompt != req.prompt:
                raise DataContractError("content_request_id collision with different prompt")
            out.requests.setdefault(
                req.content_request_id,
                RequestRecord(
                    dataset_id=dataset_id,
                    content_request_id=req.content_request_id,
                    prompt=req.prompt,
                    semantic_hash=req.semantic_hash,
                    rendered_hash=req.rendered_hash,
                    prompt_version=prompt_version,
                ),
            )
            out.memberships.append(
                Membership(req.content_request_id, dataset_id, role, item.instance_id)
            )
    return out


def _write_jsonl(path: Path, rows: Sequence[Mapping]) -> tuple[int, str]:
    import hashlib

    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            line = json.dumps(dict(row), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            f.write(line + "\n")
            h.update((line + "\n").encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())
    return len(rows), h.hexdigest()


def write_request_set(rs: RequestSet, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    req_rows = [
        {
            "content_request_id": r.content_request_id,
            "dataset_id": r.dataset_id,
            "prompt": r.prompt,
            "semantic_hash": r.semantic_hash,
            "rendered_prompt_hash": r.rendered_hash,
            "prompt_version": r.prompt_version,
        }
        for r in sorted(rs.requests.values(), key=lambda x: x.content_request_id)
    ]
    mem_rows = [
        {
            "content_request_id": m.content_request_id,
            "dataset_id": m.dataset_id,
            "role": m.role,
            "instance_id": m.instance_id,
        }
        for m in sorted(rs.memberships, key=lambda m: (m.content_request_id, m.instance_id))
    ]
    n_req, h_req = _write_jsonl(out / "content_requests.jsonl", req_rows)
    n_mem, h_mem = _write_jsonl(out / "request_membership.jsonl", mem_rows)
    manifest = {
        "n_requests": n_req,
        "requests_sha256": h_req,
        "n_memberships": n_mem,
        "membership_sha256": h_mem,
        "stats": rs.stats(),
    }
    (out / "request_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=1) + "\n",
        encoding="utf-8",
    )
    return manifest
