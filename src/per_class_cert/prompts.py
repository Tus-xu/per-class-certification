"""Unified zero-shot prompt rendering and content request identity (05/08).

The user message has exactly three lines:
1. the fixed task instruction for the task kind;
2. the fixed single-object instruction;
3. a compact JSON object with key order ``candidates,text,target``.

``candidates`` is the full K canonical-name list sorted by ``label_id`` UTF-8
bytes ascending.  ``target`` key order is ``start,end,surface`` for
entity/event and ``head,tail`` for relation; mention dicts in head/tail lists
are sorted by ``(start,end)``.  No gold label is ever included.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

from .encoding import length_prefix, sha256_hex

TASK_INSTRUCTIONS = {
    "intent": "Classify the intent of the utterance.",
    "entity": "Classify the semantic type of the specified entity mention.",
    "event": "Classify the event type of the specified trigger.",
    "relation": "Classify the directed relation from the head entity to the tail entity.",
}

SELECT_INSTRUCTION = (
    'Choose exactly one candidate. Return only a JSON object with key "label" '
    "and the exact candidate string as its value."
)


def _ordered_candidates(labels: Iterable[Any]) -> list[str]:
    """Labels may be LabelRecord objects or (label_id, canonical_name) pairs."""
    items = []
    for lab in labels:
        if hasattr(lab, "label_id"):
            items.append((str(lab.label_id), str(lab.canonical_name)))
        else:
            items.append((str(lab[0]), str(lab[1])))
    items.sort(key=lambda p: p[0].encode("utf-8"))
    return [name for _, name in items]


def _mention(obj: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "start": int(obj["start"]),
        "end": int(obj["end"]),
        "surface": str(obj["surface"]),
    }


def canonical_target(task_kind: str, target: Mapping[str, Any] | None) -> Any:
    if task_kind == "intent":
        if target is not None:
            raise ValueError("intent target must be None")
        return None
    if target is None:
        raise ValueError(f"{task_kind} requires a target")
    if task_kind in ("entity", "event"):
        return _mention(target)
    if task_kind == "relation":
        head = sorted((_mention(m) for m in target["head"]), key=lambda m: (m["start"], m["end"]))
        tail = sorted((_mention(m) for m in target["tail"]), key=lambda m: (m["start"], m["end"]))
        return {"head": head, "tail": tail}
    raise ValueError(f"unknown task kind {task_kind!r}")


def semantic_payload(
    task_kind: str,
    text: str,
    target: Mapping[str, Any] | None,
    labels: Sequence[Any],
) -> dict[str, Any]:
    return {
        "candidates": _ordered_candidates(labels),
        "text": text,
        "target": canonical_target(task_kind, target),
    }


def render_prompt(
    task_kind: str,
    text: str,
    target: Mapping[str, Any] | None,
    labels: Sequence[Any],
) -> str:
    """Return the exact three-line user message."""
    payload = semantic_payload(task_kind, text, target, labels)
    compact = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return TASK_INSTRUCTIONS[task_kind] + "\n" + SELECT_INSTRUCTION + "\n" + compact


def rendered_prompt_hash(prompt: str) -> str:
    return sha256_hex(prompt.encode("utf-8"))


def semantic_prompt_hash(
    task_kind: str,
    text: str,
    target: Mapping[str, Any] | None,
    labels: Sequence[Any],
) -> str:
    payload = semantic_payload(task_kind, text, target, labels)
    canonical = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return sha256_hex(
        length_prefix([TASK_INSTRUCTIONS[task_kind], canonical])
    )


def content_request_id(
    model_id: str,
    model_lock_hash: str,
    semantic_hash: str,
    rendered_hash: str,
    generation_lock_hash: str,
) -> str:
    return sha256_hex(
        length_prefix(
            [model_id, model_lock_hash, semantic_hash, rendered_hash, generation_lock_hash]
        )
    )


@dataclass(frozen=True)
class RequestFields:
    prompt: str
    semantic_hash: str
    rendered_hash: str
    content_request_id: str


def build_request(
    task_kind: str,
    text: str,
    target: Mapping[str, Any] | None,
    labels: Sequence[Any],
    *,
    model_id: str,
    model_lock_hash: str,
    generation_lock_hash: str,
    render_fn: Callable[[str], str] | None = None,
) -> RequestFields:
    prompt = render_prompt(task_kind, text, target, labels)
    sem = semantic_prompt_hash(task_kind, text, target, labels)
    ren = render_fn(prompt) if render_fn is not None else rendered_prompt_hash(prompt)
    cid = content_request_id(model_id, model_lock_hash, sem, ren, generation_lock_hash)
    return RequestFields(prompt, sem, ren, cid)
