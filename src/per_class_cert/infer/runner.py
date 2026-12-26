"""Bounded-retry batch runner over content requests (05/08).

An attempt is recorded for every engine call.  Only infrastructure failures
are retried (at most two extra attempts with the same configuration); model
content is never retried based on correctness.  If every attempt fails, the
request is ``infrastructure_failed`` — not a wrong item.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

from .engine import Engine


@dataclass(frozen=True)
class AttemptRecord:
    content_request_id: str
    attempt_no: int
    status: str  # "ok" | "error"
    raw_output: str | None
    error: str | None = None
    elapsed_ms: float | None = None
    token_ids: tuple[int, ...] = ()
    finish_reason: str | None = None
    prompt_token_ids_sha256: str | None = None


@dataclass(frozen=True)
class FinalRecord:
    content_request_id: str
    status: str  # "terminal" | "infrastructure_failed"
    raw_output: str | None
    accepted_attempt: int | None
    attempts: tuple[AttemptRecord, ...] = field(default_factory=tuple)
    token_ids: tuple[int, ...] = ()
    finish_reason: str | None = None
    prompt_token_ids_sha256: str | None = None


def run_batch(
    engine: Engine,
    requests: Sequence[tuple[str, str]],
    *,
    max_extra_attempts: int = 2,
    clock: Callable[[], float] = time.monotonic,
) -> list[FinalRecord]:
    """requests = [(content_request_id, prompt), ...]; returns one final per id."""
    if max_extra_attempts < 0:
        raise ValueError("max_extra_attempts must be >= 0")
    ids = [r[0] for r in requests]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate content_request_id in batch")
    prompts = [r[1] for r in requests]
    attempts: list[list[AttemptRecord]] = [[] for _ in ids]
    outcomes: list[FinalRecord | None] = [None] * len(ids)

    for attempt_no in range(0, max_extra_attempts + 1):
        pending = [i for i, o in enumerate(outcomes) if o is None]
        if not pending:
            break
        t0 = clock()
        try:
            if hasattr(engine, "generate_with_metadata"):
                generated = engine.generate_with_metadata([prompts[i] for i in pending])
            else:
                generated = engine.generate([prompts[i] for i in pending])
            t1 = clock()
            if len(generated) != len(pending):
                raise RuntimeError("engine output count mismatch")
            for i, item in zip(pending, generated):
                if isinstance(item, str):
                    text, token_ids, finish, prompt_hash = item, (), None, None
                else:
                    text = item.text
                    token_ids = tuple(item.token_ids)
                    finish = item.finish_reason
                    prompt_hash = item.prompt_token_ids_sha256
                rec = AttemptRecord(
                    ids[i], attempt_no + 1, "ok", text, None, (t1 - t0) * 1000.0,
                    token_ids, finish, prompt_hash,
                )
                attempts[i].append(rec)
                outcomes[i] = FinalRecord(
                    ids[i], "terminal", text, attempt_no + 1, (), token_ids, finish, prompt_hash,
                )
        except Exception as exc:
            t1 = clock()
            for i in pending:
                attempts[i].append(
                    AttemptRecord(
                        ids[i], attempt_no + 1, "error", None, f"{type(exc).__name__}: {exc}",
                        (t1 - t0) * 1000.0,
                    )
                )
    finals: list[FinalRecord] = []
    for i, cid in enumerate(ids):
        o = outcomes[i]
        if o is not None:
            finals.append(o.__class__(
                o.content_request_id, o.status, o.raw_output, o.accepted_attempt,
                tuple(attempts[i]), o.token_ids, o.finish_reason, o.prompt_token_ids_sha256,
            ))
        else:
            finals.append(FinalRecord(cid, "infrastructure_failed", None, None, tuple(attempts[i])))
    return finals
