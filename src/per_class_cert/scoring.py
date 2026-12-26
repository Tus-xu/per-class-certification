"""Private scoring (05/08): invalid content is a miss, infrastructure failure is not.

The evaluator owns the gold label.  A parsed label equal to the gold label is a
hit; a parsed different label or an invalid output is a miss.  A request with
no final terminal output because of an infrastructure interruption is
``infrastructure_failed`` and is not counted as a wrong item.
"""
from __future__ import annotations

from dataclasses import dataclass

from .parse import ParseResult


@dataclass(frozen=True)
class ScoreRow:
    status: str  # "hit" | "miss" | "invalid" | "infrastructure_failed"
    hit: bool
    parsed_label: str | None
    invalid_reason: str | None
    form: str | None = None
    stop_reason: str | None = None


def score(parse_result: ParseResult, gold_name: str) -> ScoreRow:
    if parse_result.status == "ok":
        if parse_result.label == gold_name:
            return ScoreRow("hit", True, parse_result.label, None, parse_result.form)
        return ScoreRow("miss", False, parse_result.label, None, parse_result.form)
    return ScoreRow("invalid", False, None, parse_result.reason, parse_result.form)


def infrastructure_failed() -> ScoreRow:
    return ScoreRow("infrastructure_failed", False, None, None)
