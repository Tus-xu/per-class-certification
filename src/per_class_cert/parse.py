"""Strict single-key JSON and single-fence Markdown JSON parsing.

Accepted: one JSON object with exactly the key ``label`` whose value is a
string that byte-exactly matches one registered canonical name, optionally
surrounded by JSON whitespace.  Everything else is invalid: code fences,
extra text, multiple objects, duplicate keys, extra keys, unknown labels,
non-string values, arrays/numbers/booleans.
"""
from __future__ import annotations

import json
from dataclasses import dataclass


class DuplicateKeyError(ValueError):
    pass


def _pairs_hook(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise DuplicateKeyError(key)
        seen[key] = value
    return seen


def _reject_constant(value):
    raise ValueError(f"non-finite JSON constant {value}")


@dataclass(frozen=True)
class ParseResult:
    status: str  # "ok" | "invalid"
    label: str | None
    reason: str | None
    raw: str
    form: str | None = None  # "plain_valid" | "fenced_valid" for the r1.2 main parser


def parse_label(raw: str, canonical_names: set[str] | frozenset[str]) -> ParseResult:
    if not isinstance(raw, str):
        return ParseResult("invalid", None, "non_string_input", str(raw))
    stripped = raw.strip()
    if not stripped:
        return ParseResult("invalid", None, "empty", raw)
    try:
        obj = json.loads(
            stripped,
            object_pairs_hook=_pairs_hook,
            parse_constant=_reject_constant,
        )
    except DuplicateKeyError:
        return ParseResult("invalid", None, "duplicate_key", raw)
    except (json.JSONDecodeError, ValueError):
        return ParseResult("invalid", None, "not_single_json_object", raw)
    if not isinstance(obj, dict):
        return ParseResult("invalid", None, "not_object", raw)
    if set(obj.keys()) != {"label"}:
        return ParseResult("invalid", None, "wrong_keys", raw)
    value = obj["label"]
    if not isinstance(value, str):
        return ParseResult("invalid", None, "label_not_string", raw)
    if value not in canonical_names:
        return ParseResult("invalid", None, "unknown_label", raw)
    return ParseResult("ok", value, None, raw)


def _parse_inner(text: str, canonical_names: set[str] | frozenset[str]) -> ParseResult:
    if not text.strip():
        return ParseResult("invalid", None, "empty", text)
    try:
        obj = json.loads(
            text.strip(), object_pairs_hook=_pairs_hook, parse_constant=_reject_constant,
        )
    except DuplicateKeyError:
        return ParseResult("invalid", None, "duplicate_key", text)
    except (json.JSONDecodeError, ValueError):
        return ParseResult("invalid", None, "not_single_json_object", text)
    if not isinstance(obj, dict):
        return ParseResult("invalid", None, "not_object", text)
    if set(obj.keys()) != {"label"}:
        return ParseResult("invalid", None, "wrong_keys", text)
    value = obj["label"]
    if not isinstance(value, str):
        return ParseResult("invalid", None, "label_not_string", text)
    if value not in canonical_names:
        return ParseResult("invalid", None, "unknown_label", text)
    return ParseResult("ok", value, None, text)


def parse_label_accept_fence(raw: str, canonical_names: set[str] | frozenset[str]) -> ParseResult:
    """r1.2 main parser: bare object or exactly one complete Markdown fence.

    The fence must be the whole output after trimming; its first line is
    ``` or ```json, its last line is ```, and the body contains at least one
    line and no fence line.  CRLF is normalised only for boundary detection.
    """
    if not isinstance(raw, str):
        return ParseResult("invalid", None, "non_string_input", str(raw))
    stripped = raw.strip().replace("\r\n", "\n").replace("\r", "\n")
    if not stripped:
        return ParseResult("invalid", None, "empty", raw)
    lines = stripped.split("\n")
    if len(lines) >= 2 and lines[0].strip() in ("```", "```json") and lines[-1].strip() == "```":
        if len(lines) < 3 or any(line.strip() in ("```", "```json") for line in lines[1:-1]):
            return ParseResult("invalid", None, "malformed_fence", raw)
        inner = "\n".join(lines[1:-1])
        parsed = _parse_inner(inner, canonical_names)
        if parsed.status == "ok":
            return ParseResult("ok", parsed.label, None, raw, "fenced_valid")
        return ParseResult("invalid", None, "fenced_" + (parsed.reason or "invalid"), raw)
    parsed = _parse_inner(stripped, canonical_names)
    if parsed.status == "ok":
        return ParseResult("ok", parsed.label, None, raw, "plain_valid")
    return parsed
