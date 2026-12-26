import json

import pytest

from per_class_cert.parse import parse_label
from per_class_cert.prompts import (
    SELECT_INSTRUCTION,
    TASK_INSTRUCTIONS,
    build_request,
    render_prompt,
)
from per_class_cert.scoring import infrastructure_failed, score


LABELS = [("2", "beta"), ("10", "alpha"), ("a", "gamma")]


def test_candidate_order_and_lines():
    p = render_prompt("intent", "hello", None, LABELS)
    lines = p.split("\n")
    assert lines[0] == TASK_INSTRUCTIONS["intent"]
    assert lines[1] == SELECT_INSTRUCTION
    obj = json.loads(lines[2])
    assert list(obj.keys()) == ["candidates", "text", "target"]
    assert obj["candidates"] == ["alpha", "beta", "gamma"]  # label_id UTF-8 order
    assert obj["target"] is None
    assert "\n" not in lines[2]


def test_entity_target_order():
    t = {"surface": "Aspirin", "end": 7, "start": 0}
    p = render_prompt("entity", "Aspirin works", t, [("T", "Drug")])
    obj = json.loads(p.split("\n")[2])
    assert list(obj["target"].keys()) == ["start", "end", "surface"]
    assert obj["target"] == {"start": 0, "end": 7, "surface": "Aspirin"}


def test_relation_target_sorted():
    t = {
        "head": [{"start": 5, "end": 6, "surface": "b"}, {"start": 1, "end": 2, "surface": "a"}],
        "tail": [{"start": 9, "end": 10, "surface": "c"}],
    }
    p = render_prompt("relation", "abcdefghij", t, [("P", "rel")])
    obj = json.loads(p.split("\n")[2])
    assert [m["start"] for m in obj["target"]["head"]] == [1, 5]


def test_compact_json_no_ascii_escape():
    p = render_prompt("intent", "café", None, [("x", "café")])
    assert "café" in p
    assert "\\u" not in p


def test_semantic_and_rendered_hash_stable():
    r1 = build_request("intent", "x", None, LABELS, model_id="M", model_lock_hash="L",
                       generation_lock_hash="G")
    r2 = build_request("intent", "x", None, LABELS, model_id="M", model_lock_hash="L",
                       generation_lock_hash="G")
    assert r1 == r2
    assert len(r1.content_request_id) == 64


@pytest.mark.parametrize("raw", [
    '{"label": "alpha"}',
    '  \n {"label": "alpha"} \t ',
])
def test_parse_valid(raw):
    r = parse_label(raw, {"alpha", "beta"})
    assert r.status == "ok" and r.label == "alpha"


@pytest.mark.parametrize("raw", [
    "",
    "```json\n{\"label\": \"alpha\"}\n```",
    '{"label": "alpha" } extra',
    '{"label": "alpha", "label": "beta"}',
    '{"label": "alpha", "x": 1}',
    '{"label": 3}',
    '["alpha"]',
    '{"label": "unknown"}',
    '{"label": NaN}',
])
def test_parse_invalid(raw):
    r = parse_label(raw, {"alpha", "beta"})
    assert r.status == "invalid" and r.label is None and r.reason


def test_scoring():
    assert score(parse_label('{"label":"alpha"}', {"alpha"}), "alpha").status == "hit"
    assert score(parse_label('{"label":"beta"}', {"alpha", "beta"}), "alpha").status == "miss"
    assert score(parse_label("nope", {"alpha"}), "alpha").status == "invalid"
    assert infrastructure_failed().status == "infrastructure_failed"
