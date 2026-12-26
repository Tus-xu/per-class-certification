"""Unit tests for per-class label registry loaders."""
from pathlib import Path

from per_class_cert.data.reference import load_doc_reference, load_intent_reference

REGISTRIES = Path(__file__).resolve().parents[2] / "data" / "registries"


def test_load_intent_reference_markdown(tmp_path):
    md = tmp_path / "intent.md"
    md.write_text(
        "### CLINC150\n"
        "| label | raw | kept | Pilot | Target | Reserve | eligible |\n"
        "| --- | --- | --- | --- | --- | --- | --- |\n"
        "| alarm | 100 | 99 | 21 | 31 | 47 | yes |\n"
        "| roll_dice | 100 | 99 | 10 | 40 | 49 | no |\n",
        encoding="utf-8",
    )
    rows = load_intent_reference(md, "CLINC150")
    assert len(rows) == 2
    r = rows["alarm"]
    assert (r.raw, r.single_instances, r.pilot, r.target, r.reserve) == (100, 99, 21, 31, 47)
    assert r.eligible is True
    assert rows["roll_dice"].eligible is False


def test_load_doc_reference_medmentions():
    rows = load_doc_reference(REGISTRIES / "medmentions_labels.tsv", "medmentions_full")
    assert rows["T001"].raw == 582
    assert rows["T001"].single_instances == 582
    assert rows["T001"].pilot == 52
    assert rows["T001"].eligible is True


def test_load_doc_reference_redocred_columns():
    rows = load_doc_reference(REGISTRIES / "redocred_labels.tsv", "redocred")
    assert rows["P1001"].name == "applies to jurisdiction"
    assert rows["P1001"].raw == 1206
