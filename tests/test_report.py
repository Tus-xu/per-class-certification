"""CPU-only synthetic fixtures for offline report publication and rendering."""
import csv
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from per_class_cert.report import build_report

CONFIG = Path(__file__).resolve().parents[1] / "configs"
DATA_REVISION = "a" * 64
MODELS_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
ESTIMATORS = ("tier1", "tier2", "tier3", "jeffreys", "no_change")
STRATEGIES = (
    "uniform", "random", "near_line", "low_recall", "near_line_rr",
    "continuous_dp", "continuous_jeffreys",
)


def _json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, sort_keys=True).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _m(n, passed, hits):
    return {
        "n": n, "k_full": 4, "k_eligible": 3, "s_obs": passed,
        "s_over_k": passed / 4, "s_over_k_e": passed / 3, "k_e_over_k": .75,
        "macro_recall": hits / (3 * n), "correct_count": hits, "item_count": 3 * n,
        "invalid_count": 2, "infrastructure_failed": 0, "k_star": 4 if n == 6 else 5,
    }


def _e(m):
    reference = {
        str(n): {"count": count, "share": count / 4, "primary_count": hit}
        for n, count, hit in [(m, 1.25, 1), (2 * m, 1.75, 2)]
    }
    fixed = {}
    repeated = {}
    for name in ESTIMATORS:
        defined = name != "tier2"
        fixed[name] = {
            "status": "ok" if defined else "undefined_beta",
            "by_n": {
                key: {
                    "predicted_count": 1.5 if defined else None,
                    "predicted_share": .375 if defined else None,
                    "error_classes": 1.5 - ref["count"] if defined else None,
                    "error_pp": 25 * (1.5 - ref["count"]) if defined else None,
                    "brier": .2 if defined and name == "tier3" else None,
                    "one_draw_pi": None,
                }
                for key, ref in reference.items()
            },
            "increment": {
                "predicted_count": 0. if defined else None, "reference_count": .5,
                "error_classes": -.5 if defined else None, "error_pp": -12.5 if defined else None,
                "direction_agreement": False if defined else None,
            },
        }
        measures = {
            "bias": .2 if defined else None, "mae": .3 if defined else None,
            "rmse": .4 if defined else None, "undefined": 0 if defined else 2,
            "coverage": .5 if defined and name != "no_change" else None,
            "mean_width": 2. if defined and name != "no_change" else None,
            "brier": .2 if defined and name == "tier3" else None,
            "pilot_stability": [1., 2.] if defined else None,
        }
        repeated[name] = {
            "status": "ok" if defined else "undefined_beta",
            "by_n": {key: dict(measures) for key in reference},
            "increment": {
                "bias": -.5 if defined else None, "mae": .5 if defined else None,
                "rmse": .5 if defined else None, "direction_agreement": 0. if defined else None,
                "undefined": 0 if defined else 2,
            },
        }
    return {
        "pilot_n": m, "target_ns": [m, 2*m], "reference": reference,
        "fixed": fixed, "repeated": repeated, "repeated_pilot": 2,
    }


def _d(m, grid):
    def plan(strategy, extra):
        fixed = {"S_base": 1, "S_final": 2, "new": 1, "lost": 0, "net": 1}
        if extra == 0:
            fixed.update(S_final=1, new=0, net=0)
        return {
            "strategy": strategy, "cost_mode": "exact_cost", "budget_cap": extra,
            "actual_extra_cost": extra, "pilot_cost": 3 * m, "base_cost": 3 * m,
            "total_cost": 6 * m + extra,
            "is_formal_list": m == 12 and extra == 18 and strategy == "continuous_dp",
            "predicted": {"S_base": 1.1, "S_final": 1.1 + fixed["net"], "net": fixed["net"]},
            "fixed": fixed, "finite": {"S_base": 1.0, "S_final": float(fixed["S_final"]), "net": fixed["net"]},
            "replay": {},
            "paired_vs_uniform": {"fixed": 0, "finite": 0., "replay": {"mean": 0.}},
        }
    return {
        "main_budget": 18 if m == 12 else 9,
        "plans": [plan(strategy, 3 * extra) for extra in grid for strategy in STRATEGIES],
        "inverse": [
            {
                "denominator": key, "target_fraction": fraction,
                "state": "predicted_unreachable", "budget": None,
                "uniform_budget": None, "fixed": None, "replay_success_rate": None,
            }
            for key, target in [("K_full", (.25, .50, .75)), ("K_eligible", (.50, .75, .90))]
            for fraction in target
        ],
        "replan": {},
    }


def _cell():
    return {
        "schema_version": 1,
        "status": "complete",
        "dataset_id": "CLINC150", "model_id": "Model01", "view": "within_source",
        "protocol_version": "tacl-r1.1", "data_revision": DATA_REVISION,
        "model_revision": MODELS_REVISION, "k_full": 4, "k_eligible": 3,
        "commitment_sha256": "b" * 64, "dataset_lock_hash": "c" * 64,
        "capacities": {
            role: {"distinct_group_slots": 4 * n, "inventory": 3 * n}
            for role, n in [("pilot", 12), ("target", 24), ("reserve", 24)]
        },
        "M01": {
            "low6": _m(6, 1, 9), "primary12": _m(12, 2, 22),
            "compare_6_12": {"new": 1, "lost": 0, "net": 1},
        },
        "E01": {"primary12": _e(12), "low6": _e(6)},
        "D01": {"primary12": _d(12, (0, 3, 6, 9, 12)), "low6": _d(6, range(7))},
    }


def _release(root, cell=None, kind="synthetic", triage=None):
    path = "cells/Model01/CLINC150.json"
    manifest = {
        "schema": "tacl4.paper-release.v1", "kind": kind,
        "protocol_version": "tacl-r1.1", "data_revision": DATA_REVISION,
        "cells": [{
            "dataset_id": "CLINC150", "model_id": "Model01", "path": path,
            "sha256": _json(root / path, _cell() if cell is None else cell),
            "status": "accepted",
        }],
        "triage": None if triage is None else {
            "path": "triage.json", "sha256": _json(root / "triage.json", triage),
        },
    }
    _json(root / "release_manifest.json", manifest)
    return manifest


def _rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_synthetic_release_retains_denominators_failures_and_vector_sources(tmp_path):
    pytest.importorskip("matplotlib")
    release = tmp_path / "release"
    output = tmp_path / "report"
    _release(release)
    report = build_report(release, output, config_dir=CONFIG, synthetic=True)

    assert report["kind"] == "synthetic"
    assert report["figures"]["figure4"]["status"] == "omitted"
    assert "triage" in report["figures"]["figure4"]["reason"].casefold()
    assert not (output / "figure4.svg").exists()
    assert json.loads((output / "report_manifest.json").read_text("utf-8")) == report
    for i in range(1, 4):
        svg = output / f"figure{i}.svg"
        ET.parse(svg)
        assert "SYNTHETIC FIXTURE" in svg.read_text("utf-8")
        assert (output / f"figure{i}.pdf").read_bytes().startswith(b"%PDF-")
    assert len(_rows(output / "table1.csv")) == 1
    measurement = _rows(output / "table2.csv")
    assert len(measurement) == 2
    row = next(row for row in measurement if row["design"] == "primary12")
    assert (row["s_obs"], row["k_full"], row["k_eligible"]) == ("2", "4", "3")
    assert float(row["s_over_k"]) == .5
    assert float(row["s_over_k_e"]) == pytest.approx(2 / 3)
    assert row["invalid_count"] == "2"
    assert row["release_kind"] == "synthetic"
    assert len(_rows(output / "table3.csv")) == 30
    undefined = next(
        row for row in _rows(output / "table3.csv")
        if row["estimator"] == "tier2" and row["metric"] == "level"
    )
    assert undefined["fixed_status"] == "undefined_beta"
    assert undefined["fixed_predicted_count"] == ""
    decisions = _rows(output / "table4.csv")
    assert any(row["inverse_state"] == "predicted_unreachable" for row in decisions)


def test_formal_report_refuses_synthetic_and_partial_releases(tmp_path):
    release = tmp_path / "release"
    output = tmp_path / "report"
    _release(release)
    with pytest.raises(ValueError, match="synthetic"):
        build_report(release, output, config_dir=CONFIG)
    _release(release, kind="formal")
    with pytest.raises(ValueError, match="matrix"):
        build_report(release, output, config_dir=CONFIG)
    assert not output.exists()


def test_release_digest_and_matrix_rows_checked_before_rendering(tmp_path):
    release = tmp_path / "release"
    output = tmp_path / "report"
    unchecked = _release(release)
    path = release / unchecked["cells"][0]["path"]
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        build_report(release, output, config_dir=CONFIG, synthetic=True)
    cell = _cell()
    cell["D01"]["primary12"]["plans"].pop()
    _release(release, cell)
    with pytest.raises(ValueError, match="D01.*matrix"):
        build_report(release, output, config_dir=CONFIG, synthetic=True)
    assert not output.exists()


def test_missing_release_cannot_read_unlisted_paths(tmp_path):
    release = tmp_path / "release"
    output = tmp_path / "report"
    manifest = _release(release)
    manifest["cells"][0]["path"] = "../outside.json"
    manifest["cells"][0]["sha256"] = _json(tmp_path / "outside.json", _cell())
    _json(release / "release_manifest.json", manifest)
    with pytest.raises(ValueError, match="release path"):
        build_report(release, output, config_dir=CONFIG, synthetic=True)
    assert not output.exists()



def test_finalized_synthetic_triage_plots_only_approved_aggregates(tmp_path):
    pytest.importorskip("matplotlib")
    release = tmp_path / "release"
    output = tmp_path / "report"
    summary = {
        "n_scored": 3,
        "mae": .02,
        "direction_agreement": 1.,
        "predicted_delta": [.01 * n for n in range(12)],
        "observed_delta": [.011 * n for n in range(12)],
        "types": [{
            "type_id": "2a",
            "n_dataset_classes": 3,
            "n_source_families": 1,
            "n_scored_source_families": 1,
            "n_rows": 3,
            "n_fallback": 0,
            "status": "descriptive_only",
        }],
        "panels": [{
            "dataset_id": "CLINC150", "model_id": "Model01", "status": "scored",
            "k_full": 4, "k_eligible": 3, "budget": 18,
            "net_expected": .2, "net_predicted": .18, "net_primary": 0,
        }],
    }
    _release(release, triage={
        "status": "candidate_comparison",
        "training_status": "ok",
        "plan_sha256": "d" * 64,
        "eta_threshold": .005,
        "tree_leaf_limit": 2,
        "tree_n_leaves": 2,
        "strategies": {key: summary for key in ("word_kappa", "eta_sensitivity", "rule_tree", "continuous")},
        "private_payload": "synthetic_private_should_never_publish",
        "word_threshold_sensitivity": [{
            "dataset_id": "CLINC150", "model_id": "Model01", "factor": "kappa", "threshold": .4,
            "original_class_counts": [["2a", 3]], "class_counts": [["2a", 2], ["2b", 1]],
            "n_comparable": 3, "n_flipped": 1, "flip_rate": 1 / 3,
        }],
        "error_investigation": {
            "status": "scored",
            "panels": [{
                "dataset_id": "CLINC150", "model_id": "Model01",
                "status": "scored", "k_eligible": 3, "selection_size": 3,
                "target_legal_errors": 5, "target_invalid_count": 2,
                "strategies": {
                    name: {
                        "status": "scored", "inbound_count": 2, "outbound_count": 1,
                        "inbound_coverage": .4, "outbound_coverage": .2,
                        "pilot_top3_edges": 2, "recurrent_edges": 1, "edge_recurrence": .5,
                    }
                    for name in ("candidate_priority", "pilot_legal_error", "uniform_random")
                },
            }],
        },
    })
    report = build_report(release / "release_manifest.json", output, config_dir=CONFIG, synthetic=True)
    assert report["figures"]["figure4"]["status"] == "generated"
    assert report["figures"]["figure4"]["diagnostics_status"] == "scored"
    svg = output / "figure4.svg"
    ET.parse(svg)
    assert "SYNTHETIC FIXTURE" in svg.read_text("utf-8")
    assert (output / "figure4.pdf").read_bytes().startswith(b"%PDF-")
    source = output / "figure4_source.csv"
    assert "synthetic_private_should_never_publish" not in source.read_text("utf-8")
    data = _rows(source)
    assert any(row["record_type"] == "response" and row["strategy"] == "continuous" for row in data)
    assert any(row["status"] == "descriptive_only" for row in data)
    diagnostic = next(row for row in data if row["record_type"] == "error_investigation")
    assert diagnostic["inbound_count"] == "2"
    assert diagnostic["target_invalid_count"] == "2"
    assert diagnostic["edge_recurrence"] == "0.5"
    sensitivity = next(
        row for row in data
        if row["record_type"] == "word_threshold_sensitivity" and row["type_id"] == "2b"
    )
    assert (sensitivity["original_type_count"], sensitivity["perturbed_type_count"]) == ("0", "1")
