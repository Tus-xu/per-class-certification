"""Flatten finalized validation and diagnostic aggregates for Figure 4."""
from __future__ import annotations

import re

from .release import Release, array, integer, mapping, number, sha256
from .tables import _scalar_columns

TYPE_ID = re.compile(r"(?:[0-4][ab]?|2|passed|continuous|leaf_[0-9]+|no_support|unavailable|unassigned)")
SCORE_FIELDS = ("n_scored", "mae", "direction_agreement")
DIAGNOSTIC_STRATEGIES = ("candidate_priority", "pilot_legal_error", "uniform_random")


def _responses(rows: list[dict], summary: dict, base: dict) -> None:
    predicted = summary.get("predicted_delta")
    observed = summary.get("observed_delta")
    if predicted is None and observed is None:
        return
    pred = array(predicted, "triage predicted response")
    obs = array(observed, "triage observed response")
    if len(pred) != 12 or len(obs) != 12:
        raise ValueError("incomplete finalized triage gain grid")
    for b, p, o in zip(range(1, 13), pred, obs):
        p, o = number(p, "triage expected gain"), number(o, "triage observed gain")
        if abs(p) > 1 + 1e-10 or abs(o) > 1 + 1e-10:
            raise ValueError("triage gain is outside the probability scale")
        rows.append({
            **base, "record_type": "response", "extra_items": b,
            "expected_gain": p, "observed_gain": o,
        })


def _diagnostics(rows: list[dict], diagnostics: dict, base: dict, cohort: set[tuple[str, str]]) -> None:
    state = diagnostics.get("status")
    if state not in ("scored", "target_incomplete", "awaiting_target"):
        raise ValueError("unknown public error investigation state")
    state_row = {**base, "error_investigation_status": state}
    seen: set[tuple[str, str]] = set()
    for panel in array(diagnostics.get("panels"), "triage error investigation panels"):
        panel = mapping(panel, "triage error investigation panel")
        key = (panel.get("dataset_id"), panel.get("model_id"))
        if key not in cohort or key in seen:
            raise ValueError("unknown or duplicate error investigation dataset/model cell")
        seen.add(key)
        options = mapping(panel.get("strategies"), "triage error investigation strategies")
        if set(options) != set(DIAGNOSTIC_STRATEGIES):
            raise ValueError("incomplete error investigation strategy matrix")
        for strategy in DIAGNOSTIC_STRATEGIES:
            row = {
                **state_row,
                "record_type": "error_investigation",
                "strategy": strategy,
                **_scalar_columns("", panel, (
                    "dataset_id", "model_id", "k_eligible", "selection_size",
                    "target_legal_errors", "target_invalid_count",
                )),
                **_scalar_columns("", options[strategy], (
                    "status", "inbound_count", "outbound_count", "inbound_coverage",
                    "outbound_coverage", "pilot_top3_edges", "recurrent_edges", "edge_recurrence",
                )),
            }
            for metric in ("inbound_coverage", "outbound_coverage", "edge_recurrence"):
                value = row[metric]
                if value is not None and not 0 <= number(value, f"diagnostic {metric}") <= 1:
                    raise ValueError(f"diagnostic {metric} is outside the probability scale")
            rows.append(row)
    if state == "scored" and seen != cohort:
        raise ValueError("incomplete scored error investigation matrix")
    if not seen:
        rows.append({**state_row, "record_type": "error_investigation_status"})


def _threshold_rows(rows: list[dict], original: list, base: dict, cohort: set[tuple[str, str]]) -> None:
    for raw in original:
        data = mapping(raw, "triage Word-threshold sensitivity")
        key = (data.get("dataset_id"), data.get("model_id"))
        if key not in cohort or data.get("factor") not in ("kappa", "pi_lower", "pi_upper"):
            raise ValueError("unknown threshold sensitivity cohort or factor")
        n = integer(data.get("n_comparable"), "sensitivity comparable count")
        flipped = integer(data.get("n_flipped"), "sensitivity flipped count")
        if flipped > n:
            raise ValueError("sensitivity flips exceed comparable classes")
        counts = {}
        for field in ("original_class_counts", "class_counts"):
            parsed = {}
            for pair in array(data.get(field), f"sensitivity {field}"):
                type_id, count = array(pair, "sensitivity type count")
                if not isinstance(type_id, str) or TYPE_ID.fullmatch(type_id) is None or type_id in parsed:
                    raise ValueError("unknown or repeated sensitivity type identifier")
                parsed[type_id] = integer(count, "sensitivity type count")
            counts[field] = parsed
        for type_id in sorted(set(counts["original_class_counts"]) | set(counts["class_counts"])):
            rows.append({
                **base, "record_type": "word_threshold_sensitivity", "type_id": type_id,
                **_scalar_columns("", data, (
                    "dataset_id", "model_id", "factor", "threshold", "n_comparable", "n_flipped", "flip_rate",
                )),
                "original_type_count": counts["original_class_counts"].get(type_id, 0),
                "perturbed_type_count": counts["class_counts"].get(type_id, 0),
            })


def triage_rows(release: Release) -> tuple[list[dict], str | None]:
    data = release.triage
    if data is None:
        return [], "Finalized triage was absent from the accepted release."
    if data.get("status") != "candidate_comparison":
        return [], "Triage lacks finalized independent validation."
    from ..eval.triage import STRATEGIES, VALIDATION_FAMILIES

    strategies = mapping(data.get("strategies"), "triage strategies")
    if set(strategies) != set(STRATEGIES):
        raise ValueError("incomplete finalized triage strategy matrix")
    plan_hash = sha256(data.get("plan_sha256"), "triage plan SHA-256")
    release_cells = {(cell["dataset_id"], cell["model_id"]): cell for cell in release.cells}
    validation_cells = {key for key in release_cells if key[0] in VALIDATION_FAMILIES}
    if release.kind == "synthetic":
        validation_cells = set(release_cells)
    rows = []
    base = {
        "release_kind": release.kind,
        "protocol_version": release.protocol.protocol_version,
        "data_revision": release.data_revision,
        "plan_sha256": plan_hash,
        **_scalar_columns("triage_", data, ("status", "training_status", "eta_threshold", "tree_leaf_limit", "tree_n_leaves")),
    }
    for strategy in STRATEGIES:
        summary = mapping(strategies[strategy], f"triage {strategy}")
        base_row = {**base, "strategy": strategy, **_scalar_columns("", summary, SCORE_FIELDS)}
        _responses(rows, summary, base_row)
        for group in array(summary.get("types"), f"triage {strategy} types"):
            group = mapping(group, "triage type")
            type_id = group.get("type_id")
            if not isinstance(type_id, str) or TYPE_ID.fullmatch(type_id) is None:
                raise ValueError("unknown public triage type identifier")
            typed = {
                **base_row, "type_id": type_id,
                **_scalar_columns("", group, (
                    "n_dataset_classes", "n_source_families", "n_scored_source_families",
                    "n_rows", "n_fallback", "status",
                ) + SCORE_FIELDS),
            }
            for key in ("n_dataset_classes", "n_source_families", "n_scored_source_families", "n_rows"):
                integer(typed[key], f"triage {key}")
            rows.append({**typed, "record_type": "type_support"})
            _responses(rows, group, typed)
        panels = array(summary.get("panels"), f"triage {strategy} validation panels")
        seen: set[tuple[str, str]] = set()
        for panel in panels:
            panel = mapping(panel, "triage validation panel")
            key = (panel.get("dataset_id"), panel.get("model_id"))
            if key not in validation_cells or key in seen:
                raise ValueError("unknown or duplicate triage validation dataset/model cell")
            seen.add(key)
            cell = release_cells[key]
            k, k_e = cell["k_full"], cell["k_eligible"]
            if (
                panel.get("status") != "scored" or panel.get("k_full") != k
                or panel.get("k_eligible") != k_e or panel.get("budget") != 6 * k_e
            ):
                raise ValueError("triage validation panel does not match the accepted cell and budget")
            row = {
                **base_row, "record_type": "validation",
                **_scalar_columns("", panel, (
                    "dataset_id", "model_id", "status", "budget", "net_expected",
                    "net_primary", "net_predicted", "k_full", "k_eligible",
                )),
            }
            for metric in ("net_expected", "net_primary", "net_predicted"):
                count = row[metric]
                row[f"{metric}_share_full"] = None if count is None else number(count, metric) / k
                row[f"{metric}_share_evaluable"] = None if count is None else count / k_e
            rows.append(row)
        if seen != validation_cells:
            raise ValueError("incomplete finalized triage validation matrix")
    if not any(
        row["record_type"] == "response" and row["strategy"] == "continuous" and "type_id" not in row
        for row in rows
    ):
        return [], "Finalized triage has no supported continuous-response series."
    diagnostics = data.get("error_investigation")
    if diagnostics is not None:
        _diagnostics(rows, mapping(diagnostics, "triage error investigation"), base, validation_cells)
    threshold_sensitivity = data.get("word_threshold_sensitivity")
    if threshold_sensitivity is not None:
        _threshold_rows(rows, array(threshold_sensitivity, "triage Word-threshold sensitivity"), base, validation_cells)
    return rows, None
