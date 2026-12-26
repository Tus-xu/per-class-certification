"""Paper CSV rows derived from the released, aggregate-only panel records."""
from __future__ import annotations

import csv
import math
from itertools import combinations
from pathlib import Path
from statistics import mean

from ..eval.d01 import STRATEGIES
from .release import Release, array, integer, mapping, number

ESTIMATORS = ("tier1", "tier2", "tier3", "jeffreys", "no_change")
DESIGNS = ("primary12", "low6")
ROLE_NAMES = ("pilot", "target", "reserve")
DATASET_SETUP = {
    "CLINC150": ("Utterance intent", "Near-duplicate proxy with no worker identifiers"),
    "BANKING77": ("Banking request intent", "Near-duplicate proxy with no worker identifiers"),
    "MASSIVE_enUS": ("English utterance intent", "Connected component of worker and near-duplicate links"),
    "medmentions_full": ("Semantic type of a given entity mention", "PubMed document (PMID)"),
    "redocred": ("Directed relation for a given entity pair", "Exact document title"),
    "maven": ("Event type of a given trigger", "Official document identifier"),
}
MODEL_LICENSES = {
    "Model01": "Apache-2.0",
    "Model02": "Apache-2.0",
    "Model03": "GLM-4 custom terms",
    "Model04": "Apache-2.0",
}
REPLAY_FIELDS = (
    "n", "mean", "sd", "q025", "q975", "mc_se", "degenerate", "method",
)
REPEATED_FIELDS = (
    "n", "undefined", "undefined_fraction", "bias", "mae", "rmse",
    "direction_agreement", "coverage", "mean_width", "coverage_n", "degenerate_intervals", "brier",
)


def write_csv(path: Path, rows: list[dict]) -> None:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _scalar_columns(prefix: str, source: object, keys: tuple[str, ...]) -> dict:
    """Copy only explicitly allowed aggregate fields and only scalar values."""
    if source is None:
        source = {}
    data = mapping(source, prefix)
    result = {}
    for key in keys:
        value = data.get(key)
        if isinstance(value, (float, int)) and not isinstance(value, bool):
            number(value, f"{prefix}{key}")
        elif value is not None and not isinstance(value, (bool, str)):
            raise ValueError(f"{prefix}{key} must be an aggregate scalar")
        result[f"{prefix}{key}"] = value
    return result


def _interval_columns(prefix: str, value: object) -> dict:
    if value is None:
        return {f"{prefix}low": None, f"{prefix}high": None}
    if isinstance(value, dict):
        return _scalar_columns(
            prefix, value, ("low", "high", "low_share", "high_share", "width", "covered", "degenerate", "method"),
        )
    lo, hi = array(value, prefix)
    return {f"{prefix}low": number(lo, prefix), f"{prefix}high": number(hi, prefix)}


def _common(cell: dict, release: Release) -> dict:
    return {
        "release_kind": release.kind,
        "protocol_version": release.protocol.protocol_version,
        "data_revision": release.data_revision,
        "dataset_id": cell["dataset_id"],
        "dataset_lock_hash": cell.get("dataset_lock_hash"),
        "model_id": cell["model_id"],
        "model_revision": release.models[cell["model_id"]]["revision"],
        "view": cell["view"],
        "k_full": cell["k_full"],
        "k_eligible": cell["k_eligible"],
        "structural_cap_full_share": cell["k_eligible"] / cell["k_full"],
        "cell_status": cell["status"],
        "commitment_sha256": cell["commitment_sha256"],
    }


def _setup(cell: dict, release: Release) -> dict:
    dataset, model = cell["dataset_id"], cell["model_id"]
    condition, group_quality = DATASET_SETUP[dataset]
    data = release.datasets[dataset]
    source = data["source"]
    k_e = cell["k_eligible"]
    capacities = mapping(cell.get("capacities"), "released role capacities")
    row = {
        **_common(cell, release),
        "source_dataset": source.get("repo", source.get("uri")),
        "source_split": data["source_split"],
        "source_revision": source.get("commit"),
        "data_license": source["license"],
        "task": data["task"],
        "task_condition": condition,
        "group_quality": group_quality,
        "capacity_group_units": "within-label distinct group slots summed across full K",
        "inventory_units": "capped representatives across evaluable K_e",
        "model_repository": release.models[model]["repo"],
        "precision": release.models[model]["precision"],
        "model_license": MODEL_LICENSES[model],
        "model_thinking": release.models[model]["thinking"],
        "tensor_parallel_size": release.engine["tensor_parallel_size"],
        "tau": release.protocol.tau,
        "one_sided_alpha_per_formal_list_class": release.protocol.per_class_alpha(cell["k_full"]),
        "two_list_family_alpha": release.protocol.family_alpha,
        "cost_unit": "gold_instance",
    }
    for role in ROLE_NAMES:
        role_capacity = mapping(capacities.get(role), f"{role} capacity")
        group_slots = integer(role_capacity.get("distinct_group_slots"), f"{role} distinct_group_slots")
        inventory = integer(role_capacity.get("inventory"), f"{role} inventory")
        lower = release.protocol.min_distinct_groups[role]
        upper = release.protocol.max_inference_inventory[role]
        if not lower * k_e <= inventory <= min(group_slots, upper * k_e):
            raise ValueError(f"{dataset} has inconsistent {role} capacity")
        row.update({
            f"{role}_group_slots": group_slots,
            f"{role}_capped_inventory": inventory,
            f"{role}_minimum_groups_per_class": lower,
            f"{role}_inventory_cap_per_class": upper,
        })
    if release.kind == "formal" and sum(
        row[f"{role}_capped_inventory"] for role in ROLE_NAMES
    ) != data["inventory_total"]:
        raise ValueError(f"{dataset} inventory total differs from the frozen design")
    return row


def _measurement(cell: dict, release: Release) -> list[dict]:
    common = _common(cell, release)
    k, k_e = cell["k_full"], cell["k_eligible"]
    measurement = cell["M01"]
    change = mapping(measurement.get("compare_6_12"), "M01 six-to-twelve response")
    new, lost = (integer(change.get(key), f"M01 {key}") for key in ("new", "lost"))
    net = number(change.get("net"), "M01 net")
    if net != new - lost:
        raise ValueError("M01 six-to-twelve response must satisfy net = new - lost")
    result = []
    for design, n in zip(DESIGNS, (release.protocol.pilot_n, release.protocol.pilot_secondary_n)):
        panel = mapping(measurement.get(design), f"M01 {design}")
        counts = {
            key: integer(panel.get(key), f"M01 {design} {key}")
            for key in ("correct_count", "item_count", "s_obs", "invalid_count", "infrastructure_failed", "k_star")
        }
        s = counts["s_obs"]
        if (
            panel.get("n") != n or panel.get("k_full") != k or panel.get("k_eligible") != k_e
            or counts["item_count"] != n * k_e or counts["correct_count"] + counts["invalid_count"] > n * k_e
            or s > k_e or counts["infrastructure_failed"]
            or not 1 <= counts["k_star"] <= n + 1
        ):
            raise ValueError(f"inconsistent M01 counts for {design}")
        for field, expected in (
            ("s_over_k", s / k), ("s_over_k_e", s / k_e), ("k_e_over_k", k_e / k),
            ("macro_recall", counts["correct_count"] / counts["item_count"]),
        ):
            if not math.isclose(number(panel.get(field), f"M01 {field}"), expected, abs_tol=1e-12):
                raise ValueError(f"M01 {field} is inconsistent with counts")
        result.append({
            **common,
            "design": design,
            "is_formal_list": design == "primary12",
            "list_role": "pilot",
            "replicate": release.protocol.primary_index,
            "m_per_evaluable_class": n,
            **counts,
            "unevaluable_class_count": k - k_e,
            "macro_recall_evaluable": panel["macro_recall"],
            "s_over_k": s / k,
            "s_over_k_e": s / k_e,
            "new_6_to_12": new,
            "lost_6_to_12": lost,
            "net_6_to_12": net,
        })
    if result[0]["s_obs"] - result[1]["s_obs"] != net:
        raise ValueError("M01 six-to-twelve coverage counts do not match net movement")
    return result


def _estimation_row(
    base: dict,
    fixed: dict,
    repeated: dict,
    ref_count: float,
) -> dict:
    k, k_e = base["k_full"], base["k_eligible"]
    prediction = fixed.get("predicted_count")
    if prediction is not None:
        number(prediction, "E01 forecast")
    e = fixed.get("error_classes")
    if prediction is None:
        if e is not None:
            raise ValueError("E01 undefined prediction has a recorded error")
    elif not math.isclose(number(e, "E01 error"), prediction - ref_count, abs_tol=1e-10):
        raise ValueError("E01 error does not match forecast minus finite reference")
    row = {
        **base,
        "conditional_reference_count": ref_count,
        "conditional_reference_share_full": ref_count / k,
        "conditional_reference_share_evaluable": ref_count / k_e,
        "fixed_predicted_share_full": None if prediction is None else prediction / k,
        "fixed_predicted_share_evaluable": None if prediction is None else prediction / k_e,
        **_scalar_columns("fixed_", fixed, (
            "predicted_count", "error_classes", "error_pp", "brier", "direction_agreement",
            "predicted_direction", "reference_direction",
        )),
        **_scalar_columns("repeated_", repeated, REPEATED_FIELDS),
        **_interval_columns("fixed_working_pi_", fixed.get("one_draw_pi")),
        **_interval_columns("conditional_pilot_stability_", repeated.get("pilot_stability")),
    }
    for key in ("bias", "mae", "rmse"):
        value = row[f"repeated_{key}"]
        row[f"repeated_{key}_pp"] = None if value is None else 100 * value / k
    undefined = repeated.get("undefined")
    n_defined = repeated.get("n")
    if n_defined is None and base["repeated_pilot_draws"] is not None and undefined is not None:
        n_defined = base["repeated_pilot_draws"] - undefined
    if n_defined is not None and undefined is not None:
        if integer(n_defined, "E01 defined Pilot repetitions") + integer(undefined, "E01 undefined Pilot repetitions") != base["repeated_pilot_draws"]:
            raise ValueError("E01 repeated Pilot total differs from the signed design")
        row["repeated_defined_fraction"] = n_defined / (n_defined + undefined)
    else:
        row["repeated_defined_fraction"] = None
    width = row["repeated_mean_width"]
    row["repeated_mean_width_pp_full"] = None if width is None else 100 * width / k
    row["repeated_mean_width_pp_evaluable"] = None if width is None else 100 * width / k_e
    return row


def _check_replay(value: object, n: int, label: str) -> None:
    replay = mapping(value, label)
    if replay.get("n") != n or replay.get("method") != "conditional_replay_quantile":
        raise ValueError(f"{label} does not use the frozen conditional replay design")
    for field in ("mean", "sd", "q025", "q975", "mc_se"):
        number(replay.get(field), f"{label} {field}")


def _reference_columns(reference: dict) -> dict:
    return {
        "target_primary_count": reference.get("primary_count"),
        "target_reference_phase": reference.get("phase"),
        "target_full_take_classes": reference.get("full_take_classes"),
        **_scalar_columns("reference_replay_", reference.get("replay"), REPLAY_FIELDS),
        **_scalar_columns("reference_mc_", reference.get("mc_check"), ("status", "absolute_discrepancy", "tolerance")),
    }


def _paired_predictor_rows(analysis: dict, common: dict, targets: tuple[int, ...]) -> list[dict]:
    pairs = tuple(combinations(ESTIMATORS, 2))
    if set(analysis) != {f"{left}__{right}" for left, right in pairs}:
        raise ValueError("E01 incomplete common-defined estimator-pair matrix")
    rows = []
    for left, right in pairs:
        record = mapping(analysis[f"{left}__{right}"], "E01 repeated estimator pair")
        if (record.get("left"), record.get("right")) != (left, right):
            raise ValueError("E01 repeated estimator pair identity mismatch")
        levels = mapping(record.get("by_n"), "E01 repeated pair target levels")
        if set(levels) != {str(n) for n in targets}:
            raise ValueError("E01 incomplete repeated pair target levels")
        base = {
            **common,
            "estimator": left,
            "comparison_estimator": right,
            "common_defined_draws": integer(record.get("n"), "E01 common-defined repeats"),
            "common_undefined_draws": integer(record.get("undefined"), "E01 common-undefined repeats"),
        }
        if base["common_defined_draws"] + base["common_undefined_draws"] != common["repeated_pilot_draws"]:
            raise ValueError("E01 repeated pair total differs from the frozen design")
        parts = [(n, None, levels[str(n)]) for n in targets]
        parts.append((targets[-1], targets[0], record.get("increment")))
        for n, from_n, values in parts:
            values = mapping(values, "E01 repeated pair outcomes")
            rows.append({
                **base,
                "metric": "comparison_increment" if from_n is not None else "comparison_level",
                "target_n": n,
                "target_n_from": from_n,
                **_scalar_columns("common_left_", values.get("left"), ("bias", "mae", "rmse", "bias_pp", "mae_pp", "rmse_pp")),
                **_scalar_columns("common_right_", values.get("right"), ("bias", "mae", "rmse", "bias_pp", "mae_pp", "rmse_pp")),
                **_scalar_columns("common_", values, ("bias_difference", "mae_difference", "rmse_difference")),
            })
    return rows


def _estimation(cell: dict, release: Release) -> list[dict]:
    result = []
    k_e = cell["k_eligible"]
    repeated_pilot = cell.get("settings", {}).get("repeated_pilot")
    for design, targets in zip(DESIGNS, (release.protocol.target_ns, release.protocol.low_resource["target"])):
        experiment = mapping(cell["E01"].get(design), f"E01 {design}")
        m, n = targets
        if experiment.get("pilot_n") != m or experiment.get("target_ns") != list(targets):
            raise ValueError(f"E01 target matrix mismatch for {design}")
        reference = mapping(experiment.get("reference"), f"E01 {design} references")
        fixed = mapping(experiment.get("fixed"), f"E01 {design} fixed estimators")
        repeated = mapping(experiment.get("repeated"), f"E01 {design} repeated estimators")
        target_keys = {str(target) for target in targets}
        if set(fixed) != set(ESTIMATORS) or set(repeated) != set(ESTIMATORS) or set(reference) != target_keys:
            raise ValueError(f"E01 incomplete estimator matrix for {design}")
        repetition_count = repeated_pilot if repeated_pilot is not None else experiment.get("repeated_pilot")
        reference_counts = {}
        for key in target_keys:
            rec = mapping(reference[key], f"E01 {design}/{key} reference")
            count = number(rec.get("count"), "E01 finite reference count")
            primary_count = integer(rec.get("primary_count"), "E01 observed Target count")
            if not 0 <= count <= k_e + 1e-10 or primary_count > k_e:
                raise ValueError("E01 reference exceeds the evaluable panel")
            if release.kind == "formal":
                _check_replay(rec.get("replay"), cell["settings"]["paired_repeats"], "E01 Target reference replay")
            reference_counts[key] = count
        for method in ESTIMATORS:
            fixed_method = mapping(fixed[method], f"E01 {design}/{method} fixed")
            repeat_method = mapping(repeated[method], f"E01 {design}/{method} repeated")
            fixed_status = fixed_method.get("status")
            acceptable = ("ok", "undefined_beta") if method == "tier2" else ("ok",)
            if fixed_status not in acceptable:
                raise ValueError(f"E01 incomplete forecast status for {design}/{method}")
            fixed_by_n = mapping(fixed_method.get("by_n"), "E01 fixed target levels")
            repeat_by_n = mapping(repeat_method.get("by_n"), "E01 repeated target levels")
            if set(fixed_by_n) != target_keys or set(repeat_by_n) != target_keys:
                raise ValueError(f"E01 incomplete target level matrix for {design}/{method}")
            base = {
                **_common(cell, release),
                "design": design,
                "pilot_n": m,
                "estimator": method,
                "fixed_status": fixed_method.get("status"),
                "repeated_status": repeat_method.get("status"),
                "repeated_pilot_draws": repetition_count,
                "repeated_beta_fit_rate": repeat_method.get("fit_rate"),
                **_scalar_columns("fixed_beta_fit_", fixed_method.get("fit"), ("reason", "theta", "v_obs", "noise", "v", "phi", "a", "b")),
            }
            for target in targets:
                key = str(target)
                row = _estimation_row(
                    {**base, "metric": "level", "target_n": target, "target_n_from": None},
                    mapping(fixed_by_n[key], "E01 fixed level"),
                    mapping(repeat_by_n[key], "E01 repeated level"),
                    reference_counts[key],
                )
                expected = row["fixed_predicted_count"]
                if (expected is None) != (fixed_status == "undefined_beta"):
                    raise ValueError(f"E01 missing or inconsistent forecast for {design}/{method}/{key}")
                if expected is not None and not -1e-10 <= expected <= k_e + 1e-10:
                    raise ValueError(f"E01 forecast exceeds the evaluable panel for {design}/{method}/{key}")
                row.update(_reference_columns(reference[key]))
                result.append(row)
            increment = _estimation_row(
                {**base, "metric": "increment", "target_n": n, "target_n_from": m},
                mapping(fixed_method.get("increment"), "E01 fixed increment"),
                mapping(repeat_method.get("increment"), "E01 repeated increment"),
                reference_counts[str(n)] - reference_counts[str(m)],
            )
            ref = mapping(experiment.get("increment_reference", {}), "E01 increment reference")
            if release.kind == "formal":
                _check_replay(ref.get("replay"), cell["settings"]["paired_repeats"], "E01 Target increment reference replay")
            increment.update(_reference_columns(ref))
            result.append(increment)
        pairwise = experiment.get("repeated_comparisons")
        if pairwise is not None or release.kind == "formal":
            result.extend(_paired_predictor_rows(
                mapping(pairwise, "E01 common-defined comparisons"),
                {**_common(cell, release), "design": design, "pilot_n": m, "repeated_pilot_draws": repetition_count},
                targets,
            ))
    return result


def _coverage_columns(prefix: str, data: object, k: int, k_e: int) -> dict:
    row = _scalar_columns(prefix, data, ("S_base", "S_final", "new", "lost", "net"))
    for key in ("S_base", "S_final", "net"):
        value = row[f"{prefix}{key}"]
        row[f"{prefix}{key}_share_full"] = None if value is None else value / k
        row[f"{prefix}{key}_share_evaluable"] = None if value is None else value / k_e
    return row


def _assert_coverage(data: dict, k_e: int, title: str, *, observed: bool) -> None:
    parse = integer if observed else number
    base = parse(data.get("S_base"), f"{title} S_base")
    final = parse(data.get("S_final"), f"{title} S_final")
    net = number(data.get("net"), f"{title} net")
    if (
        not -1e-10 <= base <= k_e + 1e-10 or not -1e-10 <= final <= k_e + 1e-10
        or not math.isclose(net, final - base, abs_tol=1e-10)
    ):
        raise ValueError(f"inconsistent D01 coverage in {title}")
    if observed:
        new = integer(data.get("new"), f"{title} new")
        lost = integer(data.get("lost"), f"{title} lost")
        if net != new - lost:
            raise ValueError(f"D01 {title} net must equal new minus lost")


def _plan_row(plan: dict, common: dict, m: int, main_budget: int, repeats: int | None) -> dict:
    k, k_e = common["k_full"], common["k_eligible"]
    actual = integer(plan.get("actual_extra_cost"), "D01 actual extra cost")
    cap = integer(plan.get("budget_cap"), "D01 budget cap")
    mode = plan["cost_mode"]
    formal = common["design"] == "primary12" and mode == "exact_cost" and cap == main_budget and plan["strategy"] == "continuous_dp"
    if (
        not actual <= cap or (mode == "exact_cost" and actual != cap)
        or plan.get("pilot_cost") != m * k_e or plan.get("base_cost") != m * k_e
        or plan.get("total_cost") != 2 * m * k_e + actual
        or plan.get("is_formal_list") is not formal
    ):
        raise ValueError(f"inconsistent D01 cost or formal list: {common['design']}/{plan['strategy']}/{cap}")
    row = {
        **common,
        "record_type": "budget_curve",
        "reserve_base_n": m,
        "extra_gold_per_evaluable_class": actual / k_e,
        "is_main_budget": mode == "exact_cost" and cap == main_budget,
        **_scalar_columns("", plan, (
            "strategy", "cost_mode", "budget_cap", "actual_extra_cost", "pilot_cost",
            "base_cost", "total_cost", "is_formal_list", "pilot_replicate",
            "confirmation_phase", "confirmation_replicate",
        )),
        "allocation_sha256": plan.get("sha256"),
    }
    for stage in ("predicted", "fixed", "finite"):
        data = mapping(plan.get(stage), f"D01 {stage}")
        _assert_coverage(data, k_e, stage, observed=stage == "fixed")
        row.update(_coverage_columns(f"{stage}_", data, k, k_e))
    row["fixed_net_per_added_gold"] = None if actual == 0 else row["fixed_net"] / actual
    row["finite_net_per_added_gold"] = None if actual == 0 else row["finite_net"] / actual
    paired = mapping(plan.get("paired_vs_uniform"), "D01 same-actual-cost comparison")
    row.update(_scalar_columns("paired_vs_uniform_", paired, ("fixed", "finite", "actual_extra_cost")))
    for stage in ("fixed", "finite"):
        difference = number(paired.get(stage), f"D01 paired {stage} difference")
        row[f"paired_vs_uniform_{stage}_pp_full"] = 100 * difference / k
        row[f"paired_vs_uniform_{stage}_pp_evaluable"] = 100 * difference / k_e
    pair_replay = paired.get("replay")
    if repeats is not None:
        _check_replay(pair_replay, repeats, "D01 same-cost paired replay")
    row.update(_scalar_columns("paired_vs_uniform_replay_", pair_replay, REPLAY_FIELDS))
    if paired.get("actual_extra_cost", actual) != actual:
        raise ValueError("D01 uniform comparison must use the same actual cost")
    replay = mapping(plan.get("replay"), "D01 replay")
    for metric in ("S_base", "S_final", "new", "lost", "net"):
        distribution = replay.get(metric)
        if repeats is not None:
            _check_replay(distribution, repeats, f"D01 {metric} replay")
        row.update(_scalar_columns(f"replay_{metric}_", distribution, REPLAY_FIELDS))
    return row


def _inverse_row(inverse: dict, common: dict, m: int) -> dict:
    k, k_e = common["k_full"], common["k_eligible"]
    denominator = inverse["denominator"]
    state = inverse.get("state")
    if state not in ("feasible", "structurally_unreachable", "predicted_unreachable"):
        raise ValueError("D01 inverse result is missing its reachability state")
    budget, success = inverse.get("budget"), inverse.get("replay_success_rate")
    if state == "feasible":
        if integer(budget, "D01 inverse budget") > m * k_e or not 0 <= number(success, "D01 inverse replay success") <= 1:
            raise ValueError("D01 inverse cost or success rate exceeds the design")
        _assert_coverage(mapping(inverse.get("fixed"), "D01 inverse one-list result"), k_e, "inverse", observed=True)
    elif budget is not None or success is not None:
        raise ValueError("D01 recorded a realized budget or success rate for an unreachable target")
    return {
        **common,
        "record_type": "inverse",
        "reserve_base_n": m,
        "inverse_target_count": inverse["target_fraction"] * (k if denominator == "K_full" else k_e),
        "inverse_plan_sha256": inverse.get("sha256"),
        "pilot_cost": m * k_e,
        "base_cost": m * k_e,
        **_scalar_columns("inverse_", inverse, (
            "denominator", "target_fraction", "state", "budget", "uniform_budget",
            "denominator_count", "structural_count", "predicted_count", "max_predicted_count",
            "replay_success_rate", "realized_state", "total_cost", "uniform_state",
            "uniform_predicted_count", "uniform_replay_success_rate", "uniform_realized_state",
            "uniform_total_cost", "same_cost_uniform_replay_success_rate",
            "same_cost_uniform_realized_state", "same_cost_uniform_total_cost",
        )),
        **_coverage_columns("inverse_fixed_", inverse.get("fixed"), k, k_e),
        **_coverage_columns("inverse_uniform_fixed_", inverse.get("uniform_fixed"), k, k_e),
        **_coverage_columns("inverse_same_cost_uniform_fixed_", inverse.get("same_cost_uniform_fixed"), k, k_e),
    }


def _decisions(cell: dict, release: Release) -> list[dict]:
    result = []
    k_e = cell["k_eligible"]
    grids = (release.protocol.extra_per_eligible_class, release.protocol.low_resource["extra_per_class_grid"])
    base_ns = (release.protocol.reserve_base, release.protocol.low_resource["reserve_base"])
    for design, m, grid in zip(DESIGNS, base_ns, grids):
        data = mapping(cell["D01"].get(design), f"D01 {design}")
        main_budget = (6 if design == "primary12" else release.protocol.low_resource["main_extra_per_class"]) * k_e
        if data.get("main_budget") != main_budget:
            raise ValueError(f"D01 {design} main budget differs from the protocol")
        assets = {}
        for plan in array(data.get("plans"), f"D01 {design} plans"):
            plan = mapping(plan, "D01 plan")
            key = (plan.get("cost_mode"), plan.get("budget_cap"), plan.get("strategy"))
            if key in assets:
                raise ValueError(f"duplicate D01 plan in {design}")
            assets[key] = plan
        exact_matrix = {("exact_cost", extra * k_e, strategy) for extra in grid for strategy in STRATEGIES}
        cap_matrix = {("budget_cap", extra * k_e, "continuous_dp") for extra in grid}
        if (
            not exact_matrix <= assets.keys() or set(assets) - exact_matrix - cap_matrix
            or (release.kind == "formal" and not cap_matrix <= assets.keys())
        ):
            raise ValueError(f"D01 incomplete or unexpected budget matrix for {design}")
        common = {**_common(cell, release), "design": design}
        repeats = cell["settings"]["paired_repeats"] if release.kind == "formal" else None
        for extra in grid:
            cap = extra * k_e
            for strategy in STRATEGIES:
                result.append(_plan_row(assets["exact_cost", cap, strategy], common, m, main_budget, repeats))
            if ("budget_cap", cap, "continuous_dp") in assets:
                result.append(_plan_row(assets["budget_cap", cap, "continuous_dp"], common, m, main_budget, repeats))
        inverse_assets = {}
        for inverse in array(data.get("inverse"), f"D01 {design} inverse"):
            inverse = mapping(inverse, "D01 inverse row")
            key = (inverse.get("denominator"), inverse.get("target_fraction"))
            if key in inverse_assets:
                raise ValueError(f"duplicate D01 inverse row in {design}")
            inverse_assets[key] = inverse
        targets = tuple(
            (denom, fraction)
            for denom, levels in (("K_full", (.25, .50, .75)), ("K_eligible", (.50, .75, .90)))
            for fraction in levels
        )
        if set(inverse_assets) != set(targets):
            raise ValueError(f"D01 incomplete inverse target matrix for {design}")
        for key in targets:
            result.append(_inverse_row(inverse_assets[key], common, m))
        replan = mapping(data.get("replan"), "D01 repeated replanning")
        if release.kind == "formal" and not replan:
            raise ValueError(f"D01 {design} replanning evidence is missing")
        if replan:
            strategies = mapping(replan.get("strategies", {}), "D01 replan strategy data")
            n_replan = replan.get("n")
            if release.kind == "formal" and (
                n_replan != cell["settings"]["repeated_d_replan"] or set(strategies) != set(STRATEGIES)
            ):
                raise ValueError(f"D01 {design} replanning matrix is incomplete")
            for strategy in STRATEGIES:
                if strategy not in strategies:
                    continue
                comparison = mapping(strategies[strategy], "D01 replan same-cost strategy")
                if release.kind == "formal":
                    _check_replay(comparison.get("paired_vs_uniform"), n_replan, "D01 same-cost replanning replay")
                result.append({
                    **common,
                    "record_type": "replan",
                    "strategy": strategy,
                    **_scalar_columns("replan_", replan, ("status", "n")),
                    **_scalar_columns("replan_", comparison, ("positive", "zero", "negative")),
                    **_scalar_columns("replan_replay_", comparison.get("paired_vs_uniform"), REPLAY_FIELDS),
                })
            if not strategies:
                result.append({
                    **common, "record_type": "replan",
                    **_scalar_columns("replan_", replan, ("status", "n")),
                })
    return result


def build_tables(release: Release) -> dict[str, list[dict]]:
    tables: dict[str, list[dict]] = {f"table{i}": [] for i in range(1, 5)}
    for cell in release.cells:
        tables["table1"].append(_setup(cell, release))
        tables["table2"].extend(_measurement(cell, release))
        tables["table3"].extend(_estimation(cell, release))
        tables["table4"].extend(_decisions(cell, release))
    return tables


def main_effect(rows: list[dict]) -> dict:
    main = [
        row for row in rows
        if row.get("is_main_budget") and row["strategy"] == "continuous_dp" and row["design"] == "primary12"
    ]
    source_families = {"redocred": "wiki", "maven": "wiki"}
    result = {}
    for key in ("paired_vs_uniform_fixed", "paired_vs_uniform_fixed_pp_full",
                "paired_vs_uniform_finite", "paired_vs_uniform_finite_pp_full"):
        datasets: dict[str, list] = {}
        for row in main:
            datasets.setdefault(row["dataset_id"], []).append(row[key])
        per_dataset = {dataset: mean(values) for dataset, values in datasets.items()}
        families = {dataset: source_families.get(dataset, dataset) for dataset in per_dataset}

        def omit(per_group: dict[str, str]) -> list[float] | None:
            means = [
                mean(value for dataset, value in per_dataset.items() if per_group[dataset] != group)
                for group in sorted(set(per_group.values()))
            ] if len(set(per_group.values())) > 1 else []
            return [min(means), max(means)] if means else None

        result[key] = {
            "equal_dataset_model_mean": mean(per_dataset.values()),
            "positive_cells": sum(row[key] > 0 for row in main),
            "zero_cells": sum(row[key] == 0 for row in main),
            "negative_cells": sum(row[key] < 0 for row in main),
            "leave_one_dataset_out_range": omit({dataset: dataset for dataset in per_dataset}),
            "leave_one_source_family_out_range": omit(families),
        }
    return result



def beta_fit_summary(rows: list[dict]) -> dict:
    summary = {}
    for design in DESIGNS:
        cells = [
            row for row in rows
            if row["metric"] == "increment" and row["estimator"] == "tier2" and row["design"] == design
        ]
        available = [row for row in cells if row["repeated_defined_fraction"] is not None]
        total_repeats = sum(row["repeated_pilot_draws"] for row in available)
        undefined = sum(row["repeated_undefined"] for row in available)
        summary[design] = {
            "fixed_defined_cells": sum(row["fixed_status"] == "ok" for row in cells),
            "fixed_undefined_cells": sum(row["fixed_status"] == "undefined_beta" for row in cells),
            "repeated_undefined_draws": undefined,
            "repeated_draws": total_repeats,
            "repeated_undefined_fraction": undefined / total_repeats if total_repeats else None,
        }
    return summary
