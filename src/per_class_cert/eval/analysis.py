"""Offline M01/E01/D01 analysis of one locked dataset/model cell.

The planner receives only a Pilot projection and scored Pilot observations.
The evaluator consumes its already committed canonical JSON and the two
hidden roles. Neither phase reads files or retrieves model outputs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from itertools import combinations
from math import sqrt
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml
from scipy.stats import betabinom

from ..config import load_protocol
from ..data.pipeline import CAPS, MIN_GROUPS
from ..encoding import sha256_hex
from ..locks import canonical_json
from ..rand import derive_seed_u64, generator
from ..roles import ROLES, permuted_prefix
from ..scoring import ScoreRow
from ..stats.binomial import k_star, power, tau, zero_hit_upper
from ..stats.decision import (
    TIER_JEFFREYS,
    TIER_PLUGIN,
    Allocation,
    DecisionFrontier,
    build_utility,
    low_recall,
    near_line,
    near_line_rr,
    random_strategy,
    structurally_reachable,
    uniform,
)
from ..stats.finite import hg_pass_prob
from ..stats.predict import PilotSummary, tier2
from .d01 import STRATEGIES, b_by_label, random_seed_for
from .e01 import error_metrics, panel_interval
from .m01 import compare_designs, measure_panel
from .replay import summary as replay_summary

SCHEMA_VERSION = 1
PROTOCOL_VERSION = "tacl-r1.1"
VIEW = "within_source"
ESTIMATORS = ("tier1", "tier2", "tier3", "jeffreys", "no_change")
INVERSE_TARGETS = (("K_full", (0.25, 0.50, 0.75)), ("K_eligible", (0.50, 0.75, 0.90)))


@dataclass(frozen=True)
class AnalysisSettings:
    """Frozen defaults, with shorter repeat counts available to CPU fixtures."""

    root_seed: int = 20261210
    paired_repeats: int = 1000
    repeated_pilot: int = 1000
    repeated_d_replan: int = 100

    def __post_init__(self) -> None:
        for key, value, low, high in (
            ("root_seed", self.root_seed, 0, 2**64 - 1),
            ("paired_repeats", self.paired_repeats, 1, 1000),
            ("repeated_pilot", self.repeated_pilot, 1, 1000),
            ("repeated_d_replan", self.repeated_d_replan, 0, 100),
        ):
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{key} must be an integer in [{low}, {high}]")
        if self.repeated_d_replan > self.repeated_pilot:
            raise ValueError("repeated_d_replan cannot exceed repeated_pilot")

    @classmethod
    def from_protocol(cls, path: str | Path) -> AnalysisSettings:
        protocol = load_protocol(path)
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if (
            protocol.protocol_version != PROTOCOL_VERSION
            or protocol.primary_index != 0
            or protocol.pilot_n != 12
            or protocol.pilot_secondary_n != 6
            or protocol.target_ns != (12, 24)
            or protocol.reserve_base != 12 or protocol.reserve_max != 24
            or protocol.b_max_per_eligible_class != 12
            or protocol.extra_per_eligible_class != DESIGNS["primary12"].budget_grid
            or protocol.low_resource["extra_per_class_grid"] != DESIGNS["low6"].budget_grid
            or tuple(raw["decision"]["inverse_targets_full_K"]) != INVERSE_TARGETS[0][1]
            or tuple(raw["auxiliary"]["inverse_targets_eligible_K"]) != INVERSE_TARGETS[1][1]
            or protocol.family_alpha != 0.05 or protocol.zero_hit_alpha != 0.05
            or not np.isclose(protocol.tau, tau(), atol=1e-12, rtol=0)
        ):
            raise ValueError("analysis requires the frozen tacl-r1.1 protocol")
        return cls(**{key: value for key, value in raw["randomization"].items() if key != "primary_index"})


@dataclass(frozen=True)
class _Design:
    pilot_n: int
    target_ns: tuple[int, int]
    reserve_base: int
    extra_max: int
    main_extra: int
    budget_grid: tuple[int, ...]


DESIGNS = {
    "primary12": _Design(12, (12, 24), 12, 12, 6, (0, 3, 6, 9, 12)),
    "low6": _Design(6, (6, 12), 6, 6, 3, (0, 1, 2, 3, 4, 5, 6)),
}


def _digest(payload: object) -> str:
    return sha256_hex(canonical_json(payload).encode("utf-8"))


def _seal(payload: dict) -> dict:
    return {**payload, "sha256": _digest(payload)}


def _matches_hash(payload: Mapping, key: str) -> bool:
    return payload.get(key) == _digest({k: v for k, v in payload.items() if k != key})


def _validate_keys(observed: Mapping, expected: set[str], context: str) -> None:
    keys = set(observed)
    if keys != expected:
        raise ValueError(f"{context}: {len(expected - keys)} missing keys, {len(keys - expected)} unexpected keys")


def _inventory(by_label: Mapping, eligible: Sequence[str], role: str) -> dict[str, list[str]]:
    _validate_keys(by_label, set(eligible), f"{role} inventory labels")
    seen = set()
    result = {}
    for label in eligible:
        ids = by_label[label]
        if not isinstance(ids, (list, tuple)) or not MIN_GROUPS[role] <= len(ids) <= CAPS[role]:
            raise ValueError(f"{role}/{label}: invalid locked inventory size")
        if any(not isinstance(i, str) or not i for i in ids):
            raise ValueError(f"{role}/{label}: invalid instance_id")
        if len(ids) != len(set(ids)) or seen.intersection(ids):
            raise ValueError(f"{role}/{label}: duplicate instance_id")
        seen.update(ids)
        result[label] = sorted(ids, key=lambda i: i.encode("utf-8"))
    return result


def build_pilot_view(dataset_lock: Mapping) -> dict:
    """Make the data-only allowlist used by the isolated Pilot planner."""
    if not _matches_hash(dataset_lock, "dataset_lock_hash"):
        raise ValueError("dataset lock hash mismatch")
    dataset_id = dataset_lock["dataset_id"]
    if not isinstance(dataset_id, str) or not dataset_id or dataset_lock["official_split"] != "official_train":
        raise ValueError("analysis requires an official train dataset lock")
    registry = dataset_lock["label_registry"]
    label_rows = dataset_lock["label_rows"]
    rows = {row["label_id"]: row for row in label_rows}
    if (
        len({row["label_id"] for row in registry}) != len(registry)
        or len(rows) != len(label_rows)
        or set(rows) != {row["label_id"] for row in registry}
    ):
        raise ValueError("duplicate or inconsistent locked label registry")
    labels = []
    for reg in registry:
        lid = reg["label_id"]
        if type(reg["k_full_member"]) is not bool or type(reg["eligible"]) is not bool:
            raise ValueError("invalid registry mask")
        if rows[lid]["eligible"] != reg["eligible"]:
            raise ValueError(f"{lid}: inconsistent eligibility in dataset lock")
        if not reg["k_full_member"]:
            continue
        eligible = reg["eligible"]
        status = (
            "evaluable" if eligible else "capacity_insufficient" if rows[lid]["single_instances"] else "zero_support"
        )
        labels.append({"label_id": lid, "canonical_name": reg["canonical_name"], "status": status})
    labels.sort(key=lambda row: row["label_id"].encode("utf-8"))
    _label_metadata(labels)
    eligible_ids = [row["label_id"] for row in labels if row["status"] == "evaluable"]
    if (len(labels), len(eligible_ids)) != (
        dataset_lock["totals"]["k_full"], dataset_lock["totals"]["k_eligible"]
    ):
        raise ValueError("dataset lock totals disagree with label registry")
    pilot_inventory = _inventory(dataset_lock["inventory"]["pilot"], eligible_ids, "pilot")
    for label, ids in pilot_inventory.items():
        if len(ids) != rows[label]["cap_pilot"]:
            raise ValueError(f"pilot/{label}: locked inventory count mismatch")
    return _seal({
        "schema_version": SCHEMA_VERSION,
        "kind": "pilot_view",
        "dataset_id": dataset_id,
        "dataset_lock_hash": dataset_lock["dataset_lock_hash"],
        "labels": labels,
        "pilot_inventory": pilot_inventory,
    })


def _label_metadata(labels: Sequence[Mapping]) -> tuple[list[str], np.ndarray, dict[str, str]]:
    label_ids = []
    names = {}
    mask = []
    for row in labels:
        _validate_keys(row, {"label_id", "canonical_name", "status"}, "Pilot projection label")
        label, name, status = row["label_id"], row["canonical_name"], row["status"]
        if not isinstance(label, str) or not label or not isinstance(name, str) or not name:
            raise ValueError("Pilot projection: invalid label id or canonical name")
        if status not in {"evaluable", "capacity_insufficient", "zero_support"}:
            raise ValueError("Pilot projection: invalid eligibility state")
        label_ids.append(label)
        names[name] = label
        mask.append(status == "evaluable")
    if (
        not any(mask)
        or len(set(label_ids)) != len(label_ids)
        or len(names) != len(label_ids)
        or label_ids != sorted(label_ids, key=lambda i: i.encode("utf-8"))
    ):
        raise ValueError("Pilot projection: labels must be unique, ordered, and include eligible classes")
    return label_ids, np.asarray(mask, dtype=bool), names


def _projection_metadata(view: Mapping) -> tuple[list[str], np.ndarray, dict[str, str], dict[str, list[str]]]:
    _validate_keys(
        view,
        {"schema_version", "kind", "dataset_id", "dataset_lock_hash", "labels", "pilot_inventory", "sha256"},
        "Pilot projection",
    )
    if view["schema_version"] != SCHEMA_VERSION or view["kind"] != "pilot_view" or not _matches_hash(view, "sha256"):
        raise ValueError("Pilot projection hash or schema mismatch")
    labels, mask, names = _label_metadata(view["labels"])
    ids = _inventory(view["pilot_inventory"], [label for label, ok in zip(labels, mask) if ok], "pilot")
    return labels, mask, names, ids


def _role_hits(
    inventory: Mapping[str, Sequence[str]],
    scores: Mapping[str, ScoreRow],
    names: Mapping[str, str],
    role: str,
) -> list[np.ndarray]:
    _validate_keys(scores, {iid for ids in inventory.values() for iid in ids}, f"{role} scores")
    values = []
    for label, ids in inventory.items():
        hits = np.zeros(len(ids), dtype=bool)
        for i, iid in enumerate(ids):
            score = scores[iid]
            if not isinstance(score, ScoreRow) or type(score.hit) is not bool:
                raise ValueError(f"{role}: expected a valid ScoreRow")
            if score.status == "infrastructure_failed":
                raise ValueError(f"{role}: infrastructure_failed in locked inventory")
            if score.status == "invalid":
                if score.hit or score.parsed_label is not None or not score.invalid_reason:
                    raise ValueError(f"{role}: invalid model content with inconsistent score")
            elif (
                score.status not in {"hit", "miss"}
                or score.parsed_label not in names
                or score.invalid_reason is not None
                or score.hit != (names[score.parsed_label] == label)
                or score.hit != (score.status == "hit")
            ):
                raise ValueError(f"{role}: score disagrees with the locked gold label or parser status")
            hits[i] = score.hit
        values.append(hits)
    return values


def _prefix_counts(
    dataset_id: str,
    inventory: Mapping[str, Sequence[str]],
    hits: Sequence[np.ndarray],
    *,
    role: str,
    phase: str,
    replicates: range,
    max_n: int,
    root_seed: int,
) -> np.ndarray:
    """Count every nested prefix of each prespecified role permutation once."""
    counts = np.zeros((len(replicates), len(inventory), max_n + 1), dtype=np.int16)
    for col, (label, hit_row) in enumerate(zip(inventory, hits)):
        for row, replicate in enumerate(replicates):
            seed = derive_seed_u64(root_seed, phase, dataset_id, role, label, replicate)
            order = generator(seed).permutation(len(hit_row))[:max_n]
            np.cumsum(hit_row[order], out=counts[row, col, 1:])
    return counts


def _primary_role_items(
    dataset_id: str, inventory: Mapping[str, Sequence[str]], root_seed: int, role: str
) -> dict[str, list[str]]:
    return {
        lid: permuted_prefix(ids, derive_seed_u64(root_seed, "primary", dataset_id, role, lid, 0), 12)
        for lid, ids in inventory.items()
    }


def _pilot_summary(counts: np.ndarray, n: int, mask: np.ndarray) -> PilotSummary:
    c = np.zeros(len(mask), dtype=np.int64)
    c[mask] = counts
    return PilotSummary(c, mask.astype(np.int64) * n, mask)


def _measure(
    pilot: PilotSummary,
    labels: Sequence[Mapping],
    items: Mapping[str, Sequence[str]],
    scores: Mapping[str, ScoreRow],
    names: Mapping[str, str],
    n: int,
) -> tuple[dict, object]:
    label_ids = [row["label_id"] for row in labels]
    panel = measure_panel(
        {label: (int(c), int(m)) for label, c, m in zip(label_ids, pilot.c, pilot.m)},
        label_ids,
        dict(zip(label_ids, pilot.eligible)),
        n=n,
    )
    statuses = {row["label_id"]: row["status"] for row in labels}
    updated = replace(panel, rows=tuple(
        replace(
            row, status=statuses[row.label_id],
            u_if_zero=zero_hit_upper(n) if row.eligible and row.c == 0 else None,
        )
        for row in panel.rows
    ))
    result = asdict(updated)
    # The committed form contains only JSON types, including after a round trip.
    result["rows"] = list(result["rows"])
    by_label = {row["label_id"]: row for row in result["rows"]}
    for row in by_label.values():
        row.update(n_predicted=0, inbound=0, outbound=0, invalid=0)
    edges = {}
    for gold, ids in items.items():
        for iid in ids[:n]:
            score = scores[iid]
            if score.status == "invalid":
                by_label[gold]["invalid"] += 1
                continue
            pred = names[score.parsed_label]
            by_label[pred]["n_predicted"] += 1
            if pred != gold:
                by_label[gold]["outbound"] += 1
                by_label[pred]["inbound"] += 1
                edges[(gold, pred)] = edges.get((gold, pred), 0) + 1
    result.update(
        correct_count=int(pilot.c.sum()),
        item_count=int(pilot.m.sum()),
        invalid_count=sum(row["invalid"] for row in by_label.values()),
        infrastructure_failed=0,
        k_star=_thresholds(len(labels))[n],
        phase="primary",
        replicate=0,
        is_formal_list=n == 12,
        confusion=[
            {"gold_label_id": gold, "predicted_label_id": pred, "count": count}
            for (gold, pred), count in sorted(edges.items())
        ],
    )
    return result, updated


@lru_cache(maxsize=32)
def _thresholds(k_full: int) -> tuple[int, ...]:
    return tuple(k_star(n, tau(), 0.025 / k_full) for n in range(25))


def _predict_round(
    pilot: PilotSummary, design: _Design, plugin: np.ndarray, jeffreys: np.ndarray, *, fixed: bool
) -> dict[str, dict]:
    ks = _thresholds(pilot.K_full)
    s_obs = int(np.count_nonzero(pilot.c[pilot.eligible] >= ks[design.pilot_n]))
    # At n=0 the E core fits the same moments and returns before computing the tail.
    _, fit = tier2(pilot, 0)
    result = {
        key: {"status": fit.status if key == "tier2" else "ok", "by_n": {}}
        for key in ESTIMATORS
    }
    result["tier2"]["fit"] = asdict(fit)
    theta = pilot.theta
    for n in design.target_ns:
        k = ks[n]
        p1 = power(n, theta, k)
        # Use the beta-binomial identity for the fitted Beta mixture. The
        # direct upper-tail sum also avoids cancellation for tiny probabilities.
        p2 = (
            float(np.clip(betabinom.pmf(np.arange(k, n + 1), n, fit.a, fit.b).sum(), 0, 1))
            if fit.defined else None
        )
        for key, p in (
            ("tier1", np.full(pilot.K_e, p1)),
            ("tier2", None if p2 is None else np.full(pilot.K_e, p2)),
            ("tier3", plugin[:, n - design.reserve_base]),
            ("jeffreys", jeffreys[:, n - design.reserve_base]),
            ("no_change", None),
        ):
            if key == "no_change":
                entry = {"predicted_count": s_obs, "one_draw_pi": None}
            elif p is None:
                entry = {"predicted_count": None, "one_draw_pi": None}
            else:
                entry = {
                    "predicted_count": float(p.sum()),
                    "one_draw_pi": list(panel_interval(p)),
                }
                if fixed or key == "tier3":
                    entry["p_eligible"] = p.tolist()
            result[key]["by_n"][str(n)] = entry
    return result


def _strategies(
    pilot: PilotSummary,
    plug: np.ndarray,
    plug_frontier: DecisionFrontier,
    jeff_frontier: DecisionFrontier,
    budget: int,
    cap: int,
    seed: int,
) -> dict[str, Allocation]:
    return {
        "uniform": uniform(plug, budget, cap),
        "random": random_strategy(plug, budget, cap, seed),
        "near_line": near_line(pilot, plug, budget, cap),
        "low_recall": low_recall(pilot, plug, budget, cap),
        "near_line_rr": near_line_rr(pilot, plug, budget, cap),
        "continuous_dp": plug_frontier.exact(budget),
        "continuous_jeffreys": jeff_frontier.exact(budget),
    }


def _plan(
    allocation: Allocation,
    strategy: str,
    cost_mode: str,
    budget_cap: int,
    design_id: str,
    pilot: PilotSummary,
    label_ids: Sequence[str],
    plug: np.ndarray,
    jeff: np.ndarray,
    *,
    pilot_replicate: int = 0,
) -> dict:
    design = DESIGNS[design_id]
    if allocation.state != "ok":
        raise ValueError(f"no {strategy} allocation for budget {budget_cap}")
    equal_cost = uniform(plug, allocation.cost, design.extra_max)
    U = jeff if strategy == "continuous_jeffreys" else plug
    s_base = float(U[:, 0].sum())
    cost_p = design.pilot_n * pilot.K_e
    cost_r = design.reserve_base * pilot.K_e
    return _seal({
        "strategy": strategy,
        "cost_mode": cost_mode,
        "budget_cap": budget_cap,
        "actual_extra_cost": allocation.cost,
        "pilot_cost": cost_p,
        "base_cost": cost_r,
        "total_cost": cost_p + cost_r + allocation.cost,
        "pilot_replicate": pilot_replicate,
        "is_formal_list": (
            pilot_replicate == 0
            and design_id == "primary12"
            and strategy == "continuous_dp"
            and cost_mode == "exact_cost"
            and budget_cap == design.main_extra * pilot.K_e
        ),
        "predicted": {"S_base": s_base, "S_final": allocation.value, "net": allocation.value - s_base},
        "b_by_label": b_by_label(allocation, label_ids, pilot.eligible),
        "uniform_b_by_label": b_by_label(equal_cost, label_ids, pilot.eligible),
    })


def _inverse_predictions(
    frontier: DecisionFrontier,
    utility: np.ndarray,
    pilot: PilotSummary,
    design_id: str,
    label_ids: Sequence[str],
) -> list[dict]:
    cap = DESIGNS[design_id].extra_max
    values = frontier.values()
    structural = structurally_reachable(utility, design_id, pilot.per_class_alpha())
    budgets = np.arange(frontier.max_budget + 1)[:, None]
    # Uniform ascending-label round robin has a closed-form allocation.
    rounds, extra = np.divmod(budgets, pilot.K_e)
    rows = np.arange(pilot.K_e)
    uniform_values = utility[rows, rounds + (rows < extra)].sum(axis=1)
    results = []
    for denominator, targets in INVERSE_TARGETS:
        denom = pilot.K_full if denominator == "K_full" else pilot.K_e
        for fraction in targets:
            target = denom * fraction
            can_reach = np.flatnonzero(values >= target)
            uniform_can_reach = np.flatnonzero(uniform_values >= target)
            b = int(can_reach[0]) if can_reach.size else None
            b_uniform = int(uniform_can_reach[0]) if uniform_can_reach.size else None
            allocation = frontier.exact(b) if b is not None else None
            state = "feasible" if allocation is not None else (
                "structurally_unreachable" if target > structural else "predicted_unreachable"
            )
            results.append(_seal({
                "denominator": denominator,
                "denominator_count": denom,
                "target_fraction": fraction,
                "target_count": target,
                "structural_count": structural,
                "state": state,
                "budget": b,
                "predicted_count": None if allocation is None else allocation.value,
                "max_predicted_count": float(values.max()),
                "uniform_state": "feasible" if b_uniform is not None else "baseline_unreachable",
                "uniform_budget": b_uniform,
                "uniform_predicted_count": None if b_uniform is None else float(uniform_values[b_uniform]),
                "allocation": (
                    None if allocation is None else b_by_label(allocation, label_ids, pilot.eligible)
                ),
                "same_cost_uniform_allocation": (
                    None if b is None else b_by_label(uniform(utility, b, cap), label_ids, pilot.eligible)
                ),
                "uniform_allocation": (
                    None if b_uniform is None
                    else b_by_label(uniform(utility, b_uniform, cap), label_ids, pilot.eligible)
                ),
            }))
    return results


def _prepare_decisions(
    dataset_id: str,
    design_id: str,
    pilot: PilotSummary,
    label_ids: Sequence[str],
    plug: np.ndarray,
    jeff: np.ndarray,
    settings: AnalysisSettings,
    *,
    pilot_replicate: int = 0,
) -> dict:
    design = DESIGNS[design_id]
    cap = design.extra_max
    main_budget = design.main_extra * pilot.K_e
    replicate = pilot_replicate != 0
    max_budget = main_budget if replicate else cap * pilot.K_e
    plug_frontier = DecisionFrontier(plug, cap, max_budget)
    jeff_frontier = DecisionFrontier(jeff, cap, max_budget)
    seed = random_seed_for(dataset_id, pilot_replicate, settings.root_seed)
    plans = []
    budgets = (main_budget,) if replicate else tuple(b * pilot.K_e for b in design.budget_grid)
    for budget in budgets:
        strategies = _strategies(pilot, plug, plug_frontier, jeff_frontier, budget, cap, seed)
        for strategy, allocation in strategies.items():
            plans.append(_plan(
                allocation, strategy, "exact_cost", budget, design_id, pilot, label_ids, plug, jeff,
                pilot_replicate=pilot_replicate,
            ))
        if not replicate:
            plans.append(_plan(
                plug_frontier.under_cap(budget), "continuous_dp", "budget_cap",
                budget, design_id, pilot, label_ids, plug, jeff,
            ))
    result = {"main_budget": main_budget, "plans": plans}
    if not replicate:
        result["inverse"] = _inverse_predictions(plug_frontier, plug, pilot, design_id, label_ids)
        indices = np.flatnonzero(pilot.eligible)
        result["plugin_utility_by_label"] = {
            label_ids[int(i)]: plug[j].tolist() for j, i in enumerate(indices)
        }
    return result


def commit_panel(
    pilot_view: Mapping,
    pilot_scores: Mapping[str, ScoreRow],
    *,
    model_id: str,
    settings: AnalysisSettings | None = None,
) -> dict:
    """Build and hash all E predictions and D plans using scored Pilot alone."""
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("model_id must be a nonempty string")
    settings = AnalysisSettings() if settings is None else settings
    labels, mask, names, inventory = _projection_metadata(pilot_view)
    dataset_id = pilot_view["dataset_id"]
    pilot_hits = _role_hits(inventory, pilot_scores, names, "pilot")
    items = _primary_role_items(dataset_id, inventory, settings.root_seed, "pilot")
    gold = {iid: label for label, ids in items.items() for iid in ids}
    predictions = {iid: names.get(pilot_scores[iid].parsed_label) for iid in gold}
    primary = np.asarray(
        [np.cumsum([pilot_scores[iid].hit for iid in ids]) for ids in items.values()]
    )
    replay = _prefix_counts(
        dataset_id, inventory, pilot_hits, role="pilot", phase="pilot_replay",
        replicates=range(1, settings.repeated_pilot + 1), max_n=12, root_seed=settings.root_seed,
    )
    measured = {}
    measured_objects = {}
    predicted = {}
    decisions = {}
    for design_id, design in DESIGNS.items():
        n = design.pilot_n
        pilot = _pilot_summary(primary[:, n - 1], n, mask)
        measured[design_id], measured_objects[design_id] = _measure(
            pilot, pilot_view["labels"], items, pilot_scores, names, n
        )
        plug = build_utility(pilot, design_id, TIER_PLUGIN)
        jeff = build_utility(pilot, design_id, TIER_JEFFREYS)
        predicted[design_id] = {
            "pilot_n": n,
            "target_ns": list(design.target_ns),
            "fixed": _predict_round(pilot, design, plug, jeff, fixed=True),
            "rounds": [],
        }
        decisions[design_id] = _prepare_decisions(
            dataset_id, design_id, pilot, labels, plug, jeff, settings
        )
        decisions[design_id]["replan_rounds"] = []
        for index, c in enumerate(replay[:, :, n], 1):
            pilot = _pilot_summary(c, n, mask)
            plug = build_utility(pilot, design_id, TIER_PLUGIN)
            jeff = build_utility(pilot, design_id, TIER_JEFFREYS)
            predicted[design_id]["rounds"].append({
                "replicate": index,
                "estimators": _predict_round(pilot, design, plug, jeff, fixed=False),
            })
            if index <= settings.repeated_d_replan:
                plan = _prepare_decisions(
                    dataset_id, design_id, pilot, labels, plug, jeff, settings, pilot_replicate=index
                )
                decisions[design_id]["replan_rounds"].append({
                    "replicate": index, "plans": plan["plans"]
                })
    measured["compare_6_12"] = compare_designs(measured_objects["low6"], measured_objects["primary12"])
    return _seal({
        "schema_version": SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "view": VIEW,
        "information_set": "base_pilot_only",
        "kind": "pilot_commitment",
        "dataset_id": dataset_id,
        "model_id": model_id,
        "dataset_lock_hash": pilot_view["dataset_lock_hash"],
        "pilot_view_sha256": pilot_view["sha256"],
        "pilot_scores_sha256": _digest({iid: asdict(score) for iid, score in pilot_scores.items()}),
        "numpy_version": np.__version__,
        "settings": asdict(settings),
        "k_full": len(labels),
        "k_eligible": len(inventory),
        "M01": measured,
        "E01": predicted,
        "D01": decisions,
        "pilot_primary_scores": {"gold_by_instance": gold, "predictions_by_instance": predictions},
    })


def _check_allocation(
    quantities: Mapping[str, int], labels: Sequence[str], mask: np.ndarray, cap: int, cost: int
) -> None:
    _validate_keys(quantities, set(labels), "commitment allocation labels")
    if (
        type(cost) is not int
        or any(
            type(quantities[lid]) is not int or not 0 <= quantities[lid] <= (cap if eligible else 0)
            for lid, eligible in zip(labels, mask)
        )
        or sum(quantities.values()) != cost
    ):
        raise ValueError("commitment allocation violates locked costs or class caps")



def _check_uniform(quantities: Mapping[str, int], labels: Sequence[str], mask: np.ndarray, cost: int) -> None:
    ordered = [quantities[label] for label, eligible in zip(labels, mask) if eligible]
    whole, rest = divmod(cost, len(ordered))
    if ordered != [whole + (i < rest) for i in range(len(ordered))]:
        raise ValueError("commitment uniform allocation does not use exact-cost ascending round robin")


def _check_plans(
    plans: Sequence[Mapping],
    *,
    design_id: str,
    replicate: int,
    labels: Sequence[str],
    mask: np.ndarray,
) -> None:
    design = DESIGNS[design_id]
    k_e = int(mask.sum())
    main = k_e * design.main_extra
    budgets = [main] if replicate else [x * k_e for x in design.budget_grid]
    expected = {(strategy, "exact_cost", b) for strategy in STRATEGIES for b in budgets}
    if not replicate:
        expected.update(("continuous_dp", "budget_cap", b) for b in budgets)
    observed = {(x["strategy"], x["cost_mode"], x["budget_cap"]) for x in plans}
    if observed != expected or len(plans) != len(expected):
        raise ValueError("commitment decision plans do not match the frozen strategy/price grid")
    for plan in plans:
        strategy, cost_mode, budget = plan["strategy"], plan["cost_mode"], plan["budget_cap"]
        cost = plan["actual_extra_cost"]
        is_formal = (
            replicate == 0 and design_id == "primary12"
            and strategy == "continuous_dp" and cost_mode == "exact_cost" and budget == main
        )
        if (
            not _matches_hash(plan, "sha256") or plan["is_formal_list"] is not is_formal
            or plan["pilot_replicate"] != replicate or type(cost) is not int or not 0 <= cost <= budget
            or (cost_mode == "exact_cost" and cost != budget)
            or plan["pilot_cost"] != k_e * design.pilot_n or plan["base_cost"] != k_e * design.reserve_base
            or plan["total_cost"] != plan["pilot_cost"] + plan["base_cost"] + cost
        ):
            raise ValueError("commitment plan identity, cost, or hash mismatch")
        _check_allocation(plan["b_by_label"], labels, mask, design.extra_max, cost)
        _check_allocation(plan["uniform_b_by_label"], labels, mask, design.extra_max, cost)
        _check_uniform(plan["uniform_b_by_label"], labels, mask, cost)
        if strategy == "uniform":
            _check_uniform(plan["b_by_label"], labels, mask, cost)


def verify_commitment(dataset_lock: Mapping, commitment: Mapping) -> AnalysisSettings:
    """Verify the committed binding and all plan keys/costs before opening hidden scores."""
    view = build_pilot_view(dataset_lock)
    if (
        commitment.get("kind") != "pilot_commitment"
        or commitment.get("schema_version") != SCHEMA_VERSION
        or commitment.get("protocol_version") != PROTOCOL_VERSION
        or commitment.get("view") != VIEW
        or commitment.get("information_set") != "base_pilot_only"
        or commitment.get("dataset_id") != view["dataset_id"]
        or commitment.get("dataset_lock_hash") != view["dataset_lock_hash"]
        or commitment.get("pilot_view_sha256") != view["sha256"]
        or commitment.get("numpy_version") != np.__version__
        or not _matches_hash(commitment, "sha256")
    ):
        raise ValueError("commitment does not match the dataset lock, protocol or hash")
    settings = AnalysisSettings(**commitment["settings"])
    labels, mask, _ = _label_metadata(view["labels"])
    if commitment["k_full"] != len(labels) or commitment["k_eligible"] != int(mask.sum()):
        raise ValueError("commitment label counts disagree with dataset lock")
    _validate_keys(commitment["E01"], set(DESIGNS), "commitment E designs")
    _validate_keys(commitment["D01"], set(DESIGNS), "commitment D designs")
    for design_id, design in DESIGNS.items():
        e = commitment["E01"][design_id]
        d = commitment["D01"][design_id]
        if (
            e["pilot_n"] != design.pilot_n or e["target_ns"] != list(design.target_ns)
            or [x["replicate"] for x in e["rounds"]] != list(range(1, settings.repeated_pilot + 1))
            or [x["replicate"] for x in d["replan_rounds"]] != list(range(1, settings.repeated_d_replan + 1))
            or d["main_budget"] != design.main_extra * int(mask.sum())
        ):
            raise ValueError("commitment E/D design and replicate counts do not match")
        _check_plans(d["plans"], design_id=design_id, replicate=0, labels=labels, mask=mask)
        for record in d["replan_rounds"]:
            _check_plans(
                record["plans"], design_id=design_id, replicate=record["replicate"], labels=labels, mask=mask
            )
        targets = {(denominator, v) for denominator, fractions in INVERSE_TARGETS for v in fractions}
        if (
            {(x["denominator"], x["target_fraction"]) for x in d["inverse"]} != targets
            or len(d["inverse"]) != len(targets)
        ):
            raise ValueError("commitment inverse targets do not match frozen denominators")
        for row in d["inverse"]:
            if not _matches_hash(row, "sha256"):
                raise ValueError("commitment inverse plan hash mismatch")
            for plan_key, cost_key in (
                ("allocation", "budget"), ("same_cost_uniform_allocation", "budget"),
                ("uniform_allocation", "uniform_budget"),
            ):
                allocation, cost = row[plan_key], row[cost_key]
                if cost is None:
                    if allocation is not None:
                        raise ValueError("commitment unreachable inverse must not have an allocation")
                else:
                    _check_allocation(allocation, labels, mask, design.extra_max, cost)
                    if plan_key != "allocation":
                        _check_uniform(allocation, labels, mask, cost)
    return settings


def _hidden_inventory(
    dataset_lock: Mapping, labels: Sequence[str], role: str
) -> dict[str, list[str]]:
    inventory = _inventory(dataset_lock["inventory"][role], labels, role)
    rows = {row["label_id"]: row for row in dataset_lock["label_rows"]}
    for label, ids in inventory.items():
        locked = rows[label]
        if len(ids) != locked[f"cap_{role}"] or len(ids) != min(locked[role], CAPS[role]):
            raise ValueError(f"{role}/{label}: locked inventory count mismatch")
    return inventory


def _finite_passes(hits: Sequence[np.ndarray], ks: Sequence[int], ns: Sequence[int]) -> dict[int, np.ndarray]:
    by_label = [(len(x), int(x.sum())) for x in hits]
    return {
        n: np.asarray([hg_pass_prob(N, H, n, ks[n]) for N, H in by_label])
        for n in ns
    }


def _summary(values: np.ndarray) -> dict:
    stat = replay_summary(values)
    return {
        **stat,
        "mc_se": stat["sd"] / sqrt(stat["n"]),
        "degenerate": bool(np.all(values == values[0])),
        "method": "conditional_replay_quantile",
    }


def _reference(
    exact: float, primary: int, replays: np.ndarray, k_full: int, *, full_take_classes: int | None = None
) -> dict:
    report = _summary(replays)
    discrepancy = abs(report["mean"] - exact)
    tolerance = max(4 * report["mc_se"], 1e-9)
    result = {
        "count": exact,
        "share": exact / k_full,
        "primary_count": primary,
        "primary_share": primary / k_full,
        "phase": "target_reference",
        "replay": report,
        "mc_check": {
            "absolute_discrepancy": discrepancy,
            "tolerance": tolerance,
            "status": "review_required" if discrepancy > tolerance else "within_tolerance",
        },
    }
    if full_take_classes is not None:
        result["full_take_classes"] = full_take_classes
    return result


def _direction(delta: float) -> str:
    return "nearly_zero" if abs(delta) < 0.5 else "positive" if delta > 0 else "negative"


def _score_prediction(
    estimator: str,
    row: Mapping,
    ns: Sequence[int],
    expected: Mapping[int, float],
    actual: Mapping[int, np.ndarray],
    k_full: int,
    *,
    keep_probabilities: bool = False,
) -> dict:
    scored = {"status": row["status"], "by_n": {}}
    if "fit" in row:
        scored["fit"] = row["fit"]
    for n in ns:
        origin = row["by_n"][str(n)]
        predicted = origin["predicted_count"]
        actual_count = int(actual[n].sum())
        error = None if predicted is None else predicted - expected[n]
        pi = origin["one_draw_pi"]
        if pi is None:
            interval = None
        else:
            low, high = pi
            interval = {
                "low": low, "high": high,
                "low_share": low / k_full, "high_share": high / k_full,
                "width": high - low, "covered": low <= actual_count <= high, "degenerate": low == high,
            }
        brier = (
            float(np.mean((np.asarray(origin["p_eligible"]) - actual[n]) ** 2))
            if estimator == "tier3" else None
        )
        value = {
            "predicted_count": predicted,
            "predicted_share": None if predicted is None else predicted / k_full,
            "error_classes": error,
            "error_pp": None if error is None else 100 * error / k_full,
            "one_draw_pi": interval,
            "brier": brier,
        }
        if keep_probabilities and "p_eligible" in origin:
            value["p_eligible"] = origin["p_eligible"]
        scored["by_n"][str(n)] = value
    low, high = ns
    actual_delta = expected[high] - expected[low]
    lo = scored["by_n"][str(low)]["predicted_count"]
    hi = scored["by_n"][str(high)]["predicted_count"]
    delta = None if lo is None or hi is None else hi - lo
    error = None if delta is None else delta - actual_delta
    scored["increment"] = {
        "predicted_count": delta,
        "reference_count": actual_delta,
        "error_classes": error,
        "error_pp": None if error is None else 100 * error / k_full,
        "direction_agreement": None if delta is None else _direction(delta) == _direction(actual_delta),
        "predicted_direction": None if delta is None else _direction(delta),
        "reference_direction": _direction(actual_delta),
    }
    return scored


def _error_summary(rows: Sequence[Mapping], k_full: int) -> dict:
    errors = [r["error_classes"] for r in rows if r["error_classes"] is not None]
    stats = (
        asdict(error_metrics(errors, np.zeros(len(errors))))
        if errors else {"n": 0, "bias": None, "mae": None, "rmse": None}
    )
    stats.pop("direction", None)
    return {
        **stats,
        "undefined": len(rows) - len(errors),
        "undefined_fraction": 1 - len(errors) / len(rows) if rows else None,
        "bias_pp": None if not errors else 100 * stats["bias"] / k_full,
        "mae_pp": None if not errors else 100 * stats["mae"] / k_full,
        "rmse_pp": None if not errors else 100 * stats["rmse"] / k_full,
    }


def _repeat_metrics(rounds: Sequence[Mapping], ns: Sequence[int], k_full: int) -> dict:
    result = {}
    for estimator in ESTIMATORS:
        scored = [r["estimators"][estimator] for r in rounds]
        reasons = {}
        for row in scored:
            if row["status"] != "ok":
                reason = row["fit"]["reason"]
                reasons[reason] = reasons.get(reason, 0) + 1
        undefined = sum(reasons.values())
        result[estimator] = {
            "status": "ok" if undefined == 0 else "undefined_beta" if undefined == len(scored) else "partial",
            "status_counts": {"ok": len(scored) - undefined, "undefined_beta": undefined},
            "undefined_reasons": reasons,
            "fit_rate": (len(scored) - undefined) / len(scored) if estimator == "tier2" else None,
            "by_n": {},
        }
        for n in ns:
            rows = [row["by_n"][str(n)] for row in scored]
            stats = _error_summary(rows, k_full)
            briers = [r["brier"] for r in rows if r["brier"] is not None]
            intervals = [r["one_draw_pi"] for r in rows if r["one_draw_pi"] is not None]
            estimates = [r["predicted_count"] for r in rows if r["predicted_count"] is not None]
            stability = None
            if estimates:
                qlo, qhi = np.quantile(estimates, [0.025, 0.975]).tolist()
                stability = {
                    "method": "conditional_pilot_stability",
                    "low": qlo,
                    "high": qhi,
                    "low_share": qlo / k_full,
                    "high_share": qhi / k_full,
                    "undefined": stats["undefined"],
                }
            result[estimator]["by_n"][str(n)] = {
                **stats,
                "coverage": float(np.mean([x["covered"] for x in intervals])) if intervals else None,
                "mean_width": float(np.mean([x["width"] for x in intervals])) if intervals else None,
                "coverage_n": len(intervals),
                "degenerate_intervals": sum(x["degenerate"] for x in intervals),
                "brier": float(np.mean(briers)) if briers else None,
                "pilot_stability": stability,
            }
        increments = [row["increment"] for row in scored]
        directions = [row["direction_agreement"] for row in increments if row["direction_agreement"] is not None]
        result[estimator]["increment"] = {
            **_error_summary(increments, k_full),
            "direction_agreement": float(np.mean(directions)) if directions else None,
        }
    return result



def _paired_repeat_metrics(rounds: Sequence[Mapping], ns: Sequence[int], k_full: int) -> dict:
    """Compare every estimator pair on its common evaluable Pilot rounds."""
    result = {}
    for left, right in combinations(ESTIMATORS, 2):
        common = [
            r["estimators"] for r in rounds
            if r["estimators"][left]["status"] == r["estimators"][right]["status"] == "ok"
        ]
        by_n = {}
        parts = [(str(n), lambda row, n=n: row["by_n"][str(n)]) for n in ns]
        parts.append(("increment", lambda row: row["increment"]))
        for key, get in parts:
            stats = {side: _error_summary([get(row[name]) for row in common], k_full)
                     for side, name in (("left", left), ("right", right))}
            by_n[key] = {
                **stats,
                **{
                    f"{metric}_difference": stats["left"][metric] - stats["right"][metric] if common else None
                    for metric in ("bias", "mae", "rmse")
                },
            }
        result[f"{left}__{right}"] = {
            "left": left, "right": right, "n": len(common), "undefined": len(rounds) - len(common),
            "increment": by_n.pop("increment"), "by_n": by_n,
        }
    return result


def _evaluate_estimation(
    e: Mapping,
    target_hits: Sequence[np.ndarray],
    target_primary: np.ndarray,
    target_ref: np.ndarray,
    target_draws: np.ndarray,
    k_full: int,
) -> dict:
    ns = e["target_ns"]
    ks = _thresholds(k_full)
    finite = _finite_passes(target_hits, ks, ns)
    expected = {n: float(finite[n].sum()) for n in ns}
    primary = {n: target_primary[:, n] >= ks[n] for n in ns}
    reference_passes = {n: np.count_nonzero(target_ref[:, :, n] >= ks[n], axis=1) for n in ns}
    reference = {
        str(n): _reference(
            expected[n], int(primary[n].sum()), reference_passes[n], k_full,
            full_take_classes=sum(len(x) == n for x in target_hits),
        )
        for n in ns
    }
    lo, hi = ns
    increment_reference = _reference(
        expected[hi] - expected[lo],
        int(primary[hi].sum()) - int(primary[lo].sum()),
        reference_passes[hi] - reference_passes[lo],
        k_full,
    )
    fixed = {
        name: _score_prediction(name, row, ns, expected, primary, k_full, keep_probabilities=True)
        for name, row in e["fixed"].items()
    }
    draws = {n: target_draws[:, :, n] >= ks[n] for n in ns}
    rounds = []
    for i, old in enumerate(e["rounds"]):
        actual = {n: draws[n][i] for n in ns}
        rounds.append({
            "replicate": old["replicate"],
            "target_draw_counts": {str(n): int(x.sum()) for n, x in actual.items()},
            "estimators": {
                name: _score_prediction(name, row, ns, expected, actual, k_full)
                for name, row in old["estimators"].items()
            },
        })
    return {
        "pilot_n": e["pilot_n"],
        "target_ns": ns,
        "reference": reference,
        "increment_reference": increment_reference,
        "fixed": fixed,
        "repeated": _repeat_metrics(rounds, ns, k_full),
        "repeated_comparisons": _paired_repeat_metrics(rounds, ns, k_full),
        "rounds": rounds,
        "target_reference_counts": {str(n): values.tolist() for n, values in reference_passes.items()},
    }


def _count_metrics(base: np.ndarray, final: np.ndarray) -> dict[str, np.ndarray]:
    s_base = np.count_nonzero(base, axis=1)
    s_final = np.count_nonzero(final, axis=1)
    return {
        "S_base": s_base,
        "S_final": s_final,
        "new": np.count_nonzero(final & ~base, axis=1),
        "lost": np.count_nonzero(base & ~final, axis=1),
        "net": s_final - s_base,
    }


@dataclass
class _ReserveEvaluator:
    """Evaluate fixed and replayed plans over the already drawn prefixes."""

    eligible: list[str]
    labels: list[str]
    design: _Design
    thresholds: np.ndarray
    primary: np.ndarray
    replay_passes: np.ndarray
    finite: np.ndarray
    cache: dict

    def _allocation(self, b_by_class: Mapping[str, int]) -> tuple[int, ...]:
        return tuple(b_by_class[label] for label in self.eligible)

    def score(self, b_by_class: Mapping[str, int]) -> dict:
        b = self._allocation(b_by_class)
        if b not in self.cache:
            self.cache[b] = self._score(b)
        return self.cache[b]

    def _score(self, b: Sequence[int]) -> dict:
        m0 = self.design.reserve_base
        rows = np.arange(len(b))
        n = m0 + np.asarray(b, dtype=int)
        base = self.primary[:, m0]
        final = self.primary[rows, n]
        base_pass = base >= self.thresholds[m0]
        final_pass = final >= self.thresholds[n]
        fixed = {
            k: int(v[0]) for k, v in _count_metrics(base_pass[None, :], final_pass[None, :]).items()
        }
        cost = sum(b)
        fixed["net_per_extra"] = fixed["net"] / cost if cost else None
        fixed["rows"] = {
            label: {
                "base_hits": int(base[i]), "final_hits": int(final[i]),
                "base_n": m0, "final_n": int(n[i]),
                "base_pass": bool(base_pass[i]), "final_pass": bool(final_pass[i]),
                "new": int(final_pass[i] and not base_pass[i]),
                "lost": int(base_pass[i] and not final_pass[i]),
            }
            for i, label in enumerate(self.eligible)
        }
        zero = {
            "base_hits": 0, "final_hits": 0, "base_n": 0, "final_n": 0,
            "base_pass": False, "final_pass": False, "new": 0, "lost": 0,
        }
        fixed["rows"] = {
            label: fixed["rows"].get(label, zero.copy()) for label in self.labels
        }
        s_base = float(self.finite[:, m0].sum())
        s_final = float(self.finite[rows, n].sum())
        replays = _count_metrics(self.replay_passes[:, :, m0], self.replay_passes[:, rows, n])
        return {
            "fixed": fixed,
            "finite": {"S_base": s_base, "S_final": s_final, "net": s_final - s_base},
            "replay": {key: _summary(value) for key, value in replays.items()},
            "replay_values": {key: value.tolist() for key, value in replays.items()},
        }


def _paired_decisions(score: Mapping, uniform_score: Mapping, cost: int) -> dict:
    s = np.asarray(score["replay_values"]["S_final"], dtype=int)
    u = np.asarray(uniform_score["replay_values"]["S_final"], dtype=int)
    return {
        "actual_extra_cost": cost,
        "fixed": score["fixed"]["S_final"] - uniform_score["fixed"]["S_final"],
        "finite": score["finite"]["S_final"] - uniform_score["finite"]["S_final"],
        "replay": _summary(s - u),
    }


def _score_inverse(row: Mapping, evaluator: _ReserveEvaluator) -> dict:
    result = dict(row)
    denom = row["denominator_count"]
    threshold = row["target_count"]
    base_and_pilot = (evaluator.design.reserve_base + evaluator.design.pilot_n) * len(evaluator.eligible)
    for prefix, field, cost_key in (
        ("", "allocation", "budget"),
        ("same_cost_uniform_", "same_cost_uniform_allocation", "budget"),
        ("uniform_", "uniform_allocation", "uniform_budget"),
    ):
        allocation, cost = row[field], row[cost_key]
        if allocation is None:
            actual, success, state = None, None, "unavailable"
        else:
            score = evaluator.score(allocation)
            actual = {k: v for k, v in score["fixed"].items() if k != "rows"}
            actual["achieved_fraction"] = actual["S_final"] / denom
            success = float(np.mean(np.asarray(score["replay_values"]["S_final"]) >= threshold))
            state = "target_met" if actual["S_final"] >= threshold else "realized_shortfall"
        result[f"{prefix}fixed"] = actual
        result[f"{prefix}replay_success_rate"] = success
        result[f"{prefix}realized_state"] = state
        result[f"{prefix}total_cost"] = None if cost is None else base_and_pilot + cost
    return result


def _evaluate_replanning(
    rounds: Sequence[Mapping], passes: np.ndarray, labels: Sequence[str], design: _Design
) -> dict:
    if not rounds:
        return {"status": "not_run", "n": 0, "strategies": {}}
    differences = {strategy: [] for strategy in STRATEGIES}
    rows = np.arange(len(labels))
    m0 = design.reserve_base
    for record, sampled in zip(rounds, passes):
        for plan in record["plans"]:
            n_final = [m0 + plan["b_by_label"][lid] for lid in labels]
            n_uniform = [m0 + plan["uniform_b_by_label"][lid] for lid in labels]
            delta = int(sampled[rows, n_final].sum()) - int(sampled[rows, n_uniform].sum())
            differences[plan["strategy"]].append(delta)
    results = {}
    for name, diffs in differences.items():
        delta = np.asarray(diffs)
        results[name] = {
            "paired_vs_uniform": _summary(delta),
            "positive": float(np.mean(delta > 0)),
            "zero": float(np.mean(delta == 0)),
            "negative": float(np.mean(delta < 0)),
        }
    return {"status": "complete", "n": len(rounds), "strategies": results, "paired_values": differences}


def _evaluate_decisions(
    committed: Mapping,
    design: _Design,
    eligible: list[str],
    labels: list[str],
    ks: np.ndarray,
    primary: np.ndarray,
    reserve_passes: np.ndarray,
    replan_passes: np.ndarray,
    finite_reserve: np.ndarray,
) -> dict:
    evaluator = _ReserveEvaluator(eligible, labels, design, ks, primary, reserve_passes, finite_reserve, {})
    plans = []
    for row in committed["plans"]:
        score = evaluator.score(row["b_by_label"])
        uniform_score = evaluator.score(row["uniform_b_by_label"])
        plans.append({
            **row,
            **score,
            "confirmation_phase": "primary",
            "confirmation_replicate": 0,
            "paired_vs_uniform": _paired_decisions(score, uniform_score, row["actual_extra_cost"]),
        })
    result = {
        "main_budget": committed["main_budget"],
        "plans": plans,
        "inverse": [_score_inverse(row, evaluator) for row in committed["inverse"]],
        "replan": _evaluate_replanning(committed["replan_rounds"], replan_passes, eligible, design),
    }
    return result


def evaluate_panel(
    dataset_lock: Mapping,
    commitment: Mapping,
    target_scores: Mapping[str, ScoreRow],
    reserve_scores: Mapping[str, ScoreRow],
) -> dict:
    """Score a verified commitment against the evaluator's independent hidden roles."""
    settings = verify_commitment(dataset_lock, commitment)
    view = build_pilot_view(dataset_lock)
    labels, _, names, pilot_inventory = _projection_metadata(view)
    eligible = list(pilot_inventory)
    target_inventory = _hidden_inventory(dataset_lock, eligible, "target")
    reserve_inventory = _hidden_inventory(dataset_lock, eligible, "reserve")
    inventories = {"pilot": pilot_inventory, "target": target_inventory, "reserve": reserve_inventory}
    role_keys = [{i for ids in inventory.values() for i in ids} for inventory in inventories.values()]
    if len(set.union(*role_keys)) != sum(map(len, role_keys)):
        raise ValueError("locked role inventories overlap")
    if sum(map(len, role_keys)) != dataset_lock["totals"]["capped_inventory"]:
        raise ValueError("locked inventory count disagrees with dataset totals")
    target_hits = _role_hits(target_inventory, target_scores, names, "target")
    reserve_hits = _role_hits(reserve_inventory, reserve_scores, names, "reserve")
    dataset_id = view["dataset_id"]

    target_primary = _prefix_counts(
        dataset_id, target_inventory, target_hits, role="target", phase="primary",
        replicates=range(1), max_n=24, root_seed=settings.root_seed,
    )[0]
    target_ref = _prefix_counts(
        dataset_id, target_inventory, target_hits, role="target", phase="target_reference",
        replicates=range(1, settings.paired_repeats + 1), max_n=24, root_seed=settings.root_seed,
    )
    target_draws = _prefix_counts(
        dataset_id, target_inventory, target_hits, role="target", phase="target_draw",
        replicates=range(1, settings.repeated_pilot + 1), max_n=24, root_seed=settings.root_seed,
    )
    reserve_primary = _prefix_counts(
        dataset_id, reserve_inventory, reserve_hits, role="reserve", phase="primary",
        replicates=range(1), max_n=24, root_seed=settings.root_seed,
    )[0]
    ks = np.asarray(_thresholds(len(labels)))
    reserve_replays = _prefix_counts(
        dataset_id, reserve_inventory, reserve_hits, role="reserve", phase="reserve_replay",
        replicates=range(1, settings.paired_repeats + 1), max_n=24, root_seed=settings.root_seed,
    ) >= ks
    reserve_replans = _prefix_counts(
        dataset_id, reserve_inventory, reserve_hits, role="reserve", phase="reserve_replan",
        replicates=range(1, settings.repeated_d_replan + 1), max_n=24, root_seed=settings.root_seed,
    ) >= ks
    finite_reserve = np.zeros((len(eligible), 25))
    for n, values in _finite_passes(reserve_hits, ks.tolist(), range(6, 25)).items():
        finite_reserve[:, n] = values
    rows = {row["label_id"]: row for row in dataset_lock["label_rows"]}
    capacities = {
        role: {
            "distinct_group_slots": sum(rows[label][role] for label in labels),
            "inventory": sum(len(ids) for ids in inventories[role].values()),
        }
        for role in ROLES
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "status": "complete",
        "dataset_id": dataset_id,
        "model_id": commitment["model_id"],
        "view": VIEW,
        "dataset_lock_hash": view["dataset_lock_hash"],
        "commitment_sha256": commitment["sha256"],
        "settings": asdict(settings),
        "k_full": len(labels),
        "k_eligible": len(eligible),
        "capacities": capacities,
        "M01": commitment["M01"],
        "E01": {
            design_id: _evaluate_estimation(
                commitment["E01"][design_id], target_hits, target_primary, target_ref, target_draws, len(labels)
            )
            for design_id in DESIGNS
        },
        "D01": {
            design_id: _evaluate_decisions(
                commitment["D01"][design_id], design, eligible, labels, ks, reserve_primary,
                reserve_replays, reserve_replans, finite_reserve,
            )
            for design_id, design in DESIGNS.items()
        },
    }



def target_primary_scores(
    dataset_lock: Mapping, target_scores: Mapping[str, ScoreRow], *,
    settings: AnalysisSettings | None = None,
) -> dict:
    """Evaluator-only Target12 predictions for same-class error-edge validation."""
    settings = AnalysisSettings() if settings is None else settings
    view = build_pilot_view(dataset_lock)
    _, _, names, pilot_inventory = _projection_metadata(view)
    inventory = _hidden_inventory(dataset_lock, list(pilot_inventory), "target")
    _role_hits(inventory, target_scores, names, "target")
    items = _primary_role_items(view["dataset_id"], inventory, settings.root_seed, "target")
    gold = {iid: label for label, ids in items.items() for iid in ids}
    return {
        "gold_by_instance": gold,
        "predictions_by_instance": {iid: names.get(target_scores[iid].parsed_label) for iid in gold},
    }


def reserve_response_curves(
    dataset_lock: Mapping, reserve_scores: Mapping[str, ScoreRow], *,
    model_id: str, settings: AnalysisSettings | None = None, kind: str = "replay",
) -> dict[tuple[str, str, str], tuple[float, ...]]:
    """Evaluator-only paired class net responses at each primary12 extra count."""
    if kind not in {"replay", "exact_pool", "primary"}:
        raise ValueError("unknown Reserve response kind")
    settings = AnalysisSettings() if settings is None else settings
    view = build_pilot_view(dataset_lock)
    labels, _, names, pilot_inventory = _projection_metadata(view)
    inventory = _hidden_inventory(dataset_lock, list(pilot_inventory), "reserve")
    scored = _role_hits(inventory, reserve_scores, names, "reserve")
    dataset_id = view["dataset_id"]
    ks = _thresholds(len(labels))
    if kind == "exact_pool":
        means = np.column_stack(list(_finite_passes(scored, ks, range(12, 25)).values()))
    else:
        phase = "primary" if kind == "primary" else "reserve_replay"
        replicates = range(1) if kind == "primary" else range(1, settings.paired_repeats + 1)
        counts = _prefix_counts(
            dataset_id, inventory, scored, role="reserve", phase=phase, replicates=replicates,
            max_n=24, root_seed=settings.root_seed,
        )
        means = (counts[:, :, 12:] >= np.asarray(ks[12:])).mean(axis=0)
    gains = means[:, 1:] - means[:, :1]
    return {(dataset_id, model_id, lid): tuple(gain.tolist()) for lid, gain in zip(inventory, gains)}


def _pick(mapping: Mapping, keys: str) -> dict:
    return {key: mapping[key] for key in keys.split()}


def release_panel(result: Mapping) -> dict:
    """Produce report inputs using an allowlist of aggregate result fields."""
    if result.get("status") != "complete" or result.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("only complete analysis cells using the current schema can be released")
    release = _pick(
        result,
        "schema_version protocol_version status dataset_id model_id view dataset_lock_hash "
        "commitment_sha256 settings k_full k_eligible capacities",
    )
    m01 = result["M01"]
    release["M01"] = {
        key: _pick(
            m01[key],
            "n k_full k_eligible s_obs s_over_k s_over_k_e k_e_over_k macro_recall "
            "correct_count item_count invalid_count infrastructure_failed k_star phase replicate is_formal_list",
        )
        for key in DESIGNS
    }
    release["M01"]["compare_6_12"] = m01["compare_6_12"]
    release["E01"] = {}
    release["D01"] = {}
    for design in DESIGNS:
        e01 = result["E01"][design]
        e = _pick(e01, "pilot_n target_ns reference increment_reference repeated repeated_comparisons")
        e["fixed"] = {
            name: {
                **_pick(record, "status increment"),
                "by_n": {n: _pick(row, "predicted_count predicted_share error_classes error_pp one_draw_pi brier")
                         for n, row in record["by_n"].items()},
                **({"fit": record["fit"]} if "fit" in record else {}),
            }
            for name, record in e01["fixed"].items()
        }
        release["E01"][design] = e
        d01 = result["D01"][design]
        d = {"main_budget": d01["main_budget"], "plans": [], "inverse": []}
        for row in d01["plans"]:
            d["plans"].append({
                **_pick(
                    row,
                    "strategy cost_mode budget_cap actual_extra_cost pilot_cost base_cost total_cost "
                    "pilot_replicate confirmation_phase confirmation_replicate is_formal_list "
                    "sha256 predicted finite replay paired_vs_uniform",
                ),
                "fixed": _pick(row["fixed"], "S_base S_final new lost net net_per_extra"),
            })
        for row in d01["inverse"]:
            d["inverse"].append(_pick(
                row,
                "denominator denominator_count target_fraction target_count structural_count state budget "
                "predicted_count max_predicted_count uniform_state uniform_budget uniform_predicted_count sha256 "
                "fixed replay_success_rate realized_state total_cost same_cost_uniform_fixed "
                "same_cost_uniform_replay_success_rate same_cost_uniform_realized_state same_cost_uniform_total_cost "
                "uniform_fixed uniform_replay_success_rate uniform_realized_state uniform_total_cost",
            ))
        d["replan"] = _pick(d01["replan"], "status n strategies")
        release["D01"][design] = d
    return release
