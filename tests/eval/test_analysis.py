import copy
import hashlib
import json

import pytest

from per_class_cert.locks import canonical_json
from per_class_cert.scoring import ScoreRow, infrastructure_failed


def _analysis():
    from per_class_cert.eval import analysis

    return analysis


def _lock():
    labels = [
        {"label_id": "alpha", "canonical_name": "Alpha", "eligible": True, "k_full_member": True},
        {"label_id": "beta", "canonical_name": "Beta", "eligible": True, "k_full_member": True},
        {"label_id": "rare", "canonical_name": "Rare", "eligible": False, "k_full_member": True},
        {"label_id": "none", "canonical_name": "None", "eligible": False, "k_full_member": True},
        {"label_id": "audit", "canonical_name": "Audit", "eligible": False, "k_full_member": False},
    ]
    sizes = {"pilot": 12, "target": 24, "reserve": 24}
    inventory = {
        role: {label: [f"{role}:{label}:{i}" for i in range(n)] for label in ("alpha", "beta")}
        for role, n in sizes.items()
    }
    rows = []
    for label in labels:
        lid = label["label_id"]
        counts = sizes if label["eligible"] else {key: int(lid == "rare") for key in sizes}
        rows.append({
            "label_id": lid,
            "single_instances": sum(counts.values()),
            "eligible": label["eligible"],
            **counts,
            **{f"cap_{role}": n for role, n in counts.items()},
            "capped_total": sum(counts.values()) if label["eligible"] else 0,
        })
    lock = {
        "dataset_id": "fixture",
        "official_split": "official_train",
        "label_registry": labels,
        "label_rows": rows,
        "inventory": inventory,
        "totals": {"k_full": 4, "k_eligible": 2, "capped_inventory": 120},
    }
    lock["dataset_lock_hash"] = hashlib.sha256(canonical_json(lock).encode("utf-8")).hexdigest()
    return lock


def _score_role(lock, role, passing_label):
    scores = {}
    for label, ids in lock["inventory"][role].items():
        for item_id in ids:
            if label == passing_label:
                scores[item_id] = ScoreRow("hit", True, label.title(), None)
            else:
                scores[item_id] = ScoreRow("invalid", False, None, "invalid_json")
    return scores


def _prepare():
    a = _analysis()
    lock = _lock()
    pilot = _score_role(lock, "pilot", "alpha")
    settings = a.AnalysisSettings(paired_repeats=3, repeated_pilot=2, repeated_d_replan=1)
    return a, lock, pilot, settings


def test_pilot_projection_seals_without_hidden_data_and_validates_role_keys():
    a, lock, pilot, settings = _prepare()
    view = a.build_pilot_view(lock)
    view_json = canonical_json(view)
    assert "reserve:" not in view_json and "target:" not in view_json
    assert '"cap_target"' not in view_json and '"label_rows"' not in view_json
    with pytest.raises(ValueError, match="Pilot projection"):
        a.commit_panel(lock, pilot, model_id="test", settings=settings)
    with pytest.raises(ValueError, match="pilot"):
        a.commit_panel(view, {**pilot, "reserve:cover": ScoreRow("miss", False, "Beta", None)},
                       model_id="test", settings=settings)
    commit = a.commit_panel(view, pilot, model_id="test", settings=settings)
    assert commit["sha256"] == a.commit_panel(
        view, dict(reversed(list(pilot.items()))), model_id="test", settings=settings
    )["sha256"]
    primary = commit["M01"]["primary12"]
    assert (primary["k_full"], primary["k_eligible"], primary["s_obs"]) == (4, 2, 1)
    assert (primary["s_over_k"], primary["s_over_k_e"], primary["k_e_over_k"]) == (0.25, 0.5, 0.5)
    assert (primary["correct_count"], primary["item_count"], primary["invalid_count"]) == (12, 24, 12)
    rows = {row["label_id"]: row for row in primary["rows"]}
    assert rows["rare"]["status"] == "capacity_insufficient" and rows["rare"]["m"] == 0
    assert rows["none"]["status"] == "zero_support" and rows["none"]["recall"] is None
    assert commit["M01"]["low6"]["s_obs"] == 1
    assert commit["pilot_primary_scores"]["gold_by_instance"].keys() == pilot.keys()


def test_hidden_evaluation_uses_nested_independent_prefixes_and_separates_cost_modes():
    a, lock, pilot, settings = _prepare()
    commit = a.commit_panel(a.build_pilot_view(lock), pilot, model_id="test", settings=settings)
    target = _score_role(lock, "target", "beta")
    reserve = _score_role(lock, "reserve", "beta")
    result = a.evaluate_panel(lock, json.loads(canonical_json(commit)), target, reserve)
    assert result["commitment_sha256"] == commit["sha256"]
    assert result["status"] == "complete"
    assert result["capacities"]["target"] == {"distinct_group_slots": 49, "inventory": 48}
    e = result["E01"]["primary12"]
    ref = e["reference"]["24"]
    assert ref["count"] == ref["primary_count"] == ref["replay"]["mean"] == 1
    assert ref["replay"]["n"] == 3
    assert e["fixed"]["tier3"]["by_n"]["24"]["brier"] == 1
    assert e["fixed"]["no_change"]["increment"]["error_classes"] == 0
    assert e["repeated"]["tier3"]["by_n"]["24"]["n"] == 2
    d = result["D01"]["primary12"]
    formal = [row for row in d["plans"] if row["is_formal_list"]]
    assert len(formal) == 1
    plan = formal[0]
    assert (plan["strategy"], plan["cost_mode"], plan["actual_extra_cost"]) == (
        "continuous_dp", "exact_cost", 12
    )
    assert (plan["pilot_cost"], plan["base_cost"], plan["total_cost"]) == (24, 24, 60)
    assert plan["fixed"]["S_base"] == plan["fixed"]["S_final"] == 1
    assert plan["fixed"]["rows"]["alpha"]["base_hits"] == 0
    assert plan["fixed"]["rows"]["alpha"]["final_hits"] == 0
    assert plan["fixed"]["rows"]["beta"]["base_hits"] == 12
    assert plan["paired_vs_uniform"]["replay"]["mean"] == 0
    assert d["replan"]["n"] == 1
    caps = [row for row in d["plans"] if row["cost_mode"] == "budget_cap" and row["budget_cap"] == 12]
    assert caps and caps[0]["actual_extra_cost"] < 12
    assert caps[0]["paired_vs_uniform"]["actual_extra_cost"] == caps[0]["actual_extra_cost"]
    inverse = {(row["denominator"], row["target_fraction"]): row for row in d["inverse"]}
    assert inverse[("K_full", 0.25)]["budget"] == 0
    assert inverse[("K_full", 0.25)]["replay_success_rate"] == 1
    assert inverse[("K_full", 0.75)]["state"] == "structurally_unreachable"

    report = a.release_panel(result)
    serialized = canonical_json(report)
    assert '"alpha"' not in serialized and '"beta"' not in serialized
    assert "reserve:" not in serialized and "pilot:" not in serialized
    assert '"rows"' not in serialized


def test_missing_terminal_scores_and_modified_commitment_fail_closed():
    a, lock, pilot, settings = _prepare()
    commit = a.commit_panel(a.build_pilot_view(lock), pilot, model_id="test", settings=settings)
    target = _score_role(lock, "target", "beta")
    reserve = _score_role(lock, "reserve", "beta")
    item_id = next(iter(target))
    with pytest.raises(ValueError, match="infrastructure_failed"):
        a.evaluate_panel(lock, commit, {**target, item_id: infrastructure_failed()}, reserve)
    missing = dict(target)
    del missing[item_id]
    with pytest.raises(ValueError, match="target"):
        a.evaluate_panel(lock, commit, missing, reserve)
    modified = copy.deepcopy(commit)
    modified["D01"]["primary12"]["plans"][0]["actual_extra_cost"] = 500
    with pytest.raises(ValueError, match="commitment"):
        a.evaluate_panel(lock, modified, target, reserve)


def _alternating_scores(lock, role):
    scores = {}
    for label, ids in lock["inventory"][role].items():
        for i, iid in enumerate(ids):
            scores[iid] = (
                ScoreRow("hit", True, label.title(), None)
                if (i + (label == "beta")) % 3 == 0
                else ScoreRow("invalid", False, None, "invalid_json")
            )
    return scores


def test_undefined_beta_is_explicit_in_all_and_shared_defined_estimates():
    a, lock, _, settings = _prepare()
    pilot = _alternating_scores(lock, "pilot")
    commit = a.commit_panel(a.build_pilot_view(lock), pilot, model_id="test", settings=settings)
    target = _score_role(lock, "target", "beta")
    reserve = _score_role(lock, "reserve", "beta")
    e = a.release_panel(a.evaluate_panel(lock, commit, target, reserve))["E01"]["primary12"]
    assert e["fixed"]["tier2"]["by_n"]["24"]["predicted_count"] is None
    assert e["repeated"]["tier2"]["fit_rate"] == 0
    assert e["repeated"]["tier2"]["by_n"]["24"]["undefined"] == 2
    assert e["repeated"]["tier3"]["by_n"]["24"]["n"] == 2
    shared = e["repeated_comparisons"]["tier2__tier3"]
    assert shared["n"] == 0
    assert shared["by_n"]["24"]["left"]["mae"] is None
    assert shared["by_n"]["24"]["right"]["mae"] is None
    assert e["repeated_comparisons"]["tier1__tier3"]["n"] == 2


def test_independent_replays_equal_protocol_reference_with_nontrivial_hits():
    from per_class_cert.eval.replay import final_and_base, prefix_pass
    from per_class_cert.stats.binomial import k_star, tau

    a, lock, pilot, settings = _prepare()
    target = _alternating_scores(lock, "target")
    reserve = _alternating_scores(lock, "reserve")
    commit = a.commit_panel(a.build_pilot_view(lock), pilot, model_id="test", settings=settings)
    result = a.evaluate_panel(lock, commit, target, reserve)
    reserve_ids = lock["inventory"]["reserve"]
    plan = next(row for row in result["D01"]["primary12"]["plans"] if row["is_formal_list"])
    alpha = 0.025 / 4
    base = {label: k_star(12, tau(), alpha) for label in reserve_ids}
    final = {
        label: k_star(12 + plan["b_by_label"][label], tau(), alpha)
        for label in reserve_ids
    }
    n_res = range(1, settings.paired_repeats + 1)
    replay = [
        final_and_base(
            reserve_ids, {iid: s.hit for iid, s in reserve.items()},
            {label: plan["b_by_label"][label] for label in reserve_ids},
            m0=12, k_final_by_label=final, k_base_by_label=base, root_seed=settings.root_seed,
            phase="reserve_replay", dataset_id="fixture", role="reserve", replicate=rep,
        )
        for rep in n_res
    ]
    for field in ("S_final", "S_base", "net", "new", "lost"):
        assert plan["replay_values"][field] == [r[field] for r in replay]

    target_ids = lock["inventory"]["target"]
    expected = prefix_pass(
        target_ids, {iid: s.hit for iid, s in target.items()},
        dict.fromkeys(target_ids, 12), base,
        root_seed=settings.root_seed, phase="target_draw", dataset_id="fixture", role="target", replicate=1,
    )
    assert result["E01"]["primary12"]["rounds"][0]["target_draw_counts"]["12"] == sum(
        r.passed for r in expected.values()
    )
    primary = a.target_primary_scores(lock, target, settings=settings)
    assert len(primary["gold_by_instance"]) == 24
    assert all(i.startswith("target:") for i in primary["gold_by_instance"])
    for kind in ("replay", "exact_pool", "primary"):
        curves = a.reserve_response_curves(lock, reserve, model_id="test", settings=settings, kind=kind)
        assert set(curves) == {("fixture", "test", "alpha"), ("fixture", "test", "beta")}
        assert all(len(values) == 12 for values in curves.values())


def test_rehashed_committed_decision_still_rejects_a_different_uniform_peer():
    a, lock, pilot, settings = _prepare()
    commit = a.commit_panel(a.build_pilot_view(lock), pilot, model_id="test", settings=settings)
    plans = commit["D01"]["primary12"]["plans"]
    plan = next(row for row in plans if row["actual_extra_cost"] == 12)
    plan["uniform_b_by_label"].update(alpha=12, beta=0)
    plan["sha256"] = hashlib.sha256(canonical_json({k: v for k, v in plan.items() if k != "sha256"}).encode()).hexdigest()
    commit["sha256"] = hashlib.sha256(
        canonical_json({k: v for k, v in commit.items() if k != "sha256"}).encode()
    ).hexdigest()
    with pytest.raises(ValueError, match="uniform"):
        a.verify_commitment(lock, commit)


def test_reusable_decision_frontier_matches_exhaustive_lexicographic_optima():
    from itertools import product

    import numpy as np

    from per_class_cert.stats.decision import DecisionFrontier

    utility = np.asarray([[1.0, 0.25, 0.5], [0.5, 0.75, 1.0], [0.5, 0.75, 1.0]])
    frontier = DecisionFrontier(utility, cap=2)
    enumerated = [
        (sum(float(utility[i, b]) for i, b in enumerate(allocation)), sum(allocation), allocation)
        for allocation in product(range(3), repeat=3)
    ]
    for budget in range(7):
        exact = min((x for x in enumerated if x[1] == budget), key=lambda x: (-x[0], x[2]))
        cap = min((x for x in enumerated if x[1] <= budget), key=lambda x: (-x[0], x[1], x[2]))
        assert frontier.values()[budget] == exact[0]
        assert frontier.exact(budget).b == exact[2]
        assert frontier.under_cap(budget).b == cap[2]
