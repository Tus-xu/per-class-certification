from dataclasses import replace

import pytest

from per_class_cert.eval.triage import (
    DEVELOPMENT_DATASETS,
    MODEL_IDS,
    PilotFeature,
    build_pilot_features,
    classify_eta,
    classify_word,
    evaluate_validation,
    fit_triage,
    freeze_validation,
)


def _feature(**changes):
    row = PilotFeature(
        dataset_id="CLINC150",
        model_id="Model01",
        label_id="example",
        m=12,
        c=2,
        certified=False,
        n_predicted=6,
        kappa=0.6,
        pi=0.5,
        other_models_zero_fraction=0.0,
        plugin_g12=0.2,
        plugin_delta=(0.003,) + (0.0,) * 11,
    )
    return replace(row, **changes)


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"m": 0, "c": 0, "n_predicted": 1}, "no_support"),
        ({"c": 0, "n_predicted": 0, "other_models_zero_fraction": 1.0}, "0"),
        ({"c": 0, "other_models_zero_fraction": 1.0}, "1a"),
        ({"c": 0, "other_models_zero_fraction": 2 / 3}, "1b"),
        ({"c": 0, "other_models_zero_fraction": None}, "1"),
        ({"kappa": 0.5001}, "2a"),
        ({"kappa": 0.5}, "2b"),
        ({"kappa": None}, "2"),
        ({"certified": True, "pi": 1.5}, "3"),
        ({"certified": True, "pi": 2.0}, "4a"),
        ({"certified": True, "pi": 25 / 12}, "4b"),
        ({"certified": True, "pi": None}, "passed"),
        ({"c": None, "status": "infrastructure_incomplete"}, "unavailable"),
    ],
)
def test_word_priorities_and_missing_evidence(changes, expected):
    assert classify_word(_feature(**changes)) == expected


def test_eta_threshold_varies_with_gain_without_changing_word_definition():
    row = _feature()
    assert classify_word(row) == "2a"
    assert classify_eta(row, 0.002) == "2a"
    assert classify_eta(row, 0.005) == "2b"


def test_pilot_features_preserve_legal_flows_invalid_and_full_label_map():
    gold = {
        **{f"a{i}": "a" for i in range(12)},
        **{f"b{i}": "b" for i in range(12)},
    }
    model = dict(zip(gold, ["a"] * 2 + ["b"] * 6 + ["u"] * 2 + [None] * 2 + ["b"] * 9 + ["a"] * 3))
    peer_zero = {**model, "a0": "b", "a1": None}
    models = dict(zip(MODEL_IDS, (model, peer_zero, peer_zero, model)))

    rows = build_pilot_features("CLINC150", ["u", "b", "a"], gold, models)
    a, b, unsupported = [r for r in rows if r.model_id == "Model01"]

    assert (a.label_id, b.label_id, unsupported.label_id) == ("a", "b", "u")
    assert (a.m, a.c, a.n_predicted) == (12, 2, 5)
    assert (a.inbound_errors, a.outbound_errors, a.invalid_count) == (3, 8, 2)
    assert (a.kappa, a.pi, a.precision) == pytest.approx((1.0, 5 / 12, 2 / 5))
    assert a.other_models_zero_fraction == pytest.approx(2 / 3)
    assert a.top3 == ("b", "u")
    assert unsupported.n_predicted == 2
    assert unsupported.inbound_errors == 2
    assert unsupported.m == 0
    assert unsupported.pi is None
    assert classify_word(unsupported) == "no_support"
    assert len(a.plugin_delta) == 12


def test_missing_pilot_terminal_row_is_neither_invalid_nor_a_cross_model_zero():
    gold = {f"a{i}": "a" for i in range(12)}
    complete = {iid: None for iid in gold}
    incomplete = {iid: None for iid in gold if iid != "a0"}
    rows = build_pilot_features(
        "CLINC150", ["a", "b"], gold,
        dict(zip(MODEL_IDS, (complete, incomplete, complete, complete))),
    )

    a = next(r for r in rows if r.model_id == "Model01" and r.label_id == "a")
    missing = next(r for r in rows if r.model_id == "Model02" and r.label_id == "a")
    assert (a.c, a.invalid_count, a.kappa, a.no_error) == (0, 12, 0.0, True)
    assert a.other_models_zero_fraction is None
    assert classify_word(a) == "0"
    assert missing.invalid_count is None
    assert classify_word(missing) == "unavailable"


def _cohort(dataset_ids, labels_per_type):
    return tuple(
        _feature(
            dataset_id=dataset_id, model_id=model_id, label_id=f"{group}_{class_i}",
            kappa=0.25 if high else 0.75,
            plugin_delta=((0.007 if high else 0.003),) + (0.0,) * 11,
        )
        for dataset_id in dataset_ids
        for high, group in ((True, "higher"), (False, "lower"))
        for class_i in range(labels_per_type)
        for model_id in MODEL_IDS
    )


def _development_inputs():
    rows = _cohort(DEVELOPMENT_DATASETS, 3)
    outcomes = {
        row.key: ((0.4 if row.label_id.startswith("higher") else -0.1),) * 12
        for row in rows
    }
    return rows, outcomes


def test_fit_uses_development_only_and_selects_eta_on_held_out_development_datasets():
    development, outcomes = _development_inputs()
    fitted = fit_triage(development, outcomes)
    assert fitted.eta_threshold == 0.005
    assert fitted.tree_leaf_limit == 2
    assert len(fitted.tree) == 2
    foreign = _feature(dataset_id="MASSIVE_enUS")
    with pytest.raises(ValueError, match="development"):
        fit_triage(development + (foreign,), outcomes)
    with pytest.raises(ValueError, match="development"):
        fit_triage(development, {**outcomes, foreign.key: (0.0,) * 12})


def test_frozen_validation_is_reproducible_and_keeps_unsupported_labels_and_exact_cost():
    development, dev_outcomes = _development_inputs()
    fitted = fit_triage(development, dev_outcomes)
    pilots = _cohort(("MASSIVE_enUS", "redocred", "maven"), 1)
    pilots += tuple(
        _feature(dataset_id=d, model_id=m, label_id="unsupported", m=0, c=0)
        for d in ("MASSIVE_enUS", "redocred", "maven")
        for m in MODEL_IDS
    )
    frozen = freeze_validation(fitted, pilots)
    assert frozen.sha256 == freeze_validation(fitted, tuple(reversed(pilots))).sha256
    assert {cell.strategy for cell in frozen.cells} == {
        "word_kappa", "eta_sensitivity", "rule_tree", "continuous",
    }
    for cell in frozen.cells:
        assert cell.budget == 12
        assert sum(row.b for row in cell.rows) == 12
        assert cell.rows[-1].label_id == "unsupported"
        assert cell.rows[-1].b == 0
        assert cell.rows[-1].prediction is None

    word = next(cell for cell in frozen.cells if cell.strategy == "word_kappa")
    eta = next(cell for cell in frozen.cells if cell.strategy == "eta_sensitivity")
    assert word.rows[0].type_id == "2b"
    assert eta.rows[0].type_id == "2a"
    assert word.rows[0].prediction == pytest.approx((0.4,) * 12)
    assert eta.rows[0].prediction == pytest.approx((0.4,) * 12)


def test_validation_outcomes_score_frozen_choices_and_use_source_family_support():
    development, dev_outcomes = _development_inputs()
    pilots = _cohort(("redocred", "maven"), 1)
    frozen = freeze_validation(fit_triage(development, dev_outcomes), pilots)
    outcomes = {
        row.key: ((0.4 if row.label_id.startswith("higher") else -0.1),) * 12
        for row in pilots
    }

    first = evaluate_validation(frozen, outcomes, expected_sha256=frozen.sha256)
    word = first["strategies"]["word_kappa"]
    assert word["mae"] == pytest.approx(0.0)
    assert word["direction_agreement"] == pytest.approx(1.0)
    assert word["types"][0]["n_dataset_classes"] == 2
    assert word["types"][0]["n_source_families"] == 1
    assert word["types"][0]["status"] == "descriptive_only"
    assert {p["budget"] for p in word["panels"]} == {12}

    mutated = {k: (0.0,) * 12 for k in outcomes}
    second = evaluate_validation(frozen, mutated, expected_sha256=frozen.sha256)
    assert second["plan_sha256"] == first["plan_sha256"]
    assert second["strategies"]["word_kappa"]["mae"] == pytest.approx(0.25)
    with pytest.raises(ValueError, match="seal"):
        evaluate_validation(frozen, outcomes, expected_sha256="0" * 64)


def test_unseen_word_type_uses_plugin_without_losing_its_type():
    development, dev_outcomes = _development_inputs()
    fitted = fit_triage(development, dev_outcomes)
    passing = _feature(dataset_id="MASSIVE_enUS", certified=True, pi=2.2)
    frozen = freeze_validation(fitted, (passing,))
    word = next(cell for cell in frozen.cells if cell.strategy == "word_kappa")
    row = word.rows[0]
    assert row.b == 6
    assert row.type_id == "4b"
    assert row.fallback
    assert row.prediction == passing.plugin_delta

    report = evaluate_validation(frozen, {}, expected_sha256=frozen.sha256)
    assert report["strategies"]["word_kappa"]["mae"] is None
    assert report["strategies"]["word_kappa"]["panels"][0]["net_expected"] is None


def test_worker_payload_roundtrips_to_seal_verified_evaluator_and_rejects_extra_inputs():
    from dataclasses import asdict
    import json

    from per_class_cert.eval import triage

    dev_rows, dev_outcomes = _development_inputs()
    validation = _cohort(("MASSIVE_enUS",), 1)
    worker_input = {
        "development": [asdict(row) for row in dev_rows],
        "development_outcomes": [
            {"dataset_id": d, "model_id": m, "label_id": label, "delta": curve}
            for (d, m, label), curve in dev_outcomes.items()
        ],
        "validation": [asdict(row) for row in validation],
    }

    plan_bundle = triage.plan_validation_payload(json.loads(json.dumps(worker_input)))
    roundtrip = json.loads(json.dumps(plan_bundle))
    frozen = triage.frozen_validation_from_payload(
        roundtrip["plan"], expected_sha256=roundtrip["plan_sha256"],
    )
    assert frozen.sha256 == roundtrip["plan_sha256"]
    assert frozen.fit_sha256 == roundtrip["fit_sha256"]
    assert frozen.cells[0].budget == 12
    with pytest.raises(ValueError, match="worker payload"):
        triage.plan_validation_payload({**worker_input, "validation_outcomes": []})

    corrupted_plan = roundtrip["plan"]
    corrupted_plan["cells"][0]["rows"][0]["b"] += 1
    with pytest.raises(ValueError, match="seal"):
        triage.frozen_validation_from_payload(corrupted_plan, expected_sha256=frozen.sha256)


def test_error_priorities_are_frozen_before_independent_legally_scored_target():
    from per_class_cert.eval import triage

    development, outcomes = _development_inputs()
    labels = [f"label_{i:02}" for i in range(12)]
    dataset = "MASSIVE_enUS"
    top3 = {0: (labels[11],), 10: (labels[0],), 11: (labels[0],)}
    pilot = tuple(
        _feature(
            dataset_id=dataset, label_id=label,
            pi=2.1 if i == 11 else 0.5, kappa=0.6 if i in (10, 11) else 0.25,
            inbound_errors=12 - i, outbound_errors=4,
            top3=top3.get(i, ()),
        )
        for i, label in enumerate(labels)
    ) + (_feature(dataset_id=dataset, label_id="unsupported", m=0, c=0),)
    fitted = fit_triage(development, outcomes)
    frozen = freeze_validation(fitted, pilot)
    selection = {s.strategy: s for s in frozen.error_plans[0].selections}
    assert selection["candidate_priority"].labels == (labels[11], labels[10], *labels[:8])
    assert selection["pilot_legal_error"].labels == tuple(labels[:10])

    gold = {f"{label}-{j}": label for label in labels for j in range(12)}
    target = {
        **gold,
        f"{labels[11]}-0": labels[0],
        f"{labels[10]}-0": labels[9],
        f"{labels[9]}-0": labels[11],
        f"{labels[9]}-1": "unsupported",
        f"{labels[8]}-0": None,
    }
    evaluated = triage.evaluate_error_investigation(
        frozen, {(dataset, "Model01"): triage.TargetPanel(gold, target)},
        expected_sha256=frozen.sha256,
    )
    panel = evaluated["panels"][0]
    assert evaluated["status"] == "scored"
    assert panel["target_legal_errors"] == 4
    assert panel["target_invalid_count"] == 1
    candidate = panel["strategies"]["candidate_priority"]
    assert candidate["inbound_count"] == 2
    assert candidate["outbound_count"] == 2
    assert candidate["inbound_coverage"] == pytest.approx(0.5)
    assert candidate["outbound_coverage"] == pytest.approx(0.5)
    assert candidate["pilot_top3_edges"] == 3
    assert candidate["recurrent_edges"] == 1
    assert candidate["edge_recurrence"] == pytest.approx(1 / 3)


def test_error_recurrence_and_coverage_are_na_without_legal_target_errors():
    from per_class_cert.eval import triage

    development, outcomes = _development_inputs()
    dataset = "MASSIVE_enUS"
    row = _feature(dataset_id=dataset, label_id="a", inbound_errors=0, outbound_errors=1, top3=("b",))
    unsupported = _feature(dataset_id=dataset, label_id="b", m=0, c=0)
    frozen = freeze_validation(fit_triage(development, outcomes), (row, unsupported))
    gold = {f"a{i}": "a" for i in range(12)}
    target = {iid: None for iid in gold}
    result = evaluate_validation(
        frozen, {}, expected_sha256=frozen.sha256,
        target_panels={(dataset, row.model_id): triage.TargetPanel(gold, target)},
    )
    panel = result["error_investigation"]["panels"][0]
    candidate = panel["strategies"]["candidate_priority"]
    assert panel["target_invalid_count"] == 12
    assert panel["target_legal_errors"] == 0
    assert candidate["inbound_count"] == candidate["outbound_count"] == 0
    assert candidate["inbound_coverage"] is None
    assert candidate["outbound_coverage"] is None
    assert candidate["edge_recurrence"] is None


def test_word_threshold_sensitivity_changes_one_factor_and_keeps_missing_rows():
    from per_class_cert.eval import triage

    base = _feature(dataset_id="MASSIVE_enUS")
    pilot = (
        replace(base, label_id="wrong_labels", kappa=0.45),
        replace(base, label_id="low_pi", certified=True, pi=1.4),
        replace(base, label_id="high_pi", certified=True, pi=1.9),
        replace(base, label_id="missing_pi", certified=True, pi=None),
        replace(base, label_id="unsupported", m=0, c=0),
    )
    changes = {
        (row.factor, row.threshold): row for row in triage.word_threshold_sensitivity(pilot)
    }
    assert len(changes) == 9
    original = {"2b": 1, "3": 1, "4a": 1, "no_support": 1, "passed": 1}
    for factor, threshold, desired in (
        ("kappa", 0.4, {"2a": 1, "3": 1, "4a": 1}),
        ("pi_lower", 1.25, {"2b": 1, "4a": 2}),
        ("pi_upper", 1.75, {"2b": 1, "3": 1, "4b": 1}),
    ):
        row = changes[factor, threshold]
        assert dict(row.original_class_counts) == original
        assert dict(row.class_counts) == {**desired, "no_support": 1, "passed": 1}
        assert (row.n_comparable, row.n_flipped) == (3, 1)
        assert row.flip_rate == pytest.approx(1 / 3)
    assert changes["kappa", 0.5].flip_rate == 0.0

    development, dev_outcomes = _development_inputs()
    frozen = freeze_validation(fit_triage(development, dev_outcomes), pilot)
    summary = evaluate_validation(frozen, {}, expected_sha256=frozen.sha256)
    assert frozen.word_threshold_sensitivity == tuple(changes.values())
    assert summary["word_threshold_sensitivity"][0]["flip_rate"] == pytest.approx(1 / 3)
