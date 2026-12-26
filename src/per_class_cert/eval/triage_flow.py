"""Cross-model D01: assemble development inputs, seal validation, then replay."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Callable

from ..infer.workflow import commit_rows, read_jsonl
from ..rand import derive_seed_u64
from ..roles import permuted_prefix
from ..scoring import ScoreRow
from ..state import StateStore
from .analysis import AnalysisSettings, reserve_response_curves, target_primary_scores
from .triage import (
    DEVELOPMENT_DATASETS, MODEL_IDS, TargetPanel, build_pilot_features, evaluate_validation,
    frozen_validation_from_payload,
)


def pilot_gold(lock: dict, root_seed: int) -> dict[str, str]:
    return {
        instance: label
        for label, inventory in lock["inventory"]["pilot"].items()
        for instance in permuted_prefix(
            inventory,
            derive_seed_u64(root_seed, "primary", lock["dataset_id"], "pilot", label, 0), 12,
        )
    }


def archive_scored(
    store: StateStore, root: Path, run: str, dataset: str,
    roles: dict[str, dict[str, ScoreRow]],
) -> None:
    for role, scores in roles.items():
        commit_rows(store, run, "PRIVATE_SCORES", root, dataset + "_" + role + ".jsonl", [
            {"instance_id": instance, **asdict(row)} for instance, row in sorted(scores.items())
        ])


def read_scored(
    store: StateStore, root: Path, run: str, dataset: str, role: str,
) -> dict[str, ScoreRow]:
    name = dataset + "_" + role + ".jsonl"
    location = root / run / "PRIVATE_SCORES" / name
    if not store.verify_commit(run, "PRIVATE_SCORES", name, location):
        raise ValueError(f"missing evaluator score archive: {dataset}/{role}")
    return {
        row["instance_id"]: ScoreRow(
            row["status"], row["hit"], row["parsed_label"], row["invalid_reason"],
        )
        for row in read_jsonl(location)
    }


def triage_matrix(
    locks: dict, settings: AnalysisSettings, model_runs: dict[str, str],
    store: StateStore, root: Path, aggregate_run: str,
    blind_call: Callable[[str, object], dict],
) -> dict:
    models = tuple(model_runs)
    if not models or len(set(models)) != len(models):
        raise ValueError("triage requires a unique nonempty model scope")
    features = {"development": [], "validation": []}
    dev_curves = []
    for dataset, lock in locks.items():
        gold = pilot_gold(lock, settings.root_seed)
        codes = {
            row["canonical_name"]: row["label_id"] for row in lock["label_registry"]
            if row["k_full_member"]
        }
        predictions = {}
        for model in models:
            scores = read_scored(store, root, model_runs[model], dataset, "pilot")
            predictions[model] = {instance: codes.get(scores[instance].parsed_label) for instance in gold}
        phase = "development" if dataset in DEVELOPMENT_DATASETS else "validation"
        features[phase].extend(asdict(row) for row in build_pilot_features(
            dataset, sorted(codes.values()), gold, predictions, required_models=models
        ))
        if phase == "development":
            for model in models:
                reserve = read_scored(store, root, model_runs[model], dataset, "reserve")
                curves = reserve_response_curves(
                    lock, reserve, model_id=model, settings=settings, kind="exact_pool",
                )
                dev_curves.extend(
                    {"dataset_id": ds, "model_id": model_id, "label_id": label, "delta": curve}
                    for (ds, model_id, label), curve in curves.items()
                )
    location = root / aggregate_run / "TRIAGE_PLAN" / "validation.jsonl"
    if not store.verify_commit(aggregate_run, "TRIAGE_PLAN", location.name, location):
        plan = blind_call("triage", {**features, "development_outcomes": dev_curves})
        commit_rows(store, aggregate_run, "TRIAGE_PLAN", root, location.name, [plan])
    plan, = read_jsonl(location)
    frozen = frozen_validation_from_payload(plan["plan"], expected_sha256=plan["plan_sha256"])
    # Validation outcomes cannot participate in the call that creates the plan.
    validation, primary, target_panels = {}, {}, {}
    for dataset, lock in locks.items():
        if dataset in DEVELOPMENT_DATASETS:
            continue
        for model in models:
            reserve = read_scored(store, root, model_runs[model], dataset, "reserve")
            validation.update(reserve_response_curves(
                lock, reserve, model_id=model, settings=settings, kind="exact_pool",
            ))
            primary.update(reserve_response_curves(
                lock, reserve, model_id=model, settings=settings, kind="primary",
            ))
            target = read_scored(store, root, model_runs[model], dataset, "target")
            target_panels[dataset, model] = TargetPanel(**target_primary_scores(
                lock, target, settings=settings,
            ))
    return evaluate_validation(
        frozen, validation, expected_sha256=plan["plan_sha256"],
        primary_outcomes=primary, target_panels=target_panels,
    )
