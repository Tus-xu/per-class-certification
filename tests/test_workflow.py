import json
import sys
from dataclasses import asdict

import pytest

from per_class_cert.cli import main
from per_class_cert.infer.engine import EngineError
from per_class_cert.infer.workflow import infer_shards
from per_class_cert.private_worker import deny_file_access
from per_class_cert.state import StateError, StateStore
from per_class_cert.workflow import _approval_check, score_requests


class FixtureEngine:
    def __init__(self):
        self.calls = []

    def generate(self, prompts):
        self.calls.append(tuple(prompts))
        return ['{"label":"fixture"}' for _ in prompts]


def test_inference_shards_resume_without_regeneration(tmp_path):
    state = StateStore(tmp_path / "state.db", artifact_root=tmp_path)
    engine = FixtureEngine()
    requests = {"id2": "second", "id1": "first", "id3": "third"}
    files = infer_shards(engine, requests, state, tmp_path, "test", chunk_size=2)
    assert engine.calls == [("first", "second"), ("third",)]
    assert [row["content_request_id"] for file in files
            for row in map(json.loads, file.read_text().splitlines())] == ["id1", "id2", "id3"]
    assert infer_shards(engine, requests, state, tmp_path, "test", chunk_size=2) == files
    assert len(engine.calls) == 2
    files[0].write_text("{}\n", encoding="utf-8")
    with pytest.raises(StateError, match="hash|verification"):
        infer_shards(engine, requests, state, tmp_path, "test", chunk_size=2)
    assert len(engine.calls) == 2


def test_terminal_infrastructure_failure_is_saved_and_blocks_retry(tmp_path):
    class BrokenEngine(FixtureEngine):
        def generate(self, prompts):
            self.calls.append(tuple(prompts))
            raise EngineError("fixture engine error")

    state = StateStore(tmp_path / "state.db", artifact_root=tmp_path)
    engine = BrokenEngine()
    for _ in range(2):
        with pytest.raises(StateError, match="infrastructure_failed"):
            infer_shards(engine, {"id": "text"}, state, tmp_path, "test", chunk_size=1)
    assert len(engine.calls) == 3
    failed = tmp_path / "test" / "INFER_FAILED" / "00000000.jsonl"
    assert "infrastructure_failed" in failed.read_text(encoding="utf-8")


@pytest.mark.parametrize("command", ("audit", "freeze", "infer", "analyze", "report"))
def test_workflow_commands_have_help(command, capsys):
    with pytest.raises(SystemExit) as exc:
        main([command, "--help"])
    assert exc.value.code == 0
    assert "usage:" in capsys.readouterr().out


def test_blind_worker_platform_failure(monkeypatch):
    monkeypatch.setattr("per_class_cert.private_worker.sys.platform", "win32")
    with pytest.raises(RuntimeError, match="Linux"):
        deny_file_access()


def test_cpu_dry_run_infer_score_commit_evaluate_and_restore(tmp_path):
    from per_class_cert.assets import object_hash
    from per_class_cert.eval.analysis import AnalysisSettings, build_pilot_view, commit_panel, evaluate_panel
    from per_class_cert.infer.workflow import commit_rows, read_jsonl

    settings = AnalysisSettings(paired_repeats=3, repeated_pilot=2, repeated_d_replan=1)
    lock = {
        "dataset_id": "CLINC150", "official_split": "official_train",
        "label_registry": [
            {"label_id": "a", "canonical_name": "fixture", "eligible": True, "k_full_member": True},
            {"label_id": "b", "canonical_name": "other", "eligible": True, "k_full_member": True},
        ],
        "label_rows": [
            {"label_id": label, "single_instances": 60, "eligible": True,
             "pilot": 12, "target": 24, "reserve": 24,
             "cap_pilot": 12, "cap_target": 24, "cap_reserve": 24, "capped_total": 60}
            for label in ("a", "b")
        ],
        "totals": {"k_full": 2, "k_eligible": 2, "capped_inventory": 120},
        "inventory": {
            role: {label: [f"{role}-{label}-{i:02d}" for i in range(n)] for label in ("a", "b")}
            for role, n in (("pilot", 12), ("target", 24), ("reserve", 24))
        },
    }
    lock["dataset_lock_hash"] = object_hash(lock)
    members = {(lock["dataset_id"], role, instance): instance
               for role, labels in lock["inventory"].items()
               for items in labels.values() for instance in items}
    state = StateStore(tmp_path / "state.db", artifact_root=tmp_path)
    engine = FixtureEngine()
    files = infer_shards(engine, {key: "synthetic" for key in members.values()},
                         state, tmp_path, "test", chunk_size=32)
    generated = {row["content_request_id"]: row["raw_output"] for file in files for row in read_jsonl(file)}
    locks = {lock["dataset_id"]: lock}
    pilot = score_requests(locks, members, generated, selected_roles=("pilot",))["CLINC150"]
    view = build_pilot_view(lock)
    assert "target" not in view and "reserve" not in view and set(pilot) == {"pilot"}
    if sys.platform == "linux":
        from per_class_cert.workflow import _blind_call, blind_probe

        canary = tmp_path / "hidden.json"
        canary.write_text("private")
        assert blind_probe([canary]) == {str(canary): "denied"}
        plans = _blind_call("plan", {
            "pilot_view": view, "scores": {key: asdict(row) for key, row in pilot["pilot"].items()},
            "model_id": "Model01", "settings": asdict(settings),
        })
    else:
        plans = commit_panel(view, pilot["pilot"], model_id="Model01", settings=settings)
    saved = commit_rows(state, "test", "COMMITTED_PLAN", tmp_path, "clinc.jsonl", [plans])
    durable, = read_jsonl(saved)
    hidden = score_requests(locks, members, generated, selected_roles=("target", "reserve"))["CLINC150"]
    result = evaluate_panel(lock, durable, hidden["target"], hidden["reserve"])
    assert result["status"] == "complete"
    assert result["M01"]["primary12"]["s_obs"] == 1
    assert result["M01"]["primary12"]["item_count"] == 24
    assert result["commitment_sha256"] == durable["sha256"]

    from per_class_cert.eval.real_sensitivity import confusion_sensitivity, shared_group_influence
    from per_class_cert.scoring import ScoreRow

    confusion_pilot = {
        instance: ScoreRow("miss", False, other, None)
        for label, other in (("a", "other"), ("b", "fixture"))
        for instance in lock["inventory"]["pilot"][label]
    }
    appendix = confusion_sensitivity(
        lock, confusion_pilot, hidden["target"], root_seed=settings.root_seed, repeats=3,
    )
    assert appendix["status"] == "complete"
    assert sum(len(row["labels"]) for row in appendix["groups"]) == 2
    group_ids = {item: str(i) for inventory in lock["inventory"]["target"].values()
                 for i, item in enumerate(inventory)}
    influence = shared_group_influence(
        lock, hidden["target"], group_ids, root_seed=settings.root_seed,
    )
    assert influence["n_groups"] == influence["n_nonreplaceable"] == 24


def test_formal_run_rejects_missing_approval():
    with pytest.raises(ValueError, match="approval must bind"):
        _approval_check({}, "revision", "generation", "protocol_pcg64")
