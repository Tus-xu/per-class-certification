"""Task 1: protocol configuration loader tests."""
from pathlib import Path

import pytest
import yaml

from per_class_cert.config import load_protocol

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "protocol.yaml"


def _mutated(tmp_path: Path, mutate, name="mutated.yaml") -> Path:
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    mutate(data)
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def test_protocol_constants():
    p = load_protocol(CONFIG)
    assert p.protocol_version == "tacl-r1.1"
    assert p.data_split_version == "tacl-r1"
    assert abs(p.tau - 0.1173461562) < 1e-9
    assert p.root_seed == 20261210
    assert p.per_class_alpha(150) == 0.025 / 150


def test_protocol_shape_fields():
    p = load_protocol(CONFIG)
    assert p.pilot_n == 12
    assert p.pilot_secondary_n == 6
    assert p.target_ns == (12, 24)
    assert p.reserve_base == 12
    assert p.reserve_max == 24
    assert p.min_distinct_groups == {"pilot": 12, "target": 24, "reserve": 24}
    assert p.max_inference_inventory == {"pilot": 48, "target": 96, "reserve": 96}
    assert p.low_resource["pilot"] == 6
    assert p.low_resource["target"] == (6, 12)
    assert p.primary_index == 0
    assert p.family_alpha == 0.05


def test_per_class_alpha_rejects_nonpositive():
    p = load_protocol(CONFIG)
    with pytest.raises(ValueError):
        p.per_class_alpha(0)


def test_unknown_top_level_key_rejected(tmp_path):
    def mutate(data):
        data["rogue_key"] = 1

    with pytest.raises(ValueError, match="unknown"):
        load_protocol(_mutated(tmp_path, mutate))


def test_unknown_nested_key_rejected(tmp_path):
    def mutate(data):
        data["roles"]["rogue_role_key"] = 1

    with pytest.raises(ValueError, match="unknown"):
        load_protocol(_mutated(tmp_path, mutate))


def test_root_seed_must_be_int(tmp_path):
    def mutate(data):
        data["randomization"]["root_seed"] = "20261210"

    with pytest.raises(ValueError, match="root_seed"):
        load_protocol(_mutated(tmp_path, mutate))


def test_pilot_n_must_be_int(tmp_path):
    def mutate(data):
        data["n"]["pilot"] = 12.5

    with pytest.raises(ValueError, match="n.pilot"):
        load_protocol(_mutated(tmp_path, mutate))


def test_tau_value_must_match_formula(tmp_path):
    def mutate(data):
        data["certification"]["tau_value"] = 0.2

    with pytest.raises(ValueError, match="tau"):
        load_protocol(_mutated(tmp_path, mutate))


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_protocol(tmp_path / "nope.yaml")
