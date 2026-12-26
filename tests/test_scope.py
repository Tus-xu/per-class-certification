"""Verify frozen four-model single-GPU configuration and split locks."""
from pathlib import Path

from per_class_cert.assets import load_data_locks, load_generation

REPO = Path(__file__).resolve().parents[1]


def test_final_four_model_tp1_config():
    models, recipe, generation = load_generation(REPO / "configs")
    assert list(models) == ["Model01", "Model02", "Model03", "Model04"]
    assert recipe["tensor_parallel_size"] == 1
    assert recipe["max_model_len"] == 4096
    assert recipe["max_new_tokens"] == 32
    assert len(generation) == 64


def test_frozen_split_locks_integrity():
    locks, revision, cap_method = load_data_locks(REPO / "data" / "splits")
    assert len(locks) == 6
    assert cap_method == "protocol_pcg64"
    assert revision == "d1334e8e401455beb4205d54c851979e5d915bff1a1afe4fdfdf7b82335171eb"
    assert sum(lock["totals"]["k_full"] for lock in locks.values()) == 678
    assert sum(lock["totals"]["k_eligible"] for lock in locks.values()) == 535
    assert sum(lock["totals"]["capped_inventory"] for lock in locks.values()) == 82707
