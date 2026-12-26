import pytest

from per_class_cert.locks import ModelLock, generation_lock_hash, tree_sha256


def test_tree_sha256_deterministic():
    a = tree_sha256({"a": "1", "b": "2"})
    b = tree_sha256({"b": "2", "a": "1"})
    assert a == b and len(a) == 64
    with pytest.raises(ValueError):
        tree_sha256({})


def test_model_lock_identity_changes():
    l1 = ModelLock("M1", "repo", "rev", "bf16", "false", {"config.json": "aa"})
    l2 = ModelLock("M1", "repo", "rev", "bf16", "false", {"config.json": "bb"})
    assert l1.model_lock_hash() != l2.model_lock_hash()
    assert l1.identity()["tree_sha256"] == l1.tree


def test_generation_lock_requires_all_fields():
    gen = {
        "engine": "vllm", "engine_version": "0.20.1", "tensor_parallel_size": 2,
        "max_model_len": 4096, "max_new_tokens": 32, "gpu_memory_utilization": 0.85,
        "generation_config": "auto", "temperature": 0.0, "top_p": 1.0, "top_k": 0,
        "min_p": 0.0, "repetition_penalty": 1.0, "presence_penalty": 0.0,
        "frequency_penalty": 0.0, "seed": 20261210, "n": 1,
    }
    assert len(generation_lock_hash(gen)) == 64
    bad = dict(gen)
    bad.pop("seed")
    with pytest.raises(ValueError):
        generation_lock_hash(bad)
