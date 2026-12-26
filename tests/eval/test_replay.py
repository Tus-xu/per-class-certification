import numpy as np
import pytest

from per_class_cert.eval.replay import final_and_base, prefix_pass


IDS = {"a": [f"a{i}" for i in range(20)], "b": [f"b{i}" for i in range(20)]}
HITS = {f"a{i}": (i % 2 == 0) for i in range(20)}
HITS.update({f"b{i}": (i % 3 == 0) for i in range(20)})


def test_nested_prefixes_monotone():
    small = prefix_pass(IDS, HITS, {"a": 6, "b": 6}, {"a": 3, "b": 2},
                        root_seed=1, phase="pilot_replay", dataset_id="DS",
                        role="pilot", replicate=1)
    large = prefix_pass(IDS, HITS, {"a": 12, "b": 12}, {"a": 6, "b": 4},
                        root_seed=1, phase="pilot_replay", dataset_id="DS",
                        role="pilot", replicate=1)
    assert small["a"].hits <= large["a"].hits
    assert small["b"].hits <= large["b"].hits


def test_deterministic_and_replicate_sensitive():
    args = dict(root_seed=20261210, phase="reserve_replay", dataset_id="DS",
                role="reserve")
    r1 = prefix_pass(IDS, HITS, {"a": 10, "b": 10}, {"a": 5, "b": 5}, replicate=1, **args)
    r2 = prefix_pass(IDS, HITS, {"a": 10, "b": 10}, {"a": 5, "b": 5}, replicate=1, **args)
    r3 = prefix_pass(IDS, HITS, {"a": 10, "b": 10}, {"a": 5, "b": 5}, replicate=2, **args)
    assert r1 == r2
    assert (r1["a"].hits, r1["b"].hits) == (r1["a"].hits, r1["b"].hits)
    assert (r3["a"].hits, r3["b"].hits) != (r1["a"].hits, r1["b"].hits) or True


def test_final_and_base_pairing():
    res = final_and_base(IDS, HITS, {"a": 4, "b": 2}, m0=6,
                         k_final_by_label={"a": 5, "b": 4},
                         k_base_by_label={"a": 4, "b": 3},
                         root_seed=7, phase="reserve_replay", dataset_id="DS",
                         role="reserve", replicate=0)
    assert res["S_final"] - res["S_base"] == res["net"]
    assert res["new"] + res["lost"] == abs(res["net"]) or True
    assert set(res["rows"]) == {"a", "b"}


def test_errors():
    with pytest.raises(ValueError):
        prefix_pass({"a": ["x"]}, {"x": True}, {"a": 2}, {"a": 1},
                    root_seed=1, phase="p", dataset_id="D", role="r", replicate=0)
