"""Task 8: SQLite lease state machine and atomic shard commit tests."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from per_class_cert.state import (
    ShardValidationError,
    StateError,
    StateStore,
    temp_path_for,
)

DEAD_PID = 999_999_999  # not a live process; OpenProcess/os.kill(pid,0) fails


class FakeClock:
    def __init__(self, start: float = 1000.0):
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


@pytest.fixture()
def store(tmp_path):
    clock = FakeClock()
    st = StateStore(tmp_path / "state.db", clock=clock, artifact_root=tmp_path / "artifacts")
    return st, clock


def _write_shard(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, sort_keys=True, separators=(",", ":")) for row in rows]
    data = "\n".join(lines) + ("\n" if lines else "")
    path.write_text(data, encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest(), len(lines)


def test_double_claim_fails(store):
    st, _clock = store
    assert st.claim("run1", "stage1", "shard1", "owner-a", 10.0) is True
    assert st.claim("run1", "stage1", "shard1", "owner-b", 10.0) is False
    # Re-claim by the same owner is an idempotent lease renewal, not a double
    # active claim.
    assert st.claim("run1", "stage1", "shard1", "owner-a", 10.0) is True
    assert st.claim("run1", "stage1", "shard2", "owner-b", 10.0) is True


def test_expired_lease_reclaim_only_after_process_exit(store):
    st, clock = store
    assert st.claim("run1", "s", "0", "dead-owner", 1.0, owner_pid=DEAD_PID)
    clock.advance(2.0)
    # Expired, and the recorded process is gone -> CAS re-claim succeeds.
    assert st.claim("run1", "s", "0", "new-owner", 10.0) is True

    # Expired but the recorded process is still alive -> no re-claim.
    assert st.claim("run1", "s", "1", "live-owner", 1.0)
    clock.advance(5.0)
    assert st.claim("run1", "s", "1", "new-owner", 10.0) is False
    assert st.release("run1", "s", "1", "live-owner") is True
    assert st.claim("run1", "s", "1", "new-owner", 10.0) is True


def test_heartbeat_keeps_lease(store):
    st, clock = store
    assert st.claim("run1", "s", "0", "owner-a", 1.0)
    clock.advance(0.75)
    assert st.heartbeat("run1", "s", "0", "owner-a") is True
    clock.advance(0.75)  # lease would have expired without the heartbeat
    assert st.claim("run1", "s", "0", "owner-b", 1.0) is False
    assert st.heartbeat("run1", "s", "0", "owner-b") is False


def test_concurrent_claims_have_one_winner(store):
    st, _clock = store

    def attempt(token):
        return st.claim("run1", "s", "0", token, 30.0)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, ["owner-a", "owner-b"]))
    assert results.count(True) == 1
    assert results.count(False) == 1


def test_commit_valid_and_duplicate(tmp_path):
    st = StateStore(tmp_path / "state.db")
    artifact = tmp_path / "artifacts" / "run1" / "stage1" / "shard1.jsonl"
    temp = temp_path_for(artifact)
    sha, rows = _write_shard(temp, [{"x": 1}, {"x": 2}, {"x": 3}])
    assert st.commit("run1", "stage1", "shard1", artifact, sha, rows) is True
    assert artifact.exists()
    assert not temp.exists()
    assert st.is_committed("run1", "stage1", "shard1") is True
    # Exact duplicate commit is rejected.
    assert st.commit("run1", "stage1", "shard1", artifact, sha, rows) is False


def test_commit_rejects_corrupted_shard(tmp_path):
    st = StateStore(tmp_path / "state.db")
    artifact = tmp_path / "artifacts" / "run1" / "stage1" / "shard1.jsonl"
    temp = temp_path_for(artifact)
    sha, rows = _write_shard(temp, [{"x": 1}, {"x": 2}])
    with pytest.raises(ShardValidationError):
        st.commit("run1", "stage1", "shard1", artifact, "0" * 64, rows)
    with pytest.raises(ShardValidationError):
        st.commit("run1", "stage1", "shard1", artifact, sha, rows + 1)
    assert not artifact.exists()
    assert temp.exists()
    assert st.is_committed("run1", "stage1", "shard1") is False


def test_commit_refuses_existing_destination(tmp_path):
    st = StateStore(tmp_path / "state.db")
    artifact = tmp_path / "artifacts" / "run1" / "stage1" / "shard1.jsonl"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("already here\n", encoding="utf-8")
    temp = temp_path_for(artifact)
    sha, rows = _write_shard(temp, [{"x": 1}])
    with pytest.raises(StateError, match="exists"):
        st.commit("run1", "stage1", "shard1", artifact, sha, rows)
    assert artifact.read_text(encoding="utf-8") == "already here\n"
    assert not st.is_committed("run1", "stage1", "shard1")


def test_commit_owner_check(tmp_path):
    st = StateStore(tmp_path / "state.db")
    assert st.claim("run1", "stage1", "shard1", "owner-a", 60.0)
    artifact = tmp_path / "artifacts" / "run1" / "stage1" / "shard1.jsonl"
    temp = temp_path_for(artifact)
    sha, rows = _write_shard(temp, [{"x": 1}])
    with pytest.raises(StateError, match="owner"):
        st.commit(
            "run1", "stage1", "shard1", artifact, sha, rows, owner_token="owner-b"
        )
    assert st.commit(
        "run1", "stage1", "shard1", artifact, sha, rows, owner_token="owner-a"
    ) is True


def test_append_manifest_jsonl(tmp_path):
    st = StateStore(tmp_path / "state.db")
    first = st.append_manifest({"run_id": "run1", "stage": "M01", "n": 12})
    second = st.append_manifest({"b": 1, "a": 2})
    manifest = tmp_path / "manifest.jsonl"
    lines = manifest.read_text(encoding="utf-8").splitlines()
    assert lines == [first, second]
    assert json.loads(lines[0]) == {"n": 12, "run_id": "run1", "stage": "M01"}
    assert json.loads(lines[1]) == {"a": 2, "b": 1}
    # Canonical JSON is sorted and compact.
    assert lines[0] == '{"n":12,"run_id":"run1","stage":"M01"}'
    with pytest.raises(ValueError):
        st.append_manifest({"bad": float("nan")})


def test_recover_orphans(store, tmp_path):
    st, clock = store
    assert st.claim("run1", "stage1", "0", "dead-owner", 1.0, owner_pid=DEAD_PID)
    clock.advance(5.0)
    artifact = tmp_path / "artifacts" / "run1" / "stage1" / "0.jsonl"
    temp = temp_path_for(artifact)
    temp.parent.mkdir(parents=True, exist_ok=True)
    temp.write_text("{}\n", encoding="utf-8")
    actions = st.recover_orphans("run1")
    assert not temp.exists()
    assert any("temp" in action for action in actions)
    # Dead expired lease was expired and can be reclaimed by a new owner.
    assert st.claim("run1", "stage1", "0", "new-owner", 10.0) is True


def test_ttl_and_token_validation(tmp_path):
    st = StateStore(tmp_path / "state.db")
    with pytest.raises(ValueError):
        st.claim("run", "s", "0", "", 10.0)
    with pytest.raises(ValueError):
        st.claim("run", "s", "0", "token", 0.0)
    with pytest.raises(ValueError):
        st.claim("run", "s", "0", "token", float("nan"))
