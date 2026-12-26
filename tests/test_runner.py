import pytest

from per_class_cert.infer.runner import run_batch


class FakeEngine:
    def __init__(self, plan):
        self.plan = list(plan)
        self.calls = []

    def generate(self, prompts):
        self.calls.append(list(prompts))
        action = self.plan.pop(0)
        if isinstance(action, Exception):
            raise action
        return action


def test_happy_path():
    eng = FakeEngine([['{"label":"alpha"}', '{"label":"beta"}']])
    finals = run_batch(eng, [("r1", "p1"), ("r2", "p2")], clock=lambda: 0.0)
    assert [f.status for f in finals] == ["terminal", "terminal"]
    assert finals[0].raw_output == '{"label":"alpha"}'
    assert finals[0].accepted_attempt == 1


def test_retry_then_success():
    eng = FakeEngine([RuntimeError("oom"), ['ok1']])
    finals = run_batch(eng, [("r1", "p1")], clock=lambda: 0.0)
    assert finals[0].status == "terminal"
    assert finals[0].accepted_attempt == 2
    assert len(finals[0].attempts) == 2
    assert finals[0].attempts[0].status == "error"


def test_bounded_retries_then_infra_fail():
    eng = FakeEngine([RuntimeError("x"), RuntimeError("x"), RuntimeError("x")])
    finals = run_batch(eng, [("r1", "p1")], clock=lambda: 0.0)
    assert finals[0].status == "infrastructure_failed"
    assert finals[0].raw_output is None
    assert len(finals[0].attempts) == 3
    assert len(eng.calls) == 3


def test_duplicate_ids_rejected():
    with pytest.raises(ValueError):
        run_batch(FakeEngine([[]]), [("r1", "a"), ("r1", "b")])
