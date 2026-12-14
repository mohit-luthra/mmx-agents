import pytest

from mmx.pipeline import engine
from mmx.synth.generator import generate


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6, 7, 8])
def test_every_planted_problem_is_detected(svc, seed):
    st = svc.create_synthetic(seed)
    fired = {i.validator for i in st.issues}
    planted = generate(seed).planted
    missed = [p["key"] for p in planted if p["expected_validator"] not in fired]
    assert not missed, f"seed {seed}: missed {missed}"


def test_no_validator_crashes(svc):
    st = svc.create_synthetic(9)
    assert not [i for i in st.issues if i.issue_id.startswith("internal:")]
    engine.ensure_plugins()
