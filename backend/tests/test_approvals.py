import pytest

from mmx.contracts.common import Actor, Tier
from mmx.core.errors import AppError


def _t2(svc, seed):
    st = svc.create_synthetic(seed)
    i = next(i for i in st.issues if i.candidates and i.candidates[0].tier == Tier.MEANING)
    return st, svc.propose(st.run_id, i.issue_id, 0, Actor.AGENT)


def test_token_tampering_is_rejected(svc):
    st, p = _t2(svc, 31)
    _, tok = svc.approve(st.run_id, p.proposal_id, "alice")
    tok.user = "mallory"
    with pytest.raises(AppError) as e:
        svc.apply_approved(st.run_id, p.proposal_id, tok)
    assert e.value.code.value == "APPROVAL_INVALID"


def test_token_invalid_if_dataset_changes(svc):
    st, p = _t2(svc, 32)
    _, tok = svc.approve(st.run_id, p.proposal_id, "alice")
    other = next(i for i in svc.get(st.run_id).issues if i.candidates and i.candidates[0].tier == Tier.MECHANICAL)
    svc.apply_mechanical(st.run_id, other.issue_id, 0, Actor.HUMAN)  # dataset version moves on
    with pytest.raises(AppError):
        svc.apply_approved(st.run_id, p.proposal_id, tok)


def test_rejected_fix_is_not_reproposed(svc):
    st, p = _t2(svc, 33)
    svc.reject(st.run_id, p.proposal_id, "alice", "not convinced")
    with pytest.raises(AppError):
        svc.propose(st.run_id, p.issue_id, 0, Actor.AGENT)
