from mmx.contracts.common import Actor, Tier


def _resolve_all(svc, run_id):
    for _ in range(60):
        st = svc.get(run_id)
        todo = [i for i in st.issues if i.candidates]
        if not todo:
            return st
        i = todo[0]
        if i.candidates[0].tier != Tier.MEANING:
            svc.apply_mechanical(run_id, i.issue_id, 0, Actor.HUMAN)
        else:
            p = svc.propose(run_id, i.issue_id, 0, Actor.HUMAN)
            _, tok = svc.approve(run_id, p.proposal_id, "tester")
            svc.apply_approved(run_id, p.proposal_id, tok)
    return svc.get(run_id)


def test_full_repair_reaches_model_ready_panel(svc):
    st = svc.create_synthetic(21)
    st = _resolve_all(svc, st.run_id)
    assert not st.issues
    st = svc.build_panel(st.run_id)
    assert st.panel.model_ready, st.panel.blocking_reasons
    assert st.panel.spend_reconciles
    assert all(t.unique_key_ok for t in st.panel.tables)


def test_raw_files_never_change_and_rows_never_deleted(svc):
    st = svc.create_synthetic(22)
    before = {f.filename: f.sha for f in st.files}
    _resolve_all(svc, st.run_id)
    from mmx.pipeline import engine
    ws = engine.build_working(svc.store, svc.get(st.run_id))
    for f in svc.get(st.run_id).files:
        raw = svc.store.read_raw(st.run_id, f.filename)
        assert svc.store.raw_sha(st.run_id, f.filename) == before[f.filename]
        assert len(ws.files[f.filename]) >= len(raw)  # flags and added rows only


def test_undo_restores_issue(svc):
    st = svc.create_synthetic(23)
    tier1 = next(i for i in st.issues if i.candidates and i.candidates[0].tier == Tier.MECHANICAL)
    step = svc.apply_mechanical(st.run_id, tier1.issue_id, 0, Actor.HUMAN)
    assert tier1.issue_id not in {i.issue_id for i in svc.get(st.run_id).issues}
    st = svc.undo(st.run_id, step.step_id, "tester")
    assert tier1.issue_id in {i.issue_id for i in st.issues}


def test_tier2_cannot_be_applied_without_approval(svc):
    import pytest

    from mmx.core.errors import AppError

    st = svc.create_synthetic(24)
    t2 = next(i for i in st.issues if i.candidates and i.candidates[0].tier == Tier.MEANING)
    with pytest.raises(AppError) as e:
        svc.apply_mechanical(st.run_id, t2.issue_id, 0, Actor.AGENT)
    assert e.value.code.value == "APPROVAL_REQUIRED"
