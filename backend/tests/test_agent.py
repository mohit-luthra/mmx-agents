from mmx.agents.data_agent import DataAgent
from mmx.contracts.agents import AgentRunStatus
from mmx.contracts.approvals import ProposalStatus
from mmx.contracts.common import Source
from mmx.contracts.llm import LLMResult


def test_agent_escalates_then_completes(svc):
    st = svc.create_synthetic(41)
    agent = DataAgent()
    agent.start(st.run_id, background=False)
    st = svc.get(st.run_id)
    assert st.agent_runs[-1].status == AgentRunStatus.ESCALATED
    for p in [p for p in st.proposals if p.status == ProposalStatus.PENDING]:
        _, tok = svc.approve(st.run_id, p.proposal_id, "tester")
        svc.apply_approved(st.run_id, p.proposal_id, tok)
    agent.start(st.run_id, background=False)
    st = svc.get(st.run_id)
    assert st.agent_runs[-1].status == AgentRunStatus.COMPLETED and st.panel.model_ready


def test_llm_guardrail_rejects_invented_options(svc, monkeypatch):
    st = svc.create_synthetic(42)
    first = st.issues[0].issue_id
    bad = LLMResult(ok=True, data={"decisions": [{"issue_id": first, "option": 99, "reason": "x"},
                                                 {"issue_id": "made-up", "option": 0, "reason": "y"}]},
                    provider="fake", model="m", source=Source.LIVE)

    class G:
        s = type("S", (), {"llm_provider": "fake"})()

        def available(self):
            return True

        def chat_json(self, *a, **k):
            return bad

    monkeypatch.setattr("mmx.agents.data_agent.get_gateway", lambda: G())
    DataAgent().start(st.run_id, background=False)
    msgs = [e.message for e in svc.get(st.run_id).agent_runs[-1].events]
    assert any("Rejected invalid option" in m for m in msgs)
    assert any("unknown issue" in m for m in msgs)
