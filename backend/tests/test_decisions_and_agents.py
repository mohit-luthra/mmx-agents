"""Decision layer and agents: optimizer, goal-seek, Shapley, calibration, verifiers, Insights / Scenario / Model agents, exports.

One small real fit is shared by the module (fitted in-process: 1 chain, short), so every downstream piece is
tested on genuine posterior draws, not mocks. LLM calls are replaced by a scripted fake gateway so the gates and
fallbacks are exercised deterministically; the live path is the same code.
"""

import json

import numpy as np
import pytest

from mmx.contracts.common import Actor, Tier
from mmx.contracts.llm import LLMResult
from mmx.contracts.common import Source


def _ready_run(svc, seed):
    st = svc.create_synthetic(seed)
    for _ in range(80):
        st = svc.get(st.run_id)
        todo = [i for i in st.issues if i.candidates]
        if not todo:
            break
        i = todo[0]
        if i.candidates[0].tier != Tier.MEANING:
            svc.apply_mechanical(st.run_id, i.issue_id, 0, Actor.HUMAN)
        else:
            p = svc.propose(st.run_id, i.issue_id, 0, Actor.HUMAN)
            _, tok = svc.approve(st.run_id, p.proposal_id, "t")
            svc.apply_approved(st.run_id, p.proposal_id, tok)
    return svc.build_panel(st.run_id)


@pytest.fixture(scope="module")
def fitted(svc):
    """A real (small) fit, run in-process, made active."""
    from mmx.contracts.model import ModelSpec
    from mmx.core.storage import atomic_write_text
    from mmx.model.jobs import run_fit
    from mmx.model.service import ModelService, _parent_brands_synthetic

    st = _ready_run(svc, 42)
    rd = svc.store.run_dir(st.run_id)
    mid = "mtest-0001"
    mdir = rd / "models" / mid
    mdir.mkdir(parents=True)
    spec = ModelSpec(chains=1, tune=150, draws=150, parent_brands=_parent_brands_synthetic())
    atomic_write_text(mdir / "spec.json", json.dumps(spec.model_dump(mode="json")))
    atomic_write_text(mdir / "status.json", json.dumps({"status": "queued", "phase": "queued", "created_at": "2026-01-01T00:00:00+00:00",
                                                         "dataset_version": "", "spec_hash": "x"}))
    run_fit(str(rd), mid)
    status = json.loads((mdir / "status.json").read_text())
    assert status["status"] == "completed", status
    ModelService(svc.store).activate(st.run_id, mid)
    return st.run_id, mid


# ---------------------------------------------------------------- simulator and optimizer
def test_simulator_reproduces_the_model_at_last_years_plan(fitted):
    from mmx.model.artifacts import active
    from mmx.model.posterior import expected_volume, full_mu
    from mmx.scenario.simulator import PlanSimulator

    run_id, _ = fitted
    a = active(run_id)
    sim = PlanSimulator(a, roi_rows=a.results()["roi"])
    ev = expected_volume(a.p, a.d, full_mu(a.p, a.d))[:, :, sim.eval_t, :] * a.d.net_price[None][:, :, sim.eval_t] * a.d.live[None, :, sim.eval_t, None]
    assert np.allclose(ev.sum((2, 3)), sim.base_rev, rtol=1e-9)
    assert sim.n > 5


def test_reallocation_respects_budgets_bounds_and_beats_current(fitted):
    from mmx.contracts.scenario import ScenarioRequest
    from mmx.scenario.service import ScenarioService

    run_id, _ = fitted
    r = ScenarioService().run(run_id, ScenarioRequest(mode="reallocate_brand", brands=["A"]))
    assert r.status == "optimal"
    opt = [x for x in r.allocation if x.optimised]
    for pot in {x.pot for x in opt}:
        cur = sum(x.current_spend for x in opt if x.pot == pot)
        new = sum(x.new_spend for x in opt if x.pot == pot)
        assert abs(new / cur - 1) < 1e-3  # pot budgets held (no pot moves by default)
    assert all(x.lower - 1e-6 <= x.multiplier <= x.upper + 1e-6 for x in opt)
    assert r.outcome["incremental_profit"]["mean"] >= -1.0  # never worse than the current plan in expectation
    assert any(c.name == "No better neighbour" for c in r.checks)


def test_infeasible_constraints_are_named_never_relaxed(fitted):
    from mmx.contracts.scenario import ScenarioRequest
    from mmx.scenario.service import ScenarioService

    run_id, _ = fitted
    r = ScenarioService().run(run_id, ScenarioRequest(mode="cut", cut_pct=45))  # 0.7x lower bound cannot absorb a 45% cut
    assert r.status == "infeasible" and r.binding and r.relaxations
    assert "channel minimums" in r.binding[0]
    g = ScenarioService().run(run_id, ScenarioRequest(mode="goal_seek", brands=["B"], target_growth_pct=50))
    assert g.status == "infeasible" and "max_growth_pct" in g.outcome


def test_goal_seek_expected_and_probability(fitted):
    from mmx.contracts.scenario import ScenarioRequest
    from mmx.scenario.service import ScenarioService

    run_id, _ = fitted
    e = ScenarioService().run(run_id, ScenarioRequest(mode="goal_seek", brands=["B"], target_growth_pct=0.1, upper=2.0))
    assert e.status == "optimal"
    assert e.outcome["expected_revenue"] >= e.outcome["target_revenue"] * (1 - 1e-3)
    p = ScenarioService().run(run_id, ScenarioRequest(mode="goal_seek", brands=["B"], target_growth_pct=0.1, upper=2.0,
                                                      target_kind="probability", target_probability=0.7))
    if p.status == "optimal":
        assert p.outcome["p_hit_predictive"] >= 0.7  # verified on independent predictive draws
        assert p.totals["new_spend"] >= e.totals["new_spend"] * 0.98  # a probability target costs at least as much


def test_saved_scenarios_export(fitted):
    from mmx.contracts.scenario import ScenarioRequest
    from mmx.scenario.service import ScenarioService

    run_id, _ = fitted
    s = ScenarioService()
    r = s.run(run_id, ScenarioRequest(mode="what_if", multipliers={"A:TV": 1.2}))
    s.save(run_id, r.scenario_id, "what-if")
    ex = s.export(run_id)
    assert ex["schema_version"] and any(x["scenario_id"] == r.scenario_id for x in ex["scenarios"])


# ---------------------------------------------------------------- Shapley
def test_permutation_shapley_matches_exact_and_is_efficient():
    from itertools import permutations

    from mmx.model.shapley import exact_shapley

    rng = np.random.default_rng(1)
    comps = rng.normal(0, 0.3, 4)

    def v(s):
        return np.exp(0.5 + sum(comps[i] for i in s)) * (1.1 if 2 in s else 1.0)  # includes a price-like multiplicative group

    ex = exact_shapley(v, 4)
    perm = np.zeros(4)
    allp = list(permutations(range(4)))
    for order in allp:
        cur = frozenset()
        for g in order:
            perm[g] += v(cur | {g}) - v(cur)
            cur = cur | {g}
    perm /= len(allp)
    assert np.allclose(ex, perm)
    assert abs(ex.sum() - (v(frozenset(range(4))) - v(frozenset()))) < 1e-12


def test_decomposition_reconciles_exactly(fitted):
    from mmx.model import outputs
    from mmx.model.artifacts import active

    run_id, _ = fitted
    d = outputs.decomposition(active(run_id))
    assert d["brands"]
    for b in d["brands"]:
        assert b["reconciliation_rel_error"] < 1e-9
        assert {c["type"] for c in b["contributions"]} >= {"PROMO", "PRICE", "DISTRIBUTION", "SEASONALITY"}


# ---------------------------------------------------------------- calibration
def test_calibration_protocol(fitted):
    from mmx.core.errors import AppError
    from mmx.model.calibration import CalibrationService, LiftStudy

    run_id, _ = fitted
    cs = CalibrationService()
    assert cs.check(run_id, LiftStudy(key="B:YOUTUBE", estimand="brand_awareness", estimate=3)).status == "declined"
    assert cs.check(run_id, LiftStudy(key="B:YOUTUBE", estimate=1.6)).status == "needs_info"  # no interval -> asks, never invents
    p = cs.check(run_id, LiftStudy(key="B:YOUTUBE", estimate=1.6, ci_low=1.1, ci_high=2.3))
    assert p.status == "pending" and p.prior["log_roas_sd"] >= (np.log(2.3) - np.log(1.1)) / (2 * 1.6449) - 1e-6  # never tighter
    with pytest.raises(AppError):
        cs.decide(run_id, p.proposal_id, True, "u", "tampered-hash")
    with pytest.raises(AppError):
        cs.approved_priors(run_id, [p.proposal_id])  # not approved yet
    ok = cs.decide(run_id, p.proposal_id, True, "u", p.param_hash)
    assert ok.status == "approved" and cs.approved_priors(run_id, [p.proposal_id])[0]["key"] == "B:YOUTUBE"
    w = cs.check(run_id, LiftStudy(key="B:TV", estimate=1.0, ci_low=0.5, ci_high=2.0, start="2024-03-04", end="2024-04-15"))
    assert any(s.step == "Overlap" and s.status == "warn" for s in w.steps)  # inside the window -> widened


def test_calibration_enters_the_model_graph(fitted):
    from mmx.model.artifacts import active
    from mmx.model.engines.pymc_hier import build

    run_id, _ = fitted
    a = active(run_id)
    m = build(a.d, {"calibrations": [{"key": "B:YOUTUBE", "log_roas_mu": 0.47, "log_roas_sd": 0.22}]})
    assert "calib_0" in [v.name for v in m.observed_RVs]
    assert np.isfinite(m.compile_logp()(m.initial_point()))


# ---------------------------------------------------------------- verifiers
def test_numeric_grounding_and_claim_types():
    from mmx.agents.verifier import check_claims, numeric_grounding

    out = [{"stats": {"p_a_beats_b": 0.62, "a": "B:YOUTUBE", "b": "B:TV"}, "table": [{"mean": 4.41, "p05": 2.06, "spend_cr": 2.61}]}]
    assert numeric_grounding("ROAS is 4.41 (90% interval 2.06 to 6.87)", out)[1] == ["6.87"]
    assert numeric_grounding("ROAS is 4.41 with P = 0.62 and 62%", out)[0]
    ok, fails, kinds = check_claims("YouTube is better than TV.", [{"tool": "compare_channels", "output": out[0]}])
    assert not ok and "comparative" in kinds and "not distinguishable" in fails[0]
    assert check_claims("They are not distinguishable (P = 0.62).", [{"tool": "compare_channels", "output": out[0]}])[0]
    ok, fails, _ = check_claims("You should shift budget from TV to YouTube.", [{"tool": "compare_channels", "output": out[0]}])
    assert not ok and any("optimizer" in f for f in fails)


# ---------------------------------------------------------------- agents with a scripted LLM
class FakeGateway:
    """Replays scripted JSON replies in order; records payloads."""

    def __init__(self, replies):
        self.replies, self.payloads = list(replies), []
        from mmx.core.config import get_settings

        self.s = get_settings()

    def available(self):
        return True

    def chat_json(self, purpose, system, payload, run_id=None):
        self.payloads.append((purpose, payload))
        data = self.replies.pop(0) if self.replies else None
        return LLMResult(ok=data is not None, data=data, provider="fake", model="scripted", source=Source.LIVE, error=None if data else "no reply")


def test_insights_agent_regenerates_then_passes(fitted, monkeypatch):
    import mmx.agents.insights_agent as ia

    run_id, _ = fitted
    fake = FakeGateway([
        {"intent": "descriptive", "calls": [{"tool": "profitability", "args": {"key": "B:YOUTUBE"}}], "scenario_goal": None},
        {"answer": "B:YOUTUBE returns 9.99x on profit."},  # ungrounded number -> regenerate
        None,  # placeholder replaced below
    ])
    monkeypatch.setattr(ia, "get_gateway", lambda: fake)
    from mmx.tools.insight_tools import profitability

    st = profitability(run_id, "B:YOUTUBE")["stats"]
    fake.replies[-1] = {"answer": f"B:YOUTUBE profit return is {st['profit_return_mean']} with P(profit return > 1) = {st['p_profit_return_above_1']}."}
    ans = ia.InsightsAgent().ask(run_id, "Does B YouTube make money?")
    assert ans.regenerated and not ans.fell_back_to_table
    assert any(g.name.startswith("Numeric grounding") and not g.passed for g in ans.gates)
    assert ans.gates[-1].passed and ans.llm_calls == 3


def test_insights_agent_falls_back_to_table_and_refuses_out_of_scope(fitted, monkeypatch):
    import mmx.agents.insights_agent as ia

    run_id, _ = fitted
    fake = FakeGateway([
        {"intent": "descriptive", "calls": [{"tool": "compare_channels", "args": {"a": "B:YOUTUBE", "b": "B:TV"}}, {"tool": "drop_table", "args": {}}]},
        {"answer": "You should move budget to YouTube."},
        {"answer": "Move money to YouTube now."},
    ])
    monkeypatch.setattr(ia, "get_gateway", lambda: fake)
    ans = ia.InsightsAgent().ask(run_id, "Should we move TV money to YouTube?")
    assert ans.fell_back_to_table and "doesn't support a firm conclusion" in ans.answer
    assert any(t.tool == "drop_table" and t.error for t in ans.tool_calls)  # unknown tool refused, never run
    fake2 = FakeGateway([{"intent": "out_of_scope", "calls": []}])
    monkeypatch.setattr(ia, "get_gateway", lambda: fake2)
    assert "outside" in ia.InsightsAgent().ask(run_id, "weather in Delhi?").answer


def test_scenario_agent_parses_validates_and_narrates(fitted, monkeypatch):
    import mmx.agents.scenario_agent as sa

    run_id, _ = fitted
    fake = FakeGateway([{"request": {"mode": "reallocate_brand", "brands": ["A", "ZZ"], "evil_field": 1}, "assumptions": ["same budget"]},
                        {"narrative": "Profit rises by 123456 Cr."}, {"narrative": "Fine."}])
    monkeypatch.setattr(sa, "get_gateway", lambda: fake)
    out = sa.ScenarioAgent().answer(run_id, "better mix for A and ZZ")
    assert out.result and out.request["brands"] == ["A"]
    assert any("evil_field" in n for n in out.parse_notes) and any("ZZ" in n for n in out.parse_notes)
    assert out.narrative == "Fine." and not out.gates[0].passed and out.gates[1].passed


def test_insights_menu_works_with_llm_off(fitted):
    from mmx.agents.insights_agent import InsightsAgent

    run_id, _ = fitted
    agent = InsightsAgent()
    m = agent.menu(run_id)
    assert not m["llm_available"] and len(m["templates"]) >= 5
    a = agent.run_template(run_id, "compare", {"a": "B:YOUTUBE", "b": "B:TV"})
    assert "P(B:YOUTUBE > B:TV)" in a.answer and a.source == "deterministic"


def test_model_agent_diagnosis_rules():
    from mmx.contracts.model import ModelSpec, ModelVersion, ScoreRow
    from mmx.model.diagnose import better, candidates

    def ver(rows, **spec):
        return ModelVersion(model_id="m", run_id="r", spec=ModelSpec(**spec), status="completed", created_at="",
                            scorecard=[ScoreRow(check=c, value=v, threshold="", status=s) for c, v, s in rows])

    v = ver([("Max R-hat (media and controls)", "1.03", "warn"), ("Divergent transitions", "6", "warn"),
             ("Residual autocorrelation (max |lag-1|)", "0.7", "warn"), ("In-sample MAPE (brand-week)", "4.8%", "pass")], fourier_order=3)
    ids = [c["id"] for c in candidates(v, set())]
    assert "sampler" in ids and not any(i.startswith("fourier") for i in ids)  # Fourier capped at 3 (design 19.8)
    assert "sampler" not in [c["id"] for c in candidates(v, {"sampler"})]  # never repeats a tried change
    w = ver([("Max R-hat (media and controls)", "1.00", "pass"), ("In-sample MAPE (brand-week)", "4.7%", "pass")])
    assert better(w, v)[0] and not better(v, w)[0]


# ---------------------------------------------------------------- outputs and API
def test_exports_and_api(fitted):
    from fastapi.testclient import TestClient

    from mmx.main import app

    run_id, _ = fitted
    c = TestClient(app)
    for name in ("results_bundle", "model_card", "scenarios", "dataset_manifest", "audit_log"):
        r = c.get(f"/api/runs/{run_id}/export/{name}")
        assert r.status_code == 200 and r.json()["schema_version"] and "attachment" in r.headers["content-disposition"]
    assert c.get(f"/api/runs/{run_id}/export/nope").status_code == 404
    assert c.get(f"/api/runs/{run_id}/decomposition").status_code == 200
    assert c.get(f"/api/runs/{run_id}/advisories").json()["advisories"] is not None
    assert c.get(f"/api/runs/{run_id}/scenarios/basis").json()["channels"]
    r = c.post(f"/api/runs/{run_id}/scenarios/run", json={"mode": "portfolio", "starts": 2})
    assert r.status_code == 200 and r.json()["status"] in ("optimal", "infeasible")
    r = c.post(f"/api/runs/{run_id}/insights/reconcile", json={"key": "A:META", "platform_roas": 6})
    assert r.status_code == 200 and len(r.json()["reasons"]) >= 3
    r = c.post(f"/api/runs/{run_id}/insights/ask", json={"question": "hello"})
    assert r.status_code == 200 and r.json()["intent"] == "menu"  # LLM off in tests -> menu, no error


# ---------------------------------------------------------------- Windows robustness
def test_atomic_write_retries_when_windows_locks_the_file(tmp_path, monkeypatch):
    import os

    from mmx.core import storage

    real, calls = os.replace, {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError(5, "Access is denied")
        return real(src, dst)

    monkeypatch.setattr(storage.os, "replace", flaky)
    storage.atomic_write_text(tmp_path / "state.json", "{}")
    assert (tmp_path / "state.json").read_text() == "{}" and calls["n"] == 3


def test_lost_fit_is_marked_failed_not_running_forever(svc):
    import json as _json

    from mmx.contracts.model import ModelSpec
    from mmx.core.storage import atomic_write_text
    from mmx.model.service import ModelService

    st = svc.create_synthetic(3)
    mdir = svc.store.run_dir(st.run_id) / "models" / "mlost-0001"
    mdir.mkdir(parents=True)
    atomic_write_text(mdir / "spec.json", ModelSpec().model_dump_json())
    atomic_write_text(mdir / "status.json", _json.dumps({"status": "running", "phase": "compiling and sampling",
                                                         "created_at": "2026-01-01T00:00:00+00:00", "started_at": "2026-01-01T00:00:00+00:00"}))
    v = ModelService(svc.store).get(st.run_id, "mlost-0001")
    assert v.status == "failed" and "lost" in v.error


# ---------------------------------------------------------------- charts and settings inheritance
def test_fit_series_base_below_prediction_and_shapes(fitted, svc):
    from mmx.model.artifacts import active
    from mmx.model.series import weekly

    run_id, _ = fitted
    a = active(run_id, svc.store)
    for brand in [None, "A", "E"]:
        s = weekly(a, brand)
        n = len(s["weeks"])
        assert n > 0 and all(len(s[k]) == n for k in ("actual", "predicted", "predicted_p05", "predicted_p95", "base"))
        assert all(b <= p + 1e-6 for b, p in zip(s["base"], s["predicted"])), "base must not exceed the prediction"
        assert 0 < s["media_share_pct"] < 60
    assert len(weekly(a, "E")["weeks"]) < len(weekly(a, "A")["weeks"]), "launch brand starts at launch"


def test_bridge_reconciles_exactly(fitted, svc):
    from mmx.model.artifacts import active
    from mmx.model.bridge import bridge

    run_id, _ = fitted
    a = active(run_id, svc.store)
    for brand in [None, "B"]:
        b = bridge(a, "2024", "2025", brand)
        assert b["reconciles"]
        assert abs(b["start"] + sum(s["change"] for s in b["steps"]) - b["end"]) < 1e-6 * b["end"]
    with pytest.raises(Exception):
        bridge(a, "1999", "2025")


def test_optimizer_waterfall_adds_up_and_frontier(fitted, svc):
    from mmx.contracts.scenario import ScenarioRequest
    from mmx.scenario.service import ScenarioService

    run_id, _ = fitted
    ss = ScenarioService(svc.store)
    r = ss.run(run_id, ScenarioRequest(mode="reallocate_brand"))
    wf = r.outcome["waterfall"]
    assert wf, "a reallocation moves at least one channel"
    assert abs(sum(x["profit_change"] for x in wf) - r.outcome["incremental_profit"]["mean"]) < 1e-6 * max(1.0, abs(r.outcome["incremental_profit"]["mean"]))
    f = ss.frontier(run_id)
    assert len(f["points"]) >= 5 and f["current"] is not None and f["best"] is not None
    assert f["best"]["net"] >= max(p["net"] for p in f["points"]) - 1e-6
    assert ss.frontier(run_id) == f, "cached per model"


def test_new_fit_inherits_active_settings(fitted, svc, monkeypatch):
    import shutil

    from mmx.contracts.model import FitRequest
    from mmx.model import service as S

    run_id, mid = fitted
    ms = S.ModelService(svc.store)
    spec_path = ms._mdir(run_id, mid) / "spec.json"
    original = spec_path.read_text()
    sp = json.loads(original); sp["fourier_order"] = 3; spec_path.write_text(json.dumps(sp))
    monkeypatch.setattr(S, "launch", lambda *a, **k: None)
    try:
        v = ms.start(run_id, FitRequest(mode="quick"))
        assert v.spec.fourier_order == 3 and v.spec.parent_model == mid and "inherits" in (v.spec.change or "")
        shutil.rmtree(ms._mdir(run_id, v.model_id))
        v2 = ms.start(run_id, FitRequest(mode="quick", fourier_order=1))
        assert v2.spec.fourier_order == 1, "an explicit setting wins"
        shutil.rmtree(ms._mdir(run_id, v2.model_id))
        v3 = ms.start(run_id, FitRequest(mode="quick", inherit_active=False))
        assert v3.spec.fourier_order == 2
        shutil.rmtree(ms._mdir(run_id, v3.model_id))
    finally:
        spec_path.write_text(original)
        from mmx.contracts.common import StageStatus
        st = svc.store.load(run_id); st.stages["model"] = StageStatus.WARN; svc.store.save(st)


# ---------------------------------------------------------------- knowledge base and meaning gates
GOLDEN = [  # concept question -> the section that must be retrieved first or second
    ("What is ROI?", "roas"), ("Why profit and not revenue?", "profit-return"), ("What does 8 in 10 chance mean?", "decision-labels"),
    ("Is this the true ROI?", "uncertainty"), ("Difference between ROAS and mROAS?", "marginal"), ("Why is TV loss-making?", "short-term"),
    ("Why Shapley?", "shapley"), ("Why MCMC and PyMC?", "why-bayesian"), ("What experiments does the Model Agent run?", "experiments"),
    ("How is discount ROI calculated?", "promo-roi"), ("What is adstock?", "adstock-saturation"), ("What does the LLM see?", "privacy"),
    ("How does calibration work?", "calibration"), ("Which parts are agentic and which deterministic?", "agentic-vs-deterministic"),
]


def test_knowledge_base_parses_and_golden_questions_retrieve_the_right_section():
    from mmx import knowledge

    ids = knowledge.ids()
    assert len(ids) == len(set(ids)) >= 20
    text = knowledge.PATH.read_text(encoding="utf-8")
    import re

    assert set(re.findall(r"\[kb:([a-z0-9-]+)\]", text)) <= set(ids), "every cross-reference points at a real section"
    from mmx.tools.insight_tools import DEFINITIONS

    assert set(re.findall(r"\[kb:([a-z0-9-]+)\]", " ".join(DEFINITIONS))) <= set(ids)
    for q, want in GOLDEN:
        got = [s.id for s in knowledge.search(q)]
        assert want in got[:2], (q, got)


def test_meaning_gates_catch_invented_rules_wrong_types_and_double_negatives():
    from mmx.agents.verifier import citation_gate, numeric_grounding, threshold_gate, type_gate, wording_gate

    outs = [{"stats": {"p_profit_return_above_1": 0.99}}]
    assert not threshold_gate("Profitable only when P(profit return > 1) = 1.", outs, {1.0, 0.8, 0.2})[0]
    assert threshold_gate("P(profit return > 1) = 0.99, so 10 in 10.", outs, set())[0]
    assert threshold_gate("Likely profitable when P(profitable) >= 0.8.", outs, set())[0]
    assert not threshold_gate("P(A > B) = 0.67", [{"stats": {"p_a_beats_b": 0.91}}], set())[0]
    types = {"TV": "ATL", "YOUTUBE": "DIGITAL", "META": "DIGITAL"}
    assert not type_gate("Digital cuts came from YouTube (-0.17 Cr) and TV (-0.05 Cr).", types)[0]
    assert type_gate("Digital media such as YouTube and Meta led; TV is ATL.", types)[0]
    assert not wording_gate("Revenue fell by a predicted -0.98 Cr.")[0] and wording_gate("Revenue fell by 0.98 Cr.")[0]
    assert not citation_gate("ROAS is revenue per rupee.", ["roas"], required=True)[0]
    assert not citation_gate("See [kb:model].", ["roas"], required=False)[0]
    assert citation_gate("ROAS is incremental revenue / spend [kb:roas].", ["roas"], required=True)[0]
    ok, bad = numeric_grounding("Profitable when P(profit return > 1) = 3.", [{"x": 0.5}])
    assert not ok and "3" in bad  # small integers are no longer exempt inside a probability or threshold


def test_insights_concept_question_regenerates_until_cited_then_falls_back_to_the_passage(fitted, monkeypatch):
    import mmx.agents.insights_agent as ia

    run_id, _ = fitted
    route = {"intent": "conceptual", "calls": [{"tool": "explain_concept", "args": {"query": "what is roi"}}], "scenario_goal": None}
    invented = {"answer": "ROI is profit return; a channel is shown as profitable only when P(profit return > 1) = 1."}
    good = {"answer": "ROAS = incremental revenue / spend [kb:roas]. Profit return = ROAS x effective margin, breakeven 1.0 [kb:profit-return]."}
    fake = FakeGateway([route, invented, good])
    monkeypatch.setattr(ia, "get_gateway", lambda: fake)
    ans = ia.InsightsAgent().ask(run_id, "What is ROI?")
    assert ans.regenerated and not ans.fell_back_to_table and "[kb:roas]" in ans.answer
    assert any(g.name.startswith("Knowledge citations") and not g.passed for g in ans.gates)
    assert any(g.name.startswith("Rules and thresholds") and not g.passed for g in ans.gates)
    fake2 = FakeGateway([route, invented, invented])
    monkeypatch.setattr(ia, "get_gateway", lambda: fake2)
    ans2 = ia.InsightsAgent().ask(run_id, "What is ROI?")
    assert ans2.fell_back_to_table and ans2.answer.startswith("From the methodology") and "[kb:" in ans2.answer


def test_context_and_promo_tools_and_menu_templates(fitted):
    from mmx.agents.insights_agent import InsightsAgent
    from mmx.core.registry import discover
    from mmx.tools import call

    run_id, mid = fitted
    discover("mmx.tools")
    ctx = call("run_context", "insights", run_id=run_id, topic="active_model")
    assert ctx["stats"]["model_id"] == mid
    for topic in ("model_agent", "calibrations", "data_changes"):
        assert call("run_context", "insights", run_id=run_id, topic=topic)["summary"]
    pr = call("promo_roi", "insights", run_id=run_id)
    assert pr["table"] and all(r["discount_cost_cr"] > 0 and r["promo_roi_p05"] <= r["promo_roi"] <= r["promo_roi_p95"] for r in pr["table"])
    a = InsightsAgent()
    ans = a.run_template(run_id, "explain", {"topic": "Decision labels and probabilities"})
    assert "[kb:decision-labels]" in ans.answer
    assert "promo ROI" in a.run_template(run_id, "promo", {"brand": "A"}).answer


def test_scenario_agent_states_scale_and_offers_a_labelled_relaxed_alternative(fitted, monkeypatch):
    import mmx.agents.scenario_agent as sa

    run_id, _ = fitted
    fake = FakeGateway([{"request": {"mode": "portfolio", "budget_change_pct": 80}, "assumptions": []}, {"narrative": "x"}, {"narrative": "y"}])
    monkeypatch.setattr(sa, "get_gateway", lambda: fake)
    out = sa.ScenarioAgent().answer(run_id, "Where should an extra 5 Cr go?")
    assert out.request["allow_pot_moves"] is True
    assert any("+80.0%" in n and "per year" in n for n in out.parse_notes)
    if out.result["status"] == "infeasible":
        assert out.alternative and out.alternative["status"] == "optimal" and "Relaxed version" in out.alternative_note
        assert out.alternative["headline"].startswith("Budget +")  # never "Same budget" when the total changed


def test_promo_calibration_fit_series_endpoints_and_change_log_differences(fitted):
    from fastapi.testclient import TestClient

    from mmx.main import app

    run_id, _ = fitted
    c = TestClient(app)
    r = c.get(f"/api/runs/{run_id}/promo-roi")
    assert r.status_code == 200 and r.json()["brands"] and r.json()["total"]["roi"]["mean"] > 0
    r = c.get(f"/api/runs/{run_id}/calibration-effect")
    assert r.status_code == 200 and r.json()["rows"] == []  # the test model is uncalibrated
    assert "holdout_weeks" in c.get(f"/api/runs/{run_id}/fit-series").json()
    k = c.get("/api/knowledge").json()["sections"]
    assert any(s["id"] == "profit-return" for s in k)
    assert c.get("/api/knowledge/search", params={"q": "why shapley"}).json()["sections"][0]["id"] == "shapley"
    from mmx.model.exports import _spec_diff

    d = _spec_diff({"fourier_order": 3, "mode": "quick", "calibrations": []},
                   {"fourier_order": 2, "mode": "validation", "calibrations": [{"key": "B:YOUTUBE"}]}, False)
    assert "calibration added: B:YOUTUBE" in d and "seasonality order 3 -> 2" in d and "fit mode quick -> validation" in d


def test_stall_detection_heartbeat_and_stop(tmp_path, fitted, svc):
    import json
    from datetime import datetime, timedelta, timezone

    from mmx.core.errors import AppError
    from mmx.model.jobs import _heartbeat
    from mmx.model.service import ModelService, stall_info

    now = datetime.now(timezone.utc)
    assert stall_info({"sampling": {"last_advance_at": (now - timedelta(seconds=1000)).isoformat()}}, 900)["stalled"]
    assert not stall_info({"sampling": {"last_advance_at": (now - timedelta(seconds=60)).isoformat()}}, 900)["stalled"]
    assert stall_info({}, 900) == {"stalled": False}  # compiling: no sampler report yet, never flagged
    (tmp_path / "status.json").write_text(json.dumps({"status": "running"}))
    hb = _heartbeat(tmp_path, 0.0)
    hb({"draws_done": 120, "draws_total": 1000, "divergences": 2, "tuning": True})
    st = json.loads((tmp_path / "status.json").read_text())
    assert st["phase"].startswith("sampling: 120 of 1,000") and st["sampling"]["last_advance_at"]
    hb("not a dict")  # garbage from a sampler callback is swallowed, never raised
    run_id, mid = fitted
    with pytest.raises(AppError):
        ModelService(svc.store).stop(run_id, mid)  # a completed fit cannot be stopped
