"""Scenario Agent: plain-language goal -> typed scenario request -> deterministic optimizer -> grounded narrative.

The LLM never computes a number. It (1) fills a typed ScenarioRequest from the user's goal, which Pydantic
validates (unknown fields dropped and reported), and (2) narrates the optimizer's result; the narrative
passes the numeric grounding gate or is replaced by the deterministic headline. With the LLM off, the
Scenario Planner form does the same thing (design 19.20: fully functional, only the narrative is missing).
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from mmx.agents.verifier import numeric_grounding
from mmx.contracts.insights import GateResult, ScenarioAgentAnswer
from mmx.contracts.scenario import ScenarioMode, ScenarioRequest, ScenarioResult
from mmx.llm.gateway import get_gateway
from mmx.scenario.service import ScenarioService

FIELDS = ["mode", "brands", "target_growth_pct", "target_kind", "target_probability", "budget_change_pct", "cut_pct",
          "hurdle", "allow_pot_moves", "include_weak", "risk", "lower", "upper"]

PARSE_SYSTEM = """You translate a marketing budget goal into a JSON scenario request for a deterministic optimizer.
Allowed fields only:
- mode: one of reallocate_brand (same budget per brand, better mix), portfolio (move money across brands; total changes by budget_change_pct),
  goal_seek (minimum spend to grow brand revenue by target_growth_pct), sizing (spend while marginal profit return > hurdle), cut (smallest loss for cut_pct % budget cut)
- brands: list of brand codes from the catalogue (empty = all)
- target_growth_pct (goal_seek), target_kind: "expected" or "probability", target_probability (0.5-0.99)
- budget_change_pct (portfolio: extra money as % of quarter_spend_cr, e.g. extra 5 Cr on a 6.6 Cr quarter = +75.8). Amounts are read as
  spend for one plan quarter (13 weeks) unless the user says per year or annual: then divide the amount by 4 first. cut_pct (cut), hurdle (sizing, default 1.0)
- allow_pot_moves (bool; for portfolio questions about where money should go, true), include_weak (bool, default false), risk: "neutral" or "cvar"
Use only brands in the catalogue. Never invent numbers the user did not give; leave a field out to use its default.
Return JSON: {"request": {...}, "assumptions": [short strings]}"""

NARRATE_SYSTEM = """You explain a budget scenario result to a CMO in at most 130 words, plain English, no bullet points.
Use only numbers that appear in the result JSON (copy them as written, e.g. "2.39 Cr", "80%"). Start with the scale note if present.
State the uncertainty (interval or P(hit)) and any warnings. If the status is infeasible, say why, give the maximum the current limits can
absorb if present, and if an 'alternative' result is present describe it as a relaxed version with its widened limits. Do not recommend
anything beyond what the results show. Return JSON: {"narrative": str}"""


def _cr(x: float | None) -> float | None:
    return None if x is None else round(x / 1e7, 2)


def compact(res: ScenarioResult) -> dict[str, Any]:
    o = res.outcome
    out: dict[str, Any] = {"status": res.status, "mode": res.request.mode.value, "headline": res.headline,
                           "brands": res.totals.get("brands"), "warnings": res.warnings[:4], "binding": res.binding[:3], "relaxations": res.relaxations[:3]}
    if res.totals:
        out["spend_cr"] = {"current": _cr(res.totals.get("current_spend")), "plan": _cr(res.totals.get("new_spend"))}
        if res.totals.get("spend_change_pct") is not None:
            out["spend_change_pct"] = round(res.totals["spend_change_pct"], 1)
    for k in ("incremental_profit", "incremental_revenue", "net_profit_after_spend"):
        if k in o:
            out[f"{k}_cr"] = {q: _cr(o[k][q]) for q in ("mean", "p05", "p95")}
    for k in ("p_profit_gain", "p_net_gain", "p_hit_posterior", "p_hit_predictive", "p_hit_at_max"):
        if o.get(k) is not None:
            out[f"{k}_pct"] = round(100 * o[k])
    for k in ("target_revenue", "expected_revenue", "max_expected_revenue"):
        if o.get(k) is not None:
            out[f"{k}_cr"] = _cr(o[k])
    if o.get("max_growth_pct") is not None:
        out["max_growth_pct"] = round(o["max_growth_pct"], 1)
    moves = sorted(res.allocation, key=lambda r: -abs(r.new_spend - r.current_spend))[:8]
    out["largest_moves"] = [{"channel": r.key, "from_cr": _cr(r.current_spend), "to_cr": _cr(r.new_spend), "change_pct": round(r.change_pct, 1)}
                            for r in moves if abs(r.change_pct) > 0.5]
    out["target_growth_pct"] = res.request.target_growth_pct if res.request.mode == ScenarioMode.GOAL_SEEK else None
    return out


class ScenarioAgent:
    key = "scenario_agent"

    def __init__(self) -> None:
        self.svc = ScenarioService()

    def parse(self, run_id: str, goal: str) -> tuple[ScenarioRequest | None, list[str], Any]:
        basis = self.svc.basis(run_id)
        payload = {"stage": "scenario_parse", "goal": goal, "catalogue": {"brands": basis["brands"],
                   "quarter_spend_cr": round(sum(c["spend"] for c in basis["channels"]) / 1e7, 2)}}
        res = get_gateway().chat_json("scenario_parse", PARSE_SYSTEM, payload, run_id=run_id)
        if not res.ok or not isinstance(res.data, dict) or not isinstance(res.data.get("request"), dict):
            return None, [f"LLM not used ({res.error or 'no valid request'}). Use the Scenario Planner form."], res
        raw = res.data["request"]
        notes = [str(a)[:140] for a in res.data.get("assumptions", [])[:4] if isinstance(a, str)]
        dropped = [k for k in raw if k not in FIELDS]
        if dropped:
            notes.append("Ignored unknown field(s): " + ", ".join(dropped))
        clean = {k: v for k, v in raw.items() if k in FIELDS}
        if "brands" in clean:
            bad = [b for b in clean["brands"] if b not in basis["brands"]] if isinstance(clean["brands"], list) else ["(not a list)"]
            if bad:
                notes.append("Ignored unknown brand(s): " + ", ".join(map(str, bad)))
                clean["brands"] = [b for b in clean.get("brands", []) if b in basis["brands"]] if isinstance(clean["brands"], list) else []
        try:
            return ScenarioRequest(**clean), notes, res
        except ValidationError as exc:
            return None, notes + [f"The parsed request was not valid ({exc.errors()[0]['msg']}). Use the form."], res

    def narrate(self, run_id: str, res: ScenarioResult, scale: str | None = None, alt: ScenarioResult | None = None,
                alt_note: str | None = None) -> tuple[str, list[GateResult], Any, bool]:
        c = compact(res)
        if scale:
            c["scale_note"] = scale
        if alt is not None:
            c["alternative"] = compact(alt)
            c["alternative_note"] = alt_note
        gates: list[GateResult] = []
        llm = None
        for attempt in range(2):
            payload = {"stage": "scenario_narrate", "result": c}
            if attempt:
                payload["feedback"] = "Your previous narrative used numbers not present in the result. Use only numbers from the result."
            llm = get_gateway().chat_json("scenario_narrate", NARRATE_SYSTEM, payload, run_id=run_id)
            if not llm.ok or not isinstance(llm.data, dict):
                break
            text = str(llm.data.get("narrative", "")).strip()
            ok, bad = numeric_grounding(text, [c])
            gates.append(GateResult(name="Numeric grounding", passed=ok, detail="All numbers found in the optimizer result" if ok
                                    else "Not in the result: " + ", ".join(bad[:6])))
            if ok and text:
                return text, gates, llm, attempt > 0
        fallback = ((scale + " ") if scale else "") + res.headline + (" " + " ".join(res.warnings[:2]) if res.warnings else "")
        if alt is not None:
            fallback = fallback.replace(" Nothing was relaxed automatically.", "") + f" {alt_note} {alt.headline}"
        if gates:
            gates.append(GateResult(name="Fallback", passed=True, detail="Narrative replaced by the deterministic headline"))
        return fallback, gates, llm, False

    def answer(self, run_id: str, goal: str) -> ScenarioAgentAnswer:
        req, notes, pres = self.parse(run_id, goal)
        calls = 1 if pres is not None and pres.provider not in ("", "none") else 0
        if req is None:
            return ScenarioAgentAnswer(goal=goal, narrative="I could not turn this goal into a scenario. Use the form below; it runs the same optimizer.",
                                       parse_notes=notes, source="deterministic", llm_calls=calls, error="parse_failed")
        basis = self.svc.basis(run_id)
        quarter = sum(c["spend"] for c in basis["channels"])
        raw = (pres.data or {}).get("request", {}) if pres is not None and isinstance(pres.data, dict) else {}
        if req.mode == ScenarioMode.PORTFOLIO and "allow_pot_moves" not in raw:
            req = req.model_copy(update={"allow_pot_moves": True})
            notes.append("Money may move between ATL, BTL, digital and retail budgets (portfolio question).")
        scale = None
        if req.mode == ScenarioMode.PORTFOLIO and req.budget_change_pct:
            amt = quarter * req.budget_change_pct / 100
            scale = (f"{'Extra' if amt > 0 else 'Less'} {_cr(abs(amt))} Cr in one plan quarter is {req.budget_change_pct:+.1f}% of last year's "
                     f"{_cr(quarter)} Cr quarter. If the amount is per year, it is about {_cr(abs(amt) / 4)} Cr per quarter.")
            notes.insert(0, scale)
        result = self.svc.run(run_id, req, source="scenario_agent")
        alt, alt_note = None, None
        if result.status == "infeasible" and req.mode == ScenarioMode.PORTFOLIO and req.budget_change_pct > 0:
            caps = {c["key"]: (c.get("weekly_cap_multiplier") or 3.0) for c in basis["channels"]}
            mx = sum(c["spend"] * min(req.upper, caps[c["key"]] if req.enforce_weekly_cap else req.upper) for c in basis["channels"])
            absorb = max(mx - quarter, 0.0)
            need = 1 + req.budget_change_pct / 100
            upper = round(min(3.0, max(req.upper, need * 1.25)), 2)
            relaxed = req.model_copy(update={"allow_pot_moves": True, "enforce_weekly_cap": False, "upper": upper, "name": "relaxed alternative"})
            alt_res = self.svc.run(run_id, relaxed, source="scenario_agent")
            alt_note = (f"The current limits can absorb at most about {_cr(absorb)} Cr more ({100 * absorb / quarter:+.1f}%). "
                        f"Relaxed version: channels up to {upper}x of last year, no weekly cap, budgets may move between pots; "
                        f"spend beyond the historical range is extrapolated.")
            alt = alt_res.model_dump(mode="json")
            notes.append(alt_note)
        text, gates, nres, regen = self.narrate(run_id, result, scale=scale, alt=alt_res if alt else None, alt_note=alt_note)
        calls += 1 if nres is not None and nres.provider not in ("", "none") else 0
        src = pres.source.value if pres is not None else "deterministic"
        return ScenarioAgentAnswer(goal=goal, request=req.model_dump(mode="json"), result=result.model_dump(mode="json"), narrative=text, gates=gates,
                                   source=src, provider=pres.provider, model=pres.model, llm_calls=calls, parse_notes=notes,
                                   alternative=alt, alternative_note=alt_note)
