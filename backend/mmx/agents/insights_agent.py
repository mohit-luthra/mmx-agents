"""Insights Agent: classify intent -> choose tools -> compose -> two deterministic gates (design 4, 19.19, 19.20).

- The LLM picks tools and arguments from a closed catalogue (real brands, channels, periods); every call
  is validated before it runs. Tools are read-only and deterministic.
- Prescriptive questions (budget, target, cut) are handed to the Scenario Agent: a recommendation is only
  allowed on an optimizer result.
- The composed answer must pass numeric grounding and the claim-type verifier; it is regenerated once
  with the failures as feedback, else replaced by the tool table and "the data doesn't support a firm
  conclusion".
- With the LLM off, the chat becomes a question menu: the same tools behind fixed templates.
"""

from __future__ import annotations

import time
from typing import Any

from mmx.agents.scenario_agent import ScenarioAgent, compact
from mmx.agents.verifier import check_claims, citation_gate, numeric_grounding, threshold_gate, type_gate, wording_gate
from mmx.contracts.insights import GateResult, InsightAnswer, MenuParam, MenuTemplate, ToolCallRecord
from mmx.core.errors import AppError
from mmx.core.registry import discover
from mmx.core.storage import get_store, now_iso
from mmx.llm.gateway import get_gateway
from mmx.tools import TOOLS, call
from mmx import knowledge
from mmx.tools.insight_tools import catalogue, media_type_map

STAGE = "insights"
ARGS = {
    "roi_table": {"brand": "brand or null", "media_type": "ATL|DIGITAL|BTL|RETAIL or null", "metric": "roas|profit_return|mroas|marginal_profit_return"},
    "compare_channels": {"a": "channel key", "b": "channel key", "metric": "roas|profit_return|mroas|marginal_profit_return"},
    "profitability": {"key": "channel key"},
    "saturation": {"key": "channel key"},
    "contribution_change": {"brand": "brand", "period_a": "quarter (2024-Q3) or year (2024)", "period_b": "quarter or year"},
    "contributions": {"brand": "brand"},
    "model_status": {},
    "explain_concept": {"query": "the concept in a few words, e.g. 'profit return breakeven'"},
    "run_context": {"topic": "active_model|model_agent|calibrations|data_changes"},
    "promo_roi": {"brand": "brand or null"},
}
CONCEPT_TOOLS = {"explain_concept"}
CONTEXT_TOOLS = {"explain_concept", "run_context"}

ROUTE_SYSTEM = """You are the router of the Insights Agent for a marketing-mix model (MMM).
Pick the tools that answer the user's question. Use only tools listed in 'tools' and only argument values from 'catalogue'
(channel keys look like "B:TV" or "A:AMAZON_ADS@ECOM"). Intents:
- conceptual: what is / why / how is X calculated / what does Y mean / how do I use the workbench / what does an agent do. Call explain_concept
  with the concept in a few words. If the question also asks about this run's numbers, add the data tool too.
- descriptive (what are the results), diagnostic (why did something change, is it working; use run_context for what happened in this run:
  active model, Model Agent experiments, calibrations, data changes), prescriptive (budget, targets or cuts), out_of_scope (anything not about
  this model, its method or its marketing results).
For prescriptive questions return no calls and put the budget goal in scenario_goal. At most 3 calls.
Return JSON: {"intent": str, "calls": [{"tool": str, "args": {}}], "scenario_goal": str|null}"""

COMPOSE_SYSTEM = """You are the Insights Agent. Answer the user's question for a marketing audience in at most 120 words (150 for concept questions),
using ONLY the tool outputs. Rules:
- Every interval in the tool outputs is a 90% interval (p05 to p95): call it "90% interval", never 95%.
- Copy numbers exactly as they appear in the tool outputs (no new arithmetic, no rounding to new values); give the interval or probability behind every claim.
- Definitions and rules come only from the tool outputs ('definitions' fields or explain_concept sections). Never state a rule, threshold or formula
  that is not written there. When you use an explain_concept section, cite it as [kb:<id>] right after the sentence.
- If a comparison has P between 0.2 and 0.8, say the channels are "not distinguishable"; say "makes money" only with P(profit return > 1).
- Explain changes only with contribution changes. Name a driver's type exactly as its 'type' field says (TV is ATL, YouTube is DIGITAL).
- Write changes without a sign after the verb: "fell by 0.98 Cr", not "fell by -0.98 Cr".
- Do not recommend budget moves unless a scenario result is present.
Mention a decision label when it helps (e.g. "7 in 10 chance this spend makes money"). Return JSON: {"answer": str}"""


def _menu(cat: dict[str, Any]) -> list[MenuTemplate]:
    ch, br, per = cat["channels"], cat["brands"], cat["periods"]
    return [
        MenuTemplate(template_id="top_channels", label="Which channels make the most profit for a brand?", params=[MenuParam(name="brand", label="Brand", options=br)]),
        MenuTemplate(template_id="profitability", label="Does this channel make money?", params=[MenuParam(name="key", label="Channel", options=ch)]),
        MenuTemplate(template_id="compare", label="Is channel A better than channel B (ROAS)?",
                     params=[MenuParam(name="a", label="Channel A", options=ch), MenuParam(name="b", label="Channel B", options=ch)]),
        MenuTemplate(template_id="change", label="Why did revenue change between two periods?",
                     params=[MenuParam(name="brand", label="Brand", options=br), MenuParam(name="period_a", label="From", options=per),
                             MenuParam(name="period_b", label="To", options=per)]),
        MenuTemplate(template_id="saturation", label="Is this channel saturated?", params=[MenuParam(name="key", label="Channel", options=ch)]),
        MenuTemplate(template_id="drivers", label="What drives a brand's revenue?", params=[MenuParam(name="brand", label="Brand", options=br)]),
        MenuTemplate(template_id="promo", label="Do promotions pay back for a brand?", params=[MenuParam(name="brand", label="Brand", options=br)]),
        MenuTemplate(template_id="explain", label="Explain a concept or how the workbench works",
                     params=[MenuParam(name="topic", label="Topic", options=[s.title for s in knowledge.sections()])]),
    ]


TEMPLATE_TOOL = {"top_channels": ("roi_table", lambda p: {"brand": p.get("brand"), "metric": "profit_return"}),
                 "profitability": ("profitability", lambda p: {"key": p.get("key")}),
                 "compare": ("compare_channels", lambda p: {"a": p.get("a"), "b": p.get("b"), "metric": "roas"}),
                 "change": ("contribution_change", lambda p: {"brand": p.get("brand"), "period_a": p.get("period_a"), "period_b": p.get("period_b")}),
                 "saturation": ("saturation", lambda p: {"key": p.get("key")}),
                 "drivers": ("contributions", lambda p: {"brand": p.get("brand")}),
                 "promo": ("promo_roi", lambda p: {"brand": p.get("brand")}),
                 "explain": ("explain_concept", lambda p: {"query": p.get("topic", "")})}


def _deterministic_sentence(tool: str, out: dict[str, Any]) -> str:
    s = out.get("stats", {})
    t = out.get("table", [])
    if tool == "roi_table" and t:
        top = t[0]
        extra = ""
        if "p_top_beats_second" in s:
            p = s["p_top_beats_second"]
            extra = (f" P({s['top']} beats {s['second']}) = {p:.2f}" + (" so the top two are not distinguishable." if 0.2 < p < 0.8 else "."))
        return (f"Highest {top['metric']}: {top['key']} at {top['mean']} (90% interval {top['p05']} to {top['p95']}); {top['decision_label']}. "
                f"{s.get('profitable_count', 0)} of {s.get('n_channels', len(t))} channel(s) have at least an 8 in 10 chance of making money.{extra}")
    if tool == "compare_channels":
        v = s["verdict"]
        return (f"{s['metric']}: P({s['a']} > {s['b']}) = {s['p_a_beats_b']:.2f}; difference {s['difference_mean']} "
                f"(90% interval {s['difference_p05']} to {s['difference_p95']}). Verdict: {v}.")
    if tool == "profitability":
        return (f"{s['key']}: profit return {s['profit_return_mean']} (90% interval {s['profit_return_p05']} to {s['profit_return_p95']}), "
                f"P(profit return > 1) = {s['p_profit_return_above_1']:.2f}. ROAS {s['roas_mean']} vs breakeven {s['breakeven_roas']}. {out['summary']}.")
    if tool == "contribution_change":
        top = t[0] if t else None
        lead = f" Largest driver change: {top['driver']} {top['change_cr']:+} Cr (90% interval {top['p05_cr']} to {top['p95_cr']})." if top else ""
        return (f"{s['brand']}: predicted revenue change {s['period_a']} to {s['period_b']} = {s['predicted_change_cr']:+} Cr "
                f"(90% interval {s['predicted_change_p05_cr']} to {s['predicted_change_p95_cr']}); actual change {s['actual_observed_change_cr']:+} Cr.{lead} {s.get('note', '')}").strip()
    if tool == "saturation":
        return f"{s['key']}: average ROAS {s['roas_mean']}, marginal ROAS {s['mroas_mean']} (ratio {s['marginal_to_average_ratio']}): {s['state']}."
    if tool == "contributions":
        return f"{s['brand']}: baseline is {s['baseline_share_pct']}% of predicted revenue; the largest driver is {t[0]['driver']} at {t[0]['share_pct']}%." if t else out["summary"]
    if tool == "explain_concept" and t:
        sec = t[0]
        return f"{sec['title']}: {sec['text']} [kb:{sec['id']}]"
    if tool == "promo_roi" and t:
        r = t[0]
        return (f"Brand {r['brand']}: promo ROI {r['promo_roi']} (90% interval {r['promo_roi_p05']} to {r['promo_roi_p95']}) on a discount cost of "
                f"{r['discount_cost_cr']} Cr; promo profit return {r['promo_profit_return']}, P(profitable) = {r['p_profitable']}. [kb:promo-roi]")
    return out.get("summary", "")


class InsightsAgent:
    key = "insights_agent"

    def __init__(self) -> None:
        discover("mmx.tools")

    def menu(self, run_id: str) -> dict[str, Any]:
        cat = catalogue(run_id)
        return {"llm_available": get_gateway().available(), "templates": [m.model_dump() for m in _menu(cat)]}

    def run_template(self, run_id: str, template_id: str, params: dict[str, str]) -> InsightAnswer:
        tool, argf = TEMPLATE_TOOL[template_id]
        args = argf(params)
        rec = self._exec(run_id, tool, args)
        text = _deterministic_sentence(tool, rec.output) if rec.error is None else f"Could not run the question: {rec.error}"
        label = next(m.label for m in _menu(catalogue(run_id)) if m.template_id == template_id)
        picked = [str(v) for v in params.values() if v]
        ans = InsightAnswer(question=label + (f" · {', '.join(picked)}" if picked else ""), intent="menu", answer=text,
                            tool_calls=[rec], source="deterministic", created_at=now_iso(),
                            gates=[GateResult(name="Deterministic template", passed=rec.error is None, detail="Answer written from the tool output by a fixed template")])
        self._log(run_id, ans)
        return ans

    def _exec(self, run_id: str, tool: str, args: dict[str, Any]) -> ToolCallRecord:
        allowed = ARGS.get(tool)
        if allowed is None or tool not in TOOLS or TOOLS.get(tool).stage != STAGE:
            return ToolCallRecord(tool=tool, args=args, error="Tool not allowed in the insights stage")
        clean = {k: v for k, v in (args or {}).items() if k in allowed and v not in (None, "", "null")}
        try:
            out = call(tool, STAGE, run_id=run_id, **clean)
            return ToolCallRecord(tool=tool, args=clean, output=out)
        except AppError as exc:
            return ToolCallRecord(tool=tool, args=clean, error=exc.message)
        except TypeError as exc:
            return ToolCallRecord(tool=tool, args=clean, error=f"Bad arguments: {exc}")

    def ask(self, run_id: str, question: str) -> InsightAnswer:
        t0 = time.perf_counter()
        gw = get_gateway()
        cat = catalogue(run_id)
        if not gw.available():
            ans = InsightAnswer(question=question, intent="menu", source="deterministic", created_at=now_iso(),
                                answer="The language model is off, so free-text questions are unavailable. Use the question menu: same tools, fixed templates.",
                                gates=[GateResult(name="LLM availability", passed=False, detail="Provider none, egress off or circuit breaker open")])
            return ans
        tools = [{"name": n, "description": TOOLS.get(n).description, "args": a} for n, a in ARGS.items()]
        route = gw.chat_json("insights_route", ROUTE_SYSTEM, {"stage": "insights_route", "question": question, "tools": tools, "catalogue": cat}, run_id=run_id)
        calls_made = 1
        if not route.ok or not isinstance(route.data, dict):
            return self._finish(run_id, InsightAnswer(question=question, intent="unknown", source="fallback", llm_calls=calls_made,
                                                      answer="The language model did not respond. Use the question menu below; it runs the same tools.",
                                                      gates=[GateResult(name="Router", passed=False, detail=route.error or "invalid output")]), t0)
        intent = str(route.data.get("intent", "descriptive"))
        if intent == "out_of_scope":
            return self._finish(run_id, InsightAnswer(question=question, intent=intent, source=route.source.value, provider=route.provider, model=route.model,
                                                      llm_calls=calls_made, answer="That is outside what this model can answer. I can answer questions about "
                                                      "ROI, contributions, saturation, model quality and budget scenarios for the brands in this run."), t0)
        records: list[ToolCallRecord] = []
        scenario = None
        if intent == "prescriptive" or route.data.get("scenario_goal"):
            sa = ScenarioAgent().answer(run_id, str(route.data.get("scenario_goal") or question))
            calls_made += sa.llm_calls
            if sa.result:
                scenario = sa.model_dump(mode="json")
                from mmx.contracts.scenario import ScenarioResult

                records.append(ToolCallRecord(tool="scenario", args=sa.request or {}, output={"summary": sa.result["headline"],
                                              "stats": compact(ScenarioResult.model_validate(sa.result)), "table": []}))
            else:
                return self._finish(run_id, InsightAnswer(question=question, intent="prescriptive", answer=sa.narrative, source=route.source.value,
                                                          provider=route.provider, model=route.model, llm_calls=calls_made), t0)
        for c in (route.data.get("calls") or [])[:3]:
            if isinstance(c, dict):
                records.append(self._exec(run_id, str(c.get("tool", "")), c.get("args") if isinstance(c.get("args"), dict) else {}))
        ok_records = [r for r in records if r.error is None]
        if not ok_records:
            return self._finish(run_id, InsightAnswer(question=question, intent=intent, tool_calls=records, source=route.source.value, provider=route.provider,
                                                      model=route.model, llm_calls=calls_made,
                                                      answer="I could not find a tool call that answers this. Try the question menu, or rephrase with a brand or channel name.",
                                                      gates=[GateResult(name="Tool selection", passed=False, detail="; ".join(r.error or "" for r in records) or "no calls")]), t0)

        outputs = [{"tool": r.tool, "args": r.args, "summary": r.output.get("summary"), "stats": r.output.get("stats"), "table": r.output.get("table", [])[:12],
                    **({"definitions": r.output["definitions"]} if r.output.get("definitions") else {})} for r in ok_records]
        kb_ids = [sid for r in ok_records if r.tool in CONCEPT_TOOLS for sid in r.output.get("stats", {}).get("sections", [])]
        concept = intent == "conceptual" or bool(kb_ids)
        only_context = all(r.tool in CONTEXT_TOOLS for r in ok_records)
        try:
            mtypes = media_type_map(run_id)
        except Exception:
            mtypes = {}
        gates: list[GateResult] = []
        feedback = None
        regenerated = False
        final = None
        kinds: list[str] = []
        for attempt in range(2):
            payload: dict[str, Any] = {"stage": "insights_compose", "question": question, "tool_outputs": outputs}
            if feedback:
                payload["feedback"] = feedback
            comp = gw.chat_json("insights_compose", COMPOSE_SYSTEM, payload, run_id=run_id)
            calls_made += 1
            if not comp.ok or not isinstance(comp.data, dict):
                gates.append(GateResult(name="Compose", passed=False, detail=comp.error or "invalid output"))
                break
            text = str(comp.data.get("answer", "")).strip()
            g_ok, bad = numeric_grounding(text, outputs, question)
            if only_context:  # definitions and run history are not claims about measured effects
                c_ok, fails, kinds = True, [], []
            else:
                c_ok, fails, kinds = check_claims(text, [{"tool": r.tool, "output": r.output} for r in ok_records])
            k_ok, k_msg = citation_gate(text, kb_ids, required=concept)
            t_ok, t_msg = threshold_gate(text, outputs, knowledge.thresholds(kb_ids))
            w_ok, w_msg = wording_gate(text)
            y_ok, y_msg = type_gate(text, mtypes)
            sfx = " (retry)" if attempt else ""
            gates.append(GateResult(name=f"Numeric grounding{sfx}", passed=g_ok,
                                    detail="Every number appears in this turn's tool outputs" if g_ok else "Not in tool outputs: " + ", ".join(bad[:6])))
            gates.append(GateResult(name=f"Claim-type check{sfx}", passed=c_ok,
                                    detail=("Claims supported: " + (", ".join(kinds) or "none detected")) if c_ok else "; ".join(fails)))
            gates.append(GateResult(name=f"Rules and thresholds{sfx}", passed=t_ok and y_ok and w_ok,
                                    detail="; ".join(m for ok, m in ((t_ok, t_msg), (y_ok, y_msg), (w_ok, w_msg)) if not ok) or "Thresholds, media types and wording match"))
            if concept:
                gates.append(GateResult(name=f"Knowledge citations{sfx}", passed=k_ok, detail=k_msg))
            if g_ok and c_ok and k_ok and t_ok and w_ok and y_ok and text:
                final = text
                regenerated = attempt > 0
                break
            problems = (["numbers not in tool outputs: " + ", ".join(bad[:6])] if not g_ok else []) + (fails if not c_ok else []) + \
                [m for ok, m in ((k_ok, k_msg), (t_ok, t_msg), (w_ok, w_msg), (y_ok, y_msg)) if not ok]
            feedback = "Your previous answer failed checks: " + "; ".join(problems) + ". Rewrite using only the tool outputs."
        fell_back = final is None
        if fell_back and concept and kb_ids:
            sec = knowledge.get(kb_ids[0])
            final = f"From the methodology: {sec.title}. {sec.body} [kb:{sec.id}]" if sec else "See the Methodology page."
        elif fell_back:
            final = ("The data doesn't support a firm conclusion beyond the table below. "
                     + " ".join(_deterministic_sentence(r.tool, r.output) for r in ok_records if r.tool != "scenario")).strip()
            if scenario:
                final += " " + scenario["narrative"]
        ans = InsightAnswer(question=question, intent=intent, answer=final, tool_calls=records, gates=gates, claim_types=kinds, source=route.source.value,
                            provider=route.provider, model=route.model, llm_calls=calls_made, regenerated=regenerated, fell_back_to_table=fell_back, scenario=scenario)
        return self._finish(run_id, ans, t0)

    def _finish(self, run_id: str, ans: InsightAnswer, t0: float) -> InsightAnswer:
        ans.latency_ms = int((time.perf_counter() - t0) * 1000)
        ans.created_at = now_iso()
        self._log(run_id, ans)
        return ans

    def _log(self, run_id: str, ans: InsightAnswer) -> None:
        get_store().append_jsonl(run_id, "insights.jsonl", ans.model_dump(mode="json"))

    def history(self, run_id: str) -> list[dict[str, Any]]:
        return get_store().read_jsonl(run_id, "insights.jsonl")[-30:]
