"""Model Agent: read diagnostics -> propose ONE change -> refit -> compare on the locked scorecard (design 4, 9.4a, 19.8).

- Candidate changes come from deterministic rules (sampler settings, one Fourier harmonic up to a cap,
  the fallback specification). The LLM only orders them and explains; it cannot invent a change.
- Each experiment is a new model version with its parent and change recorded (experiment log).
  Nothing is overwritten; a worse experiment is simply not carried forward.
- Collinearity and prior-dominated channels cannot be fixed by refitting: the agent says so and
  recommends a lift study (calibration protocol) or a geo test.
- Choosing the champion is Tier 2: the agent recommends; a human makes it active.
"""

from __future__ import annotations

import time

from mmx.agents import AGENTS
from mmx.agents.base import AgentContext, BaseAgent
from mmx.contracts.agents import AgentRunStatus, DiagnosticBrief, EventKind
from mmx.contracts.common import Source
from mmx.core.config import get_settings
from mmx.core.registry import discover
from mmx.core.storage import now_iso
from mmx.llm.gateway import get_gateway
from mmx.model.service import ModelService
from mmx.tools import call

SYSTEM = """You are the Model Agent for a Bayesian marketing-mix model. You receive the locked scorecard of the current model,
candidate experiments (each exactly one change, produced by deterministic rules) and advisory findings that refits cannot fix.
Order the candidates by expected benefit (most likely to fix a failing or warning check first) and explain in one sentence each.
You cannot invent changes or edit the scorecard. Keep the summary under 60 words and mention any advisory remedy (lift study, geo test).
Return JSON: {"order": [candidate ids], "reasons": {"id": str}, "summary": str}"""

MAX_EXPERIMENTS = 2


class ModelAgent(BaseAgent):
    key = "model_agent"
    stage = "model"

    def __init__(self) -> None:
        discover("mmx.tools")
        self.ms = ModelService()

    def _base(self, run_id: str):
        st = self.ms.store.load(run_id)
        mid = st.meta.get("active_model")
        if mid:
            return self.ms.get(run_id, mid)
        done = [v for v in self.ms.list(run_id) if v.status == "completed"]
        return done[0] if done else None

    def _plan(self, ctx: AgentContext, diag: dict) -> tuple[list[dict], Source, str]:
        cands = diag["candidates"]
        v = diag["model"]
        payload = {"stage": "model_diagnose",
                   "scorecard": [{"check": r.check, "value": r.value, "status": r.status} for r in v.scorecard],
                   "candidates": [{"id": c["id"], "change": c["change"], "evidence": c["evidence"]} for c in cands],
                   "advisories": [{"kind": a["kind"], "finding": a["finding"][:150]} for a in diag["advisories"][:6]],
                   "counts": {"candidates": len(cands), "advisories": len(diag["advisories"])}}
        res = get_gateway().chat_json("model_agent_plan", SYSTEM, payload, run_id=ctx.run_id)
        ctx.update(llm_calls=ctx.agent_run.llm_calls + (1 if res.provider not in ("", "none") else 0))
        if not res.ok or not isinstance(res.data, dict):
            ctx.emit(EventKind.LLM, f"LLM not used ({res.error}). Using the fixed, pre-declared candidate order.", Source.DETERMINISTIC)
            return cands, Source.DETERMINISTIC, ""
        ids = {c["id"]: c for c in cands}
        order = [i for i in res.data.get("order", []) if isinstance(i, str) and i in ids]
        bad = [i for i in res.data.get("order", []) if i not in ids]
        if bad:
            ctx.emit(EventKind.PLAN, f"Ignored unknown candidate(s) {bad[:3]} (guardrail).", res.source)
        ordered = [ids[i] for i in order] + [c for c in cands if c["id"] not in order]
        reasons = res.data.get("reasons", {}) if isinstance(res.data.get("reasons"), dict) else {}
        for c in ordered:
            c["reason"] = str(reasons.get(c["id"], ""))[:200]
        summary = str(res.data.get("summary", ""))[:400]
        ctx.emit(EventKind.LLM, f"{res.provider}/{res.model} ordered {len(ordered)} candidate(s) in {res.latency_ms} ms.", res.source,
                 provider=res.provider, model=res.model, summary=summary)
        return ordered, res.source, summary

    def _wait(self, ctx: AgentContext, run_id: str, model_id: str) -> object:
        s = get_settings()
        t0, last = time.time(), ""
        while time.time() - t0 < s.fit_timeout_quick_s + 60:
            v = self.ms.get(run_id, model_id)
            if v.phase != last:
                ctx.emit(EventKind.INFO, f"{model_id}: {v.phase}", Source.DETERMINISTIC)
                last = v.phase
            if v.status in ("completed", "failed"):
                return v
            time.sleep(4)
        return self.ms.get(run_id, model_id)

    def loop(self, ctx: AgentContext) -> None:
        run_id = ctx.run_id
        ctx.update(llm_mode=get_gateway().s.llm_provider if get_gateway().available() else "deterministic")
        base = self._base(run_id)
        if base is None:
            ctx.emit(EventKind.ESCALATE, "No completed model to diagnose. Fit a quick model first.")
            return self._finish(ctx, AgentRunStatus.ESCALATED, "No model", [], ["Run a quick fit on the Model page"])
        start = base
        ctx.emit(EventKind.INFO, f"Model Agent started on {base.model_id}. The locked scorecard decides; the agent cannot edit it.")
        tried: list[str] = []
        log: list[str] = []
        advisories: list[dict] = []
        for it in range(1, MAX_EXPERIMENTS + 1):
            ctx.update(iterations=it)
            diag = call("diagnose_model", self.stage, run_id=run_id, model_id=base.model_id, tried=tried)
            advisories = diag["advisories"]
            f, w, err = diag["score"]
            ctx.emit(EventKind.OBSERVE, f"Iteration {it}: {base.model_id} has {f} fail(s), {w} warning(s), error {err:.1f}%. "
                     f"{len(diag['candidates'])} candidate change(s), {len(advisories)} advisory finding(s).",
                     fails=f, warns=w, error=err)
            if it == 1:
                for a in advisories[:5]:
                    ctx.emit(EventKind.OBSERVE, f"{a['finding']} Remedy: {a['remedy']}", Source.DETERMINISTIC, finding=a["kind"])
            if not diag["candidates"]:
                ctx.emit(EventKind.PLAN, "No refit change is indicated by the scorecard.", Source.DETERMINISTIC)
                break
            ordered, src, _ = self._plan(ctx, diag)
            cand = ordered[0]
            tried.append(cand["id"])
            ctx.emit(EventKind.PLAN, f"One change: {cand['change']}. Evidence: {cand['evidence']}. {cand.get('reason', '')}".strip(), src, candidate=cand["id"])
            try:
                v = call("start_experiment", self.stage, run_id=run_id, parent=base, overrides=cand["overrides"], change=cand["change"])
            except Exception as exc:
                ctx.emit(EventKind.ESCALATE, f"Could not start the refit: {exc}")
                return self._finish(ctx, AgentRunStatus.ESCALATED, "Fit could not start", log, ["Wait for the running fit, then re-run the Model Agent"])
            ctx.emit(EventKind.ACT, f"Refit started: {v.model_id} ({v.spec.mode.value}, parent {base.model_id}).", Source.DETERMINISTIC, model_id=v.model_id)
            v = self._wait(ctx, run_id, v.model_id)
            if v.status != "completed":
                ctx.emit(EventKind.VERIFY, f"Experiment {v.model_id} failed ({v.error}). Parent kept.", Source.DETERMINISTIC)
                log.append(f"{cand['change']}: failed")
                continue
            cmp = call("compare_models", self.stage, run_id=run_id, new_id=v.model_id, old_id=base.model_id)
            if cmp["better"]:
                ctx.emit(EventKind.VERIFY, f"Kept: {v.model_id} is better on the locked scorecard ({cmp['reason']}).", Source.DETERMINISTIC, model_id=v.model_id)
                log.append(f"{cand['change']}: kept ({cmp['reason']})")
                base = v
            else:
                ctx.emit(EventKind.VERIFY, f"Not kept: {cmp['reason']}. Parent {base.model_id} stays the candidate.", Source.DETERMINISTIC, model_id=v.model_id)
                log.append(f"{cand['change']}: not kept ({cmp['reason']})")
        remedies = [f"{a['finding']} {a['remedy']}" for a in advisories[:2]]
        if base.model_id != start.model_id:
            ctx.emit(EventKind.ESCALATE, f"Recommend {base.model_id} as champion. Choosing the champion needs your approval: make it active on the Model page.")
            return self._finish(ctx, AgentRunStatus.ESCALATED, "Champion recommendation awaiting approval", log,
                                [f"Make {base.model_id} active (Tier 2: human decision)"] + remedies)
        if remedies:
            ctx.emit(EventKind.ESCALATE, "Refits cannot fix what remains: it needs outside evidence (lift study or geo test).")
            return self._finish(ctx, AgentRunStatus.ESCALATED, "Needs outside evidence", log, remedies)
        ctx.emit(EventKind.DONE, f"{start.model_id} stays the champion; nothing further indicated.", Source.DETERMINISTIC)
        return self._finish(ctx, AgentRunStatus.COMPLETED, "Done", log)

    def _finish(self, ctx, status, reason, tried, options=None):
        brief = None if status == AgentRunStatus.COMPLETED else DiagnosticBrief(reason=reason, tried=tried, remaining_issues=[],
                                                                                 options=options or ["Continue in Manual mode on the Model page."])
        ctx.update(status=status, finished_at=now_iso(), brief=brief)


AGENTS.add(ModelAgent.key, ModelAgent())
