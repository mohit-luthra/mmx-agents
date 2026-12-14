"""Data Agent: turns messy files into a model-ready panel.

Loop: observe (validate) -> plan (LLM chooses among the validators' own fix
options, or deterministic defaults) -> act (Tier 1 applied, Tier 2 proposed
for approval) -> verify (re-validate) -> repeat up to N, stop on no progress
or oscillation, escalate with a Diagnostic Brief.

The LLM never invents a fix or a number: it picks an option index per issue,
and every choice is validated before anything runs.
"""

from __future__ import annotations

from typing import Any

from mmx.agents import AGENTS
from mmx.agents.base import AgentContext, BaseAgent
from mmx.contracts.agents import AgentRunStatus, DiagnosticBrief, EventKind
from mmx.contracts.approvals import ProposalStatus
from mmx.contracts.common import Source, Tier
from mmx.core.config import get_settings
from mmx.core.registry import discover
from mmx.core.storage import now_iso
from mmx.llm.gateway import get_gateway
from mmx.pipeline.service import RunService
from mmx.tools import call

SYSTEM = """You are the Data Agent in a marketing-mix-modelling platform.
You receive data-quality issues found by deterministic validators. Each issue lists numbered fix options,
each with a tier: tier 1 = mechanical with proof (applied automatically), tier 2 = changes meaning (a human approves).
For each issue choose exactly one option index, or null to leave it for the analyst.
Rules: choose only from the listed options; never invent fixes, parameters or numbers; prefer the option whose
rationale best matches the evidence; keep each reason under 25 words and refer to the evidence.
Return JSON: {"decisions": [{"issue_id": str, "option": int|null, "reason": str}], "summary": str}"""


class DataAgent(BaseAgent):
    key = "data_agent"
    stage = "data"

    def __init__(self) -> None:
        discover("mmx.tools")
        self.svc = RunService()

    # --------------------------------------------------------------- plan
    def _actionable(self, run_id: str):
        st = self.svc.get(run_id)
        pending = {p.issue_id for p in st.proposals if p.status in (ProposalStatus.PENDING, ProposalStatus.APPROVED)}
        out = []
        for i in st.issues:
            if not i.candidates or i.issue_id in pending:
                continue
            opts = [k for k, c in enumerate(i.candidates) if not self.svc.is_rejected(st, i.issue_id, c.fix_code, c.params)]
            if opts:
                out.append((i, opts))
        return out

    def _plan(self, ctx: AgentContext, items) -> tuple[dict[str, tuple[int | None, str]], Source]:
        payload: dict[str, Any] = {
            "stage": "data_repair",
            "counts": {"issues": len(items)},
            "issues": [{
                "issue_id": i.issue_id, "check": i.validator, "title": i.title, "severity": i.severity.value,
                "brand": i.brand, "media": i.media,
                "evidence": {k: v for k, v in i.evidence.items() if not isinstance(v, (list, dict)) or k in ("log10_ratio_by_media",)},
                "options": [{"option": k, "fix": i.candidates[k].fix_code, "tier": int(i.candidates[k].tier), "rationale": i.candidates[k].rationale} for k in opts],
            } for i, opts in items],
        }
        res = get_gateway().chat_json("data_agent_plan", SYSTEM, payload, run_id=ctx.run_id)
        ctx.update(llm_calls=ctx.agent_run.llm_calls + (1 if res.provider != "none" else 0))
        default = {i.issue_id: (opts[0], "Default: first option from the validator (deterministic).") for i, opts in items}
        if not res.ok or not res.data:
            ctx.emit(EventKind.LLM, f"LLM not used ({res.error}). Planning with deterministic defaults.", Source.DETERMINISTIC if res.provider == "none" else Source.FALLBACK)
            return default, Source.DETERMINISTIC
        ctx.emit(EventKind.LLM, f"{res.provider}/{res.model} planned {len(items)} issue(s) in {res.latency_ms} ms.", res.source,
                 provider=res.provider, model=res.model, latency_ms=res.latency_ms, tokens_in=res.tokens_in, tokens_out=res.tokens_out,
                 summary=str(res.data.get("summary", ""))[:300])
        allowed = {i.issue_id: set(opts) for i, opts in items}
        plan = dict(default)
        for d in res.data.get("decisions", []) if isinstance(res.data.get("decisions"), list) else []:
            iid, opt = d.get("issue_id"), d.get("option")
            if iid not in allowed:
                ctx.emit(EventKind.PLAN, f"Ignored a decision for unknown issue '{str(iid)[:40]}' (guardrail).", Source.LIVE)
                continue
            if opt is None:
                plan[iid] = (None, str(d.get("reason", ""))[:200] or "Left for the analyst.")
            elif isinstance(opt, int) and opt in allowed[iid]:
                plan[iid] = (opt, str(d.get("reason", ""))[:200])
            else:
                ctx.emit(EventKind.PLAN, f"Rejected invalid option {opt!r} for {iid}; using the default (guardrail).", Source.LIVE)
        return plan, res.source

    # --------------------------------------------------------------- loop
    def loop(self, ctx: AgentContext) -> None:
        s = get_settings()
        run_id = ctx.run_id
        tried: list[str] = []
        resolved_by_agent: set[str] = set()
        ctx.update(llm_mode=get_gateway().s.llm_provider if get_gateway().available() else "deterministic")
        ctx.emit(EventKind.INFO, "Data Agent started. Raw files are read-only; every change is a recipe step.")

        for it in range(1, s.agent_max_iterations + 1):
            ctx.update(iterations=it)
            st = call("validate_dataset", self.stage, run_id=run_id)
            open_ids = {i.issue_id for i in st.issues}
            back = resolved_by_agent & open_ids
            if back:
                ctx.emit(EventKind.ESCALATE, f"Oscillation: {len(back)} issue(s) came back after being fixed. Stopping.")
                return self._finish(ctx, AgentRunStatus.ESCALATED, "Oscillation detected", tried)
            items = self._actionable(run_id)
            ctx.emit(EventKind.OBSERVE, f"Iteration {it}: {len(st.issues)} open issue(s), {len(items)} actionable.",
                     issues=len(st.issues), actionable=len(items))
            if not items:
                break
            plan, src = self._plan(ctx, items)
            acted = 0
            for issue, _ in items:
                opt, reason = plan[issue.issue_id]
                if opt is None:
                    ctx.emit(EventKind.PLAN, f"Left for analyst: {issue.title}. {reason}", src)
                    continue
                cand = issue.candidates[opt]
                try:
                    if cand.tier == Tier.MEANING:
                        p = call("propose_fix", self.stage, run_id=run_id, issue_id=issue.issue_id, option=opt, rationale=reason)
                        ctx.emit(EventKind.ACT, f"Proposed for approval: {cand.fix_code} on '{issue.title}'. {reason}", src,
                                 proposal_id=p.proposal_id, fix_code=cand.fix_code, tier=2, decision="agent")
                    else:
                        step = call("apply_mechanical_fix", self.stage, run_id=run_id, issue_id=issue.issue_id, option=opt)
                        resolved_by_agent.add(issue.issue_id)
                        ctx.emit(EventKind.ACT, f"Applied {cand.fix_code} (tier 1, proof: {cand.rationale})", Source.DETERMINISTIC,
                                 step_id=step.step_id, fix_code=cand.fix_code, tier=1, decision="deterministic tool")
                    tried.append(f"{cand.fix_code} on {issue.title}")
                    acted += 1
                except Exception as exc:
                    ctx.emit(EventKind.ESCALATE, f"Could not act on '{issue.title}': {exc}")
            after = call("validate_dataset", self.stage, run_id=run_id)
            new = {i.issue_id for i in after.issues} - open_ids
            ctx.emit(EventKind.VERIFY, f"Re-validated: {len(open_ids - {i.issue_id for i in after.issues})} resolved, "
                     f"{len(new)} newly surfaced, {len(after.issues)} open.", resolved=len(open_ids - {i.issue_id for i in after.issues}), new=len(new))
            if acted == 0:
                break

        st = self.svc.get(run_id)
        pending = [p for p in st.proposals if p.status == ProposalStatus.PENDING]
        remaining = [i for i in st.issues if i.candidates]
        if pending:
            ctx.emit(EventKind.ESCALATE, f"{len(pending)} change(s) need your approval in the Approvals inbox. Re-run the agent after deciding.")
            return self._finish(ctx, AgentRunStatus.ESCALATED, "Awaiting human approval", tried,
                                [f"Review {len(pending)} proposal(s) with their before/after previews", "Re-run the Data Agent to continue"])
        panel_st = call("build_panel", self.stage, run_id=run_id)
        if panel_st.panel and panel_st.panel.model_ready:
            ctx.emit(EventKind.DONE, "Panel is model-ready: unique keys, spend reconciles, no open blockers.", Source.DETERMINISTIC)
            return self._finish(ctx, AgentRunStatus.COMPLETED, "Done", tried)
        reasons = panel_st.panel.blocking_reasons if panel_st.panel else []
        ctx.emit(EventKind.ESCALATE, "Panel not model-ready: " + "; ".join(reasons))
        return self._finish(ctx, AgentRunStatus.ESCALATED, "Panel not model-ready", tried,
                            ["Resolve the remaining issues in Manual mode"] + reasons, [i.title for i in remaining])

    def _finish(self, ctx, status, reason, tried, options=None, remaining=None):
        brief = None if status == AgentRunStatus.COMPLETED else DiagnosticBrief(
            reason=reason, tried=tried[-20:], remaining_issues=remaining or [],
            options=options or ["Continue in Manual mode with the same tools."])
        ctx.update(status=status, finished_at=now_iso(), brief=brief)


AGENTS.add(DataAgent.key, DataAgent())
