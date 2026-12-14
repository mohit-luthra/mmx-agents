"""Run operations. The single execution surface used by the API, the agents and the CLI.

Agents and humans call exactly these functions; there is no separate agent path.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from mmx.approvals.tokens import issue_token, verify_token
from mmx.contracts.approvals import ApprovalToken, Proposal, ProposalStatus
from mmx.contracts.common import Actor, Severity, StageStatus, Tier
from mmx.contracts.data import FileRole
from mmx.contracts.issues import FixCandidate, Issue
from mmx.contracts.recipe import RecipeStep
from mmx.contracts.runs import FileInfo, RunKind, RunState, RunSummary
from mmx.core.errors import AppError, ErrorCode
from mmx.core.hashing import hash_obj
from mmx.core.storage import RunStore, atomic_write_text, get_store, now_iso
from mmx.data.loaders import detect_role, read_table
from mmx.data.profiler import profile
from mmx.fixes import FIXES, preview
from mmx.pipeline import engine, panel


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def _new_run_id() -> str:
    from datetime import datetime
    return datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]


class RunService:
    def __init__(self, store: RunStore | None = None) -> None:
        self.store = store or get_store()

    # ------------------------------------------------------------- create
    def create_synthetic(self, seed: int, mode: str = "matched", name: str | None = None) -> RunState:
        from mmx.synth.generator import generate

        ds = generate(seed, mode)  # type: ignore[arg-type]
        run_id = _new_run_id()
        state = RunState(run_id=run_id, name=name or f"Synthetic FMCG · seed {seed} · {mode}", kind=RunKind.SYNTHETIC,
                         created_at=now_iso(), seed=seed, synth_mode=mode)
        for fname, df in ds.files.items():
            sha = self.store.write_raw(run_id, fname, df)
            state.files.append(FileInfo(filename=fname, role=detect_role(fname, df), rows=len(df), sha=sha))
        tdir = self.store.truth_dir(run_id)
        atomic_write_text(tdir / "sealed_truth.json", json.dumps(ds.truth, indent=2, default=float))
        for fname, df in ds.clean_files.items():
            (tdir / "clean").mkdir(parents=True, exist_ok=True)
            df.to_csv(tdir / "clean" / fname, index=False)
        state.meta["planted_count"] = len(ds.planted)
        self.store.save(state)
        self._log(run_id, Actor.SYSTEM, "run_created", {"kind": "synthetic", "seed": seed, "mode": mode})
        st = self.revalidate(run_id)
        with self.store.edit(run_id) as s2:
            s2.meta["initial_validators"] = sorted({i.validator for i in st.issues})
        return self.get(run_id)

    def evaluation(self, run_id: str) -> dict[str, Any]:
        """Detection recall against the sealed planted list. Human-facing only; no agent tool exposes truth."""
        state = self.get(run_id)
        p = self.store.truth_dir(run_id) / "sealed_truth.json"
        if state.kind != RunKind.SYNTHETIC or not p.exists():
            raise AppError(ErrorCode.NOT_FOUND, "Evaluation is available for synthetic runs only")
        truth = json.loads(p.read_text(encoding="utf-8"))
        fired = set(state.meta.get("initial_validators", []))
        rows = [{"planted": x["key"], "description": x["description"], "expected_check": x["expected_validator"],
                 "detected": x["expected_validator"] in fired} for x in truth["planted"]]
        hit = sum(r["detected"] for r in rows)
        return {"run_id": run_id, "seed": state.seed, "mode": state.synth_mode, "planted": len(rows), "detected": hit,
                "recall": hit / len(rows) if rows else None, "rows": rows,
                "note": "Detection is scored on the first validation pass, before any repair."}

    def create_from_uploads(self, uploads: list[tuple[str, bytes]], name: str | None = None) -> RunState:
        if not uploads:
            raise AppError(ErrorCode.VALIDATION, "No files uploaded", fix="Select one or more CSV/Excel files.")
        parsed = [(fn, read_table(fn, content)) for fn, content in uploads]  # fails before anything is written
        run_id = _new_run_id()
        state = RunState(run_id=run_id, name=name or f"Upload · {len(uploads)} files", kind=RunKind.UPLOAD, created_at=now_iso())
        for fn, df in parsed:
            fname = fn.rsplit("/", 1)[-1].rsplit(".", 1)[0] + ".csv"
            sha = self.store.write_raw(run_id, fname, df)
            state.files.append(FileInfo(filename=fname, role=detect_role(fname, df), rows=len(df), sha=sha))
        self.store.save(state)
        self._log(run_id, Actor.HUMAN, "run_created", {"kind": "upload", "files": [f.filename for f in state.files]})
        return self.revalidate(run_id)

    # ------------------------------------------------------------- read
    def get(self, run_id: str) -> RunState:
        return self.store.load(run_id)

    def summaries(self) -> list[RunSummary]:
        return [RunSummary(run_id=s.run_id, name=s.name, kind=s.kind, created_at=s.created_at, seed=s.seed,
                           open_issues=sum(1 for i in s.issues if not i.resolved),
                           pending_approvals=sum(1 for p in s.proposals if p.status == ProposalStatus.PENDING),
                           stages=s.stages) for s in self.store.list_runs()]

    def dataset_version(self, run_id: str) -> str:
        return engine.dataset_version(self.get(run_id))

    def table_page(self, run_id: str, filename: str, offset: int = 0, limit: int = 50, only_flagged: bool = False) -> dict[str, Any]:
        ws = engine.build_working(self.store, self.get(run_id))
        if filename not in ws.files:
            raise AppError(ErrorCode.NOT_FOUND, f"File '{filename}' not in run")
        df = ws.files[filename]
        if only_flagged:
            df = df[(df["_flags"] != "") | df["_exclude"]]
        page = df.iloc[offset: offset + limit]
        return {"filename": filename, "total": int(len(df)), "offset": offset, "columns": list(df.columns),
                "rows": json.loads(page.to_json(orient="records", date_format="iso"))}

    # ------------------------------------------------------------- validate
    def revalidate(self, run_id: str) -> RunState:
        with self.store.edit(run_id) as state:
            ws = engine.build_working(self.store, state)
            state.profile = profile(ws)
            prev = {i.issue_id for i in state.issues}
            state.issues = engine.validate(ws)
            state.stages["ingest"] = StageStatus.OK
            sev = {i.severity for i in state.issues}
            state.stages["validate"] = (StageStatus.BLOCKED if Severity.BLOCKER in sev
                                        else StageStatus.WARN if Severity.WARN in sev else StageStatus.OK)
            pending = any(p.status == ProposalStatus.PENDING for p in state.proposals)
            open_fixable = any(i.candidates for i in state.issues)
            state.stages["repair"] = StageStatus.WARN if (pending or open_fixable) else StageStatus.OK
            # proposals whose issue disappeared are no longer actionable
            current = {i.issue_id for i in state.issues}
            for p in state.proposals:
                if p.status == ProposalStatus.PENDING and p.issue_id not in current:
                    p.status, p.decision_note = ProposalStatus.EXPIRED, "Issue no longer present"
            state.meta["resolved_since_last"] = sorted(prev - current)
        return self.get(run_id)

    # ------------------------------------------------------------- repair
    def _issue(self, state: RunState, issue_id: str) -> Issue:
        for i in state.issues:
            if i.issue_id == issue_id:
                return i
        raise AppError(ErrorCode.NOT_FOUND, f"Issue '{issue_id}' is not open", fix="Re-run validation; it may already be resolved.")

    def _candidate(self, issue: Issue, index: int) -> FixCandidate:
        if not 0 <= index < len(issue.candidates):
            raise AppError(ErrorCode.FIX_NOT_APPLICABLE, f"Issue has no fix option #{index}")
        return issue.candidates[index]

    def preview_fix(self, run_id: str, fix_code: str, params: dict[str, Any]):
        engine.ensure_plugins()
        ws = engine.build_working(self.store, self.get(run_id))
        return preview(ws, fix_code, params)

    def apply_mechanical(self, run_id: str, issue_id: str, candidate: int, actor: Actor) -> RecipeStep:
        """Tier 0/1 only: has deterministic proof, runs without approval (logged, undoable)."""
        state = self.get(run_id)
        cand = self._candidate(self._issue(state, issue_id), candidate)
        if cand.tier == Tier.MEANING:
            raise AppError(ErrorCode.APPROVAL_REQUIRED, "This fix changes what the model means and needs approval",
                           fix="Create a proposal and approve it.")
        return self._apply(run_id, issue_id, cand.fix_code, cand.params, cand.tier, actor, None)

    def propose(self, run_id: str, issue_id: str, candidate: int, actor: Actor, rationale: str | None = None) -> Proposal:
        state = self.get(run_id)
        issue = self._issue(state, issue_id)
        cand = self._candidate(issue, candidate)
        if self.is_rejected(state, issue_id, cand.fix_code, cand.params):
            raise AppError(ErrorCode.FIX_NOT_APPLICABLE, "This exact fix was already rejected for this dataset")
        for p in state.proposals:
            if p.status == ProposalStatus.PENDING and p.issue_id == issue_id and p.fix_code == cand.fix_code and p.params == cand.params:
                return p
        prop = Proposal(
            proposal_id=_new_id("prop"), issue_id=issue_id, fix_code=cand.fix_code, params=self._with_issue(cand, issue_id),
            tier=cand.tier, rationale=rationale or cand.rationale, evidence=issue.evidence,
            preview=self.preview_fix(run_id, cand.fix_code, self._with_issue(cand, issue_id)),
            proposed_by=actor, created_at=now_iso(),
        )
        with self.store.edit(run_id) as st:
            st.proposals.append(prop)
            st.stages["repair"] = StageStatus.WARN
        self._log(run_id, actor, "proposed", {"proposal_id": prop.proposal_id, "fix_code": prop.fix_code, "params": prop.params})
        return prop

    def approve(self, run_id: str, proposal_id: str, user: str, note: str | None = None) -> tuple[Proposal, ApprovalToken]:
        state = self.get(run_id)
        prop = self._proposal(state, proposal_id)
        if prop.status != ProposalStatus.PENDING:
            raise AppError(ErrorCode.APPROVAL_INVALID, f"Proposal is {prop.status.value}, not pending")
        tok = issue_token(prop, run_id, engine.dataset_version(state), user)
        with self.store.edit(run_id) as st:
            p = self._proposal(st, proposal_id)
            p.status, p.decided_by, p.decided_at, p.decision_note = ProposalStatus.APPROVED, user, now_iso(), note
        self._log(run_id, Actor.HUMAN, "approved", {"proposal_id": proposal_id, "user": user, "expires_at": tok.expires_at})
        return self.get_proposal(run_id, proposal_id), tok

    def apply_approved(self, run_id: str, proposal_id: str, token: ApprovalToken) -> RecipeStep:
        state = self.get(run_id)
        prop = self._proposal(state, proposal_id)
        if prop.status != ProposalStatus.APPROVED:
            raise AppError(ErrorCode.APPROVAL_REQUIRED, "Proposal is not approved")
        verify_token(token, prop, run_id, engine.dataset_version(state))
        step = self._apply(run_id, prop.issue_id, prop.fix_code, prop.params, prop.tier, Actor.HUMAN, proposal_id)
        with self.store.edit(run_id) as st:
            self._proposal(st, proposal_id).status = ProposalStatus.APPLIED
        return step

    def reject(self, run_id: str, proposal_id: str, user: str, note: str | None = None) -> Proposal:
        with self.store.edit(run_id) as st:
            p = self._proposal(st, proposal_id)
            p.status, p.decided_by, p.decided_at, p.decision_note = ProposalStatus.REJECTED, user, now_iso(), note
            st.meta.setdefault("rejected", []).append(hash_obj([p.issue_id, p.fix_code, p.params]))
        self._log(run_id, Actor.HUMAN, "rejected", {"proposal_id": proposal_id, "note": note})
        return self.get_proposal(run_id, proposal_id)

    def is_rejected(self, state: RunState, issue_id: str, fix_code: str, params: dict[str, Any]) -> bool:
        cand = FixCandidate(fix_code=fix_code, params=params, tier=Tier.MEANING, rationale="")
        return hash_obj([issue_id, fix_code, self._with_issue(cand, issue_id)]) in set(state.meta.get("rejected", []))

    def undo(self, run_id: str, step_id: str, user: str) -> RunState:
        with self.store.edit(run_id) as st:
            for s in st.recipe:
                if s.step_id == step_id:
                    s.undone = True
                    break
            else:
                raise AppError(ErrorCode.NOT_FOUND, f"Recipe step '{step_id}' not found")
        self._log(run_id, Actor.HUMAN, "undone", {"step_id": step_id, "user": user})
        return self.revalidate(run_id)

    # ------------------------------------------------------------- panel
    def build_panel(self, run_id: str) -> RunState:
        state = self.get(run_id)
        ws = engine.build_working(self.store, state)
        tables = panel.build_tables(ws)
        blockers = [f"Open blocker: {i.title}" for i in state.issues if i.severity == Severity.BLOCKER]
        summary = panel.summarise(ws, tables, blockers)
        panel.write_tables(tables, self.store.run_dir(run_id) / "panel")
        with self.store.edit(run_id) as st:
            st.panel = summary
            st.stages["panel"] = StageStatus.OK if summary.model_ready else StageStatus.BLOCKED
            st.meta["merge_cells"] = sorted(set(ws.notes.get("merge_cells", [])))
        self._log(run_id, Actor.SYSTEM, "panel_built", {"model_ready": summary.model_ready})
        return self.get(run_id)

    # ------------------------------------------------------------- internals
    @staticmethod
    def _with_issue(cand: FixCandidate, issue_id: str) -> dict[str, Any]:
        return {**cand.params, "issue_id": issue_id} if cand.fix_code == "ACKNOWLEDGE" else dict(cand.params)

    def _apply(self, run_id, issue_id, fix_code, params, tier, actor, approval_id) -> RecipeStep:
        engine.ensure_plugins()
        state = self.get(run_id)
        if fix_code == "ACKNOWLEDGE":
            params = {**params, "issue_id": issue_id}
        ws = engine.build_working(self.store, state)
        FIXES.get(fix_code).apply(ws, params)  # dry run: fails here, not mid-replay
        step = RecipeStep(step_id=_new_id("step"), fix_code=fix_code, params=params, tier=tier, issue_id=issue_id,
                          applied_by=actor, approval_id=approval_id, applied_at=now_iso())
        with self.store.edit(run_id) as st:
            st.recipe.append(step)
        self._log(run_id, actor, "applied", {"step_id": step.step_id, "fix_code": fix_code, "tier": int(tier), "issue_id": issue_id})
        self.revalidate(run_id)
        return step

    def _proposal(self, state: RunState, proposal_id: str) -> Proposal:
        for p in state.proposals:
            if p.proposal_id == proposal_id:
                return p
        raise AppError(ErrorCode.NOT_FOUND, f"Proposal '{proposal_id}' not found")

    def get_proposal(self, run_id: str, proposal_id: str) -> Proposal:
        return self._proposal(self.get(run_id), proposal_id)

    def _log(self, run_id: str, actor: Actor, action: str, data: dict[str, Any]) -> None:
        self.store.append_jsonl(run_id, "actions.jsonl", {"actor": actor.value, "action": action, **data})

    def actions(self, run_id: str) -> list[dict[str, Any]]:
        return self.store.read_jsonl(run_id, "actions.jsonl")

    def files_by_role(self, run_id: str) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for f in self.get(run_id).files:
            out.setdefault(f.role.value, []).append(f.filename)
        return out


def _unused(_: FileRole) -> None:  # keeps FileRole import meaningful for type checkers
    return None
