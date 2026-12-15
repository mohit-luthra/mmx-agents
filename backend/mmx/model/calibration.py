"""Calibration protocol: lift studies -> priors, never "set YouTube to 2x" (design 9.4a).

1. Estimand check: brand awareness / brand lift cannot calibrate a sales ROI (declined, explained).
   A short-term % sales lift is converted to ROAS only with stated assumptions.
2. Overlap check: a study inside the modelling window is partly in the data already -> prior widened.
3. Prior on log ROAS, centred on the (converted) estimate, spread from the study's own interval, never
   tighter. Missing interval -> the agent asks; it does not invent one.
4. Calibration proposal card (evidence, conversion, prior, current model estimate) -> a human approves the
   exact prior (Tier 2: approval bound to the parameter hash) -> a refit uses it as a likelihood term on the
   model-implied ROAS for that channel and window -> compare on the locked scorecard.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import uuid
from datetime import date
from typing import Any, Literal

import numpy as np
from pydantic import Field

from mmx.approvals.tokens import _secret
from mmx.contracts.base import Contract
from mmx.core.errors import AppError, ErrorCode
from mmx.core.hashing import hash_obj
from mmx.core.storage import RunStore, atomic_write_text, get_store, now_iso
from mmx.model.artifacts import active

Z = {0.8: 1.2816, 0.9: 1.6449, 0.95: 1.9600}


class LiftStudy(Contract):
    key: str = Field(description="Channel key, e.g. B:YOUTUBE")
    estimand: Literal["incremental_roas", "pct_sales_lift", "brand_awareness"] = "incremental_roas"
    estimate: float = Field(gt=0)
    ci_low: float | None = Field(None, gt=0)
    ci_high: float | None = Field(None, gt=0)
    ci_level: float = Field(0.9, ge=0.8, le=0.95)
    start: date | None = None
    end: date | None = None
    test_spend_inr: float | None = Field(None, gt=0, description="Needed for a % sales lift; defaults to the channel's spend in the window")
    source: str = Field("", max_length=200)


class CalibrationStep(Contract):
    step: str
    status: Literal["pass", "warn", "fail", "info"]
    detail: str


class CalibrationProposal(Contract):
    proposal_id: str
    study: LiftStudy
    status: Literal["needs_info", "declined", "pending", "approved", "rejected"]
    steps: list[CalibrationStep]
    prior: dict[str, Any] | None = None
    current_model: dict[str, Any] | None = None
    param_hash: str = ""
    created_at: str
    decided_by: str | None = None
    decided_at: str | None = None
    token: str | None = None
    used_by_models: list[str] = Field(default_factory=list)


def _file(store: RunStore, run_id: str):
    return store.run_dir(run_id) / "calibrations.json"


def _load(store: RunStore, run_id: str) -> list[CalibrationProposal]:
    f = _file(store, run_id)
    if not f.exists():
        return []
    return [CalibrationProposal.model_validate(x) for x in json.loads(f.read_text(encoding="utf-8"))]


def _save(store: RunStore, run_id: str, items: list[CalibrationProposal]) -> None:
    atomic_write_text(_file(store, run_id), json.dumps([json.loads(i.model_dump_json()) for i in items], indent=1))


def _token(run_id: str, p: CalibrationProposal, user: str) -> str:
    msg = f"calibration|{run_id}|{p.proposal_id}|{p.param_hash}|{user}".encode()
    return hmac.new(_secret(), msg, hashlib.sha256).hexdigest()


class CalibrationService:
    def __init__(self, store: RunStore | None = None) -> None:
        self.store = store or get_store()

    def list(self, run_id: str) -> list[CalibrationProposal]:
        return _load(self.store, run_id)

    def check(self, run_id: str, study: LiftStudy) -> CalibrationProposal:
        a = active(run_id, self.store)
        rows = {r["key"]: r for r in a.results()["roi"]}
        steps: list[CalibrationStep] = []
        if study.key not in rows:
            raise AppError(ErrorCode.VALIDATION, f"Unknown channel '{study.key}'", detail={"known": list(rows)})
        r = rows[study.key]
        cur = {"roas_mean": r["roas"]["mean"], "roas_p05": r["roas"]["p05"], "roas_p95": r["roas"]["p95"], "label": r["label"], "model_id": a.model_id}
        pid = f"cal_{uuid.uuid4().hex[:8]}"
        mk = lambda status, prior=None: CalibrationProposal(proposal_id=pid, study=study, status=status, steps=steps, prior=prior,  # noqa: E731
                                                            current_model=cur, created_at=now_iso())

        # 1. estimand
        if study.estimand == "brand_awareness":
            steps.append(CalibrationStep(step="Estimand", status="fail", detail="The study measured brand awareness. Awareness lift cannot calibrate a "
                                         "sales ROI: there is no defensible conversion from awareness points to revenue. Declined."))
            return self._store(run_id, mk("declined"))
        if study.ci_low is None or study.ci_high is None:
            steps.append(CalibrationStep(step="Uncertainty", status="fail", detail="The study has no interval. Please provide its confidence interval "
                                         "(and level); I will not invent one, because the prior's width comes from it."))
            return self._store(run_id, mk("needs_info"))
        if not (study.ci_low < study.estimate < study.ci_high):
            steps.append(CalibrationStep(step="Uncertainty", status="fail", detail="The estimate must lie inside its interval."))
            return self._store(run_id, mk("needs_info"))

        d = a.d
        weeks = d.weeks
        if study.start and study.end:
            wmask = (weeks >= np.datetime64(study.start)) & (weeks <= np.datetime64(study.end))
        else:
            wmask = np.zeros(len(weeks), bool)
        in_window = bool(wmask.any())
        series = next((m for m in d.national + d.retail if m.key == study.key), None)
        widen = 1.0
        if study.estimand == "pct_sales_lift":
            if not in_window:
                steps.append(CalibrationStep(step="Conversion", status="fail", detail="A % sales lift can only be converted with the study dates inside the "
                                             "modelling window (the model supplies the baseline revenue for those weeks). Give dates or an incremental ROAS."))
                return self._store(run_id, mk("needs_info"))
            from mmx.model.posterior import expected_volume, full_mu

            b = d.brands.index(r["brand"])
            ev = expected_volume(a.p, d, full_mu(a.p, d)).mean(0)[b]  # (T, C)
            rev = float((ev * d.net_price[b])[wmask].sum())
            spend = study.test_spend_inr or float(series.spend[wmask].sum())
            if spend <= 0:
                steps.append(CalibrationStep(step="Conversion", status="fail", detail="No spend on this channel in the study window; give the test spend."))
                return self._store(run_id, mk("needs_info"))
            conv = lambda x: (x / 100) * rev / (1 + x / 100) / spend  # noqa: E731
            est, lo, hi = conv(study.estimate), conv(study.ci_low), conv(study.ci_high)
            widen *= 1.25
            steps.append(CalibrationStep(step="Estimand", status="warn", detail=f"Short-term % sales lift converted to ROAS: lift x model baseline revenue "
                                         f"in the study weeks (INR {rev / 1e7:.2f} Cr) / test spend (INR {spend / 1e7:.3f} Cr). Assumptions: lift applies to "
                                         f"all channels' revenue for the brand; carryover after the test is not included, so the prior is widened x1.25."))
        else:
            est, lo, hi = study.estimate, study.ci_low, study.ci_high
            steps.append(CalibrationStep(step="Estimand", status="pass", detail="Incremental revenue ROAS: same estimand as the model's ROAS. No conversion needed."))

        # 2. overlap
        if in_window:
            widen *= 1.5
            steps.append(CalibrationStep(step="Overlap", status="warn", detail=f"The study ran inside the modelling window ({int(wmask.sum())} week(s)), so part of its "
                                         "information is already in the data. Prior widened x1.5 to avoid double counting."))
        else:
            steps.append(CalibrationStep(step="Overlap", status="pass", detail="Study outside the modelling window: no double counting." if study.start
                                         else "No study dates given: assumed outside the modelling window; the ROAS is matched over all weeks."))

        # 3. prior on log ROAS
        z = Z.get(round(study.ci_level, 2), 1.6449)
        sd = (math.log(hi) - math.log(lo)) / (2 * z) * widen
        mu = math.log(est)
        prior = {"key": study.key, "brand": r["brand"], "media": r["media"], "kind": "retail" if r["level"] == "cell" else "national",
                 "log_roas_mu": round(mu, 4), "log_roas_sd": math.ceil(sd * 1e4) / 1e4, "roas_center": round(est, 3),
                 "roas_90_low": round(math.exp(mu - 1.6449 * sd), 3), "roas_90_high": round(math.exp(mu + 1.6449 * sd), 3),
                 "window": [str(study.start), str(study.end)] if in_window else None,
                 "week_indices": [int(i) for i in np.where(wmask)[0]] if in_window else None}
        steps.append(CalibrationStep(step="Prior", status="info", detail=f"log ROAS ~ Normal({mu:.3f}, {sd:.3f}): ROAS centred at {est:.2f}, 90% range "
                                     f"{prior['roas_90_low']:.2f} to {prior['roas_90_high']:.2f} (never tighter than the study's own interval)."))
        gap = "inside" if cur["roas_p05"] <= est <= cur["roas_p95"] else "outside"
        steps.append(CalibrationStep(step="Current model", status="info" if gap == "inside" else "warn",
                                     detail=f"The current model estimates ROAS {cur['roas_mean']:.2f} (90% interval {cur['roas_p05']:.2f} to {cur['roas_p95']:.2f}); "
                                            f"the study's estimate is {gap} that interval."))
        steps.append(CalibrationStep(step="Next", status="info", detail="Approve this exact prior to use it in a refit; the refit is compared with the "
                                     "uncalibrated model on the locked scorecard."))
        p = mk("pending", prior)
        p.param_hash = hash_obj(prior)
        return self._store(run_id, p)

    def _store(self, run_id: str, p: CalibrationProposal) -> CalibrationProposal:
        items = _load(self.store, run_id)
        items.append(p)
        _save(self.store, run_id, items)
        self.store.append_jsonl(run_id, "actions.jsonl", {"actor": "agent", "action": "calibration_check", "proposal_id": p.proposal_id,
                                                          "key": p.study.key, "status": p.status})
        return p

    def decide(self, run_id: str, proposal_id: str, approve: bool, user: str, param_hash: str) -> CalibrationProposal:
        items = _load(self.store, run_id)
        p = next((i for i in items if i.proposal_id == proposal_id), None)
        if p is None:
            raise AppError(ErrorCode.NOT_FOUND, f"Calibration proposal '{proposal_id}' not found")
        if p.status != "pending":
            raise AppError(ErrorCode.VALIDATION, f"Proposal is {p.status}, not pending")
        if param_hash != p.param_hash or hash_obj(p.prior) != p.param_hash:
            raise AppError(ErrorCode.APPROVAL_INVALID, "The prior changed since it was shown; approval refused", fix="Review the proposal again.")
        p.status = "approved" if approve else "rejected"
        p.decided_by, p.decided_at = user, now_iso()
        if approve:
            p.token = _token(run_id, p, user)
        _save(self.store, run_id, items)
        self.store.append_jsonl(run_id, "actions.jsonl", {"actor": "human", "action": "calibration_" + p.status, "proposal_id": proposal_id, "user": user})
        return p

    def approved_priors(self, run_id: str, ids: list[str]) -> list[dict[str, Any]]:
        out = []
        for p in _load(self.store, run_id):
            if p.proposal_id in ids:
                if p.status != "approved" or not p.token or not hmac.compare_digest(p.token, _token(run_id, p, p.decided_by or "")):
                    raise AppError(ErrorCode.APPROVAL_REQUIRED, f"Calibration {p.proposal_id} is not approved", fix="Approve the exact prior first.")
                out.append({**p.prior, "proposal_id": p.proposal_id})
        missing = set(ids) - {o["proposal_id"] for o in out}
        if missing:
            raise AppError(ErrorCode.NOT_FOUND, f"Unknown calibration(s): {', '.join(sorted(missing))}")
        return out

    def mark_used(self, run_id: str, ids: list[str], model_id: str) -> None:
        items = _load(self.store, run_id)
        for p in items:
            if p.proposal_id in ids:
                p.used_by_models.append(model_id)
        _save(self.store, run_id, items)
