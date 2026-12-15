"""Model versions for a run: start fits, read status/scorecard/results, choose the active model.

Run-selector semantics (demo scope 2): run live (full / quick / validation) or load a saved
version; every version carries provenance and is flagged if it was fitted on different data.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

from mmx.contracts.common import StageStatus
from mmx.contracts.model import PRESETS, FitRequest, ModelResults, ModelSpec, ModelVersion
from mmx.contracts.runs import RunKind
from mmx.core.config import get_settings
from mmx.core.errors import AppError, ErrorCode
from mmx.core.hashing import hash_obj
from mmx.core.storage import read_text, RunStore, atomic_write_text, get_store, now_iso
from mmx.model.jobs import launch
from mmx.pipeline import engine


def _parent_brands_synthetic() -> dict[str, str]:
    """A launch brand borrows from the mature brand in its category (design 9.3)."""
    from mmx.synth.company import BRANDS

    out = {}
    for b in BRANDS:
        if b.launch_week > 0:
            sib = [m for m in BRANDS if m.category == b.category and m.launch_week == 0]
            if sib:
                out[b.code] = sib[0].code
    return out


def stall_info(st: dict, stall_s: int, now: datetime | None = None) -> dict:
    """A running fit whose sampler has reported progress before but has drawn nothing new for `stall_s` seconds is
    flagged as stalled (alive but not advancing). It is not killed automatically: the time limit still applies, and
    the person can stop it from the Model page."""
    smp = st.get("sampling") or {}
    try:
        last = datetime.fromisoformat(smp["last_advance_at"])
    except Exception:
        return {"stalled": False}
    idle = ((now or datetime.now(last.tzinfo)) - last).total_seconds()
    return {"stalled": idle > stall_s, "stalled_for_s": round(idle)}


class ModelService:
    def __init__(self, store: RunStore | None = None) -> None:
        self.store = store or get_store()

    def _mdir(self, run_id: str, model_id: str) -> Path:
        return self.store.run_dir(run_id) / "models" / model_id

    def start(self, run_id: str, req: FitRequest) -> ModelVersion:
        state = self.store.load(run_id)
        if not state.panel or not state.panel.model_ready:
            raise AppError(ErrorCode.CONTRACT_BLOCKED, "The panel is not model-ready", fix="Resolve data issues and build the panel first.")
        if any(v.status in ("queued", "running") for v in self.list(run_id)):
            raise AppError(ErrorCode.RUN_LOCKED, "A fit is already running for this run", fix="Wait for it to finish.")
        inherited_from = None
        inherit_note = None
        if req.inherit_active and req.started_by != "model_agent" and state.meta.get("active_model"):
            # a new fit starts from the current champion's settings, so the agent's accepted improvements and approved
            # calibrations are never silently dropped; anything set explicitly on the request wins
            try:
                act = self.get(run_id, state.meta["active_model"]).spec
                upd: dict = {}
                if req.fourier_order is None and act.fourier_order != ModelSpec().fourier_order:
                    upd["fourier_order"] = act.fourier_order
                if req.target_accept is None and act.target_accept != ModelSpec().target_accept:
                    upd["target_accept"] = act.target_accept
                from mmx.model.calibration import _load as _load_cals

                still_ok = {c.proposal_id for c in _load_cals(self.store, run_id) if c.status == "approved"}
                ids = [c["proposal_id"] for c in act.calibrations if c.get("proposal_id") in still_ok]
                if ids:
                    upd["calibration_ids"] = list(dict.fromkeys(ids + list(req.calibration_ids)))
                if upd:
                    req = req.model_copy(update=upd)
                    parts = [f"seasonality order {upd['fourier_order']}" if "fourier_order" in upd else "",
                             f"target_accept {upd['target_accept']}" if "target_accept" in upd else "",
                             f"{len(ids)} approved calibration(s)" if ids else ""]
                    inherit_note = "inherits " + ", ".join(x for x in parts if x) + " from the active model"
                inherited_from = state.meta["active_model"]
            except AppError:
                pass
        preset = dict(PRESETS[req.mode.value])
        if req.tune:
            preset["tune"] = req.tune
        extra: dict = {}
        if req.fourier_order:
            extra["fourier_order"] = req.fourier_order
        if req.target_accept:
            extra["target_accept"] = req.target_accept
        cals = []
        if req.calibration_ids:
            from mmx.model.calibration import CalibrationService

            cals = CalibrationService(self.store).approved_priors(run_id, req.calibration_ids)
        spec = ModelSpec(mode=req.mode, variant=req.variant, seed=req.seed, **preset, **extra, calibrations=cals,
                         change=req.change or "; ".join(x for x in [
                             f"calibrated with {len(cals)} lift stud{'y' if len(cals) == 1 else 'ies'}" if cals else None, inherit_note] if x) or None,
                         parent_model=req.parent_model or inherited_from, started_by=req.started_by,
                         parent_brands=_parent_brands_synthetic() if state.kind == RunKind.SYNTHETIC else {})
        model_id = datetime.now().strftime("m%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        mdir = self._mdir(run_id, model_id)
        mdir.mkdir(parents=True)
        spec_d = spec.model_dump(mode="json")
        atomic_write_text(mdir / "spec.json", json.dumps(spec_d))
        atomic_write_text(mdir / "status.json", json.dumps({
            "status": "queued", "phase": "queued", "created_at": now_iso(), "dataset_version": engine.dataset_version(state),
            "spec_hash": hash_obj({k: v for k, v in spec_d.items() if k not in ("seed",)})}))
        if cals:
            from mmx.model.calibration import CalibrationService

            CalibrationService(self.store).mark_used(run_id, req.calibration_ids, model_id)
        s = get_settings()
        launch(self.store.run_dir(run_id), model_id, s.fit_timeout_full_s if req.mode.value == "full" else s.fit_timeout_quick_s)
        with self.store.edit(run_id) as st:
            st.stages["model"] = StageStatus.RUNNING
        return self.get(run_id, model_id)

    def get(self, run_id: str, model_id: str) -> ModelVersion:
        mdir = self._mdir(run_id, model_id)
        if not (mdir / "spec.json").exists():
            raise AppError(ErrorCode.NOT_FOUND, f"Model '{model_id}' not found")
        spec = ModelSpec.model_validate_json(read_text(mdir / "spec.json"))
        st = json.loads(read_text(mdir / "status.json"))
        if st.get("status") in ("queued", "running"):
            st = self._liveness(mdir, model_id, spec, st)
        state = self.store.load(run_id)
        current = engine.dataset_version(state)
        return ModelVersion(
            model_id=model_id, run_id=run_id, spec=spec, status=st.get("status", "queued"), phase=st.get("phase", ""),
            created_at=st.get("created_at", ""), finished_at=st.get("finished_at"), elapsed_s=float(st.get("elapsed_s", 0.0)),
            sampler_s=st.get("sampler_s"), error=st.get("error"), dataset_version=st.get("dataset_version", ""),
            spec_hash=st.get("spec_hash", ""), data_fingerprint=st.get("data_fingerprint", ""),
            library_versions=st.get("library_versions", {}), scorecard=st.get("scorecard", []), certified=bool(st.get("certified")),
            notes=st.get("notes", []), is_active=state.meta.get("active_model") == model_id,
            progress=st.get("sampling"), stalled=bool(st.get("stalled")), stalled_for_s=st.get("stalled_for_s"),
            matches_current_data=st.get("dataset_version", "") == current,
        )

    def _liveness(self, mdir, model_id: str, spec: ModelSpec, st: dict) -> dict:
        """Live elapsed time for running fits, and never leave a dead fit showing 'running' forever."""
        from mmx.model.jobs import _error_tail, _status, process_state

        try:
            t0 = datetime.fromisoformat(st.get("started_at") or st.get("created_at"))
            age = (datetime.now(t0.tzinfo) - t0).total_seconds()
        except Exception:
            return st
        st = {**st, "elapsed_s": round(age, 1)}
        ps = process_state(model_id)
        s = get_settings()
        limit = (s.fit_timeout_full_s if spec.mode.value == "full" else s.fit_timeout_quick_s) + 120
        err = None
        if ps == "unknown" and age > limit:
            err = "The fit process was lost (the backend restarted while it ran). Start the fit again."
        elif ps == "exited" and age > 30:
            err = _error_tail(mdir) or "The fit process ended without reporting a result."
        if err:
            try:
                _status(mdir, status="failed", phase="failed", error=err, finished_at=now_iso())
            except Exception:
                pass
            st.update(status="failed", phase="failed", error=err)
            return st
        st.update(stall_info(st, s.fit_stall_s))
        return st

    def stop(self, run_id: str, model_id: str) -> ModelVersion:
        from mmx.model.jobs import stop

        v = self.get(run_id, model_id)
        if v.status not in ("queued", "running"):
            raise AppError(ErrorCode.VALIDATION, f"Model '{model_id}' is not running", fix="Only a queued or running fit can be stopped.")
        if not stop(self.store.run_dir(run_id), model_id):
            raise AppError(ErrorCode.NOT_FOUND, "The fit process could not be found", fix="It may already have ended; refresh the page.")
        st = self.store.load(run_id)
        st.stages["model"] = StageStatus.WARN if st.meta.get("active_model") else StageStatus.PENDING
        self.store.save(st)
        return self.get(run_id, model_id)

    def list(self, run_id: str) -> list[ModelVersion]:
        root = self.store.run_dir(run_id) / "models"
        if not root.exists():
            return []
        out = []
        for d in sorted(root.iterdir(), reverse=True):
            if (d / "spec.json").exists():
                try:
                    out.append(self.get(run_id, d.name))
                except Exception:
                    continue
        self._settle_stage(run_id, out)
        return out

    def _settle_stage(self, run_id: str, versions: list[ModelVersion]) -> None:
        """When no fit is running any more, the pipeline's model stage reflects the active model (not 'running')."""
        try:
            st = self.store.load(run_id)
            if st.stages.get("model") == StageStatus.RUNNING and not any(v.status in ("queued", "running") for v in versions):
                act = next((v for v in versions if v.is_active), None)
                st.stages["model"] = (StageStatus.OK if act.certified else StageStatus.WARN) if act else StageStatus.PENDING
                self.store.save(st)
        except Exception:
            pass  # cosmetic: never fail a listing over the pipeline badge

    def results(self, run_id: str, model_id: str) -> ModelResults:
        p = self._mdir(run_id, model_id) / "results.json"
        if not p.exists():
            raise AppError(ErrorCode.NOT_FOUND, "Results are not available for this model yet", fix="Wait for the fit to complete.")
        return ModelResults.model_validate_json(p.read_text(encoding="utf-8"))

    def activate(self, run_id: str, model_id: str) -> ModelVersion:
        v = self.get(run_id, model_id)
        if v.status != "completed":
            raise AppError(ErrorCode.VALIDATION, "Only a completed model can be made active")
        with self.store.edit(run_id) as st:
            st.meta["active_model"] = model_id
            st.stages["model"] = StageStatus.OK if v.certified else StageStatus.WARN
            st.stages["results"] = StageStatus.OK if v.certified else StageStatus.WARN
        return self.get(run_id, model_id)
