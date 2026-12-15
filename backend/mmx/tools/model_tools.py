"""Model-stage tools. The Model Agent and the Model page call the same functions."""

from __future__ import annotations

from typing import Any

from mmx.contracts.common import Tier
from mmx.contracts.model import FitMode, FitRequest, ModelVersion, Variant
from mmx.model import diagnose
from mmx.model.artifacts import load
from mmx.model.service import ModelService
from mmx.tools import tool

_ms = ModelService()


@tool("diagnose_model", "model", Tier.READ_ONLY, "Read the locked scorecard and data; return one-change candidate experiments and advisory findings.")
def diagnose_model(run_id: str, model_id: str, tried: list[str] | None = None) -> dict[str, Any]:
    v = _ms.get(run_id, model_id)
    adv = []
    try:
        a = load(run_id, model_id)
        adv = diagnose.advisories(a.d, a.results())
    except Exception:
        pass
    return {"model": v, "candidates": diagnose.candidates(v, set(tried or [])), "advisories": adv, "score": diagnose.score(v)}


@tool("start_experiment", "model", Tier.MECHANICAL, "Start one refit with exactly one change vs the parent model (a new version; nothing is overwritten).")
def start_experiment(run_id: str, parent: ModelVersion, overrides: dict[str, Any], change: str) -> ModelVersion:
    sp = parent.spec
    mode = sp.mode if sp.mode != FitMode.FULL else FitMode.VALIDATION
    req = FitRequest(mode=mode, variant=Variant(overrides.get("variant", sp.variant.value)), seed=sp.seed,
                     fourier_order=overrides.get("fourier_order", sp.fourier_order), target_accept=overrides.get("target_accept", sp.target_accept),
                     tune=overrides.get("tune"), calibration_ids=[c["proposal_id"] for c in sp.calibrations if "proposal_id" in c],
                     change=change, parent_model=parent.model_id, started_by="model_agent")
    return _ms.start(run_id, req)


@tool("compare_models", "model", Tier.READ_ONLY, "Compare two versions on the locked scorecard.")
def compare_models(run_id: str, new_id: str, old_id: str) -> dict[str, Any]:
    new, old = _ms.get(run_id, new_id), _ms.get(run_id, old_id)
    ok, why = diagnose.better(new, old)
    return {"better": ok, "reason": why, "new_score": diagnose.score(new), "old_score": diagnose.score(old)}
