from fastapi import APIRouter
from fastapi.responses import JSONResponse

from mmx.model import outputs
from mmx.model.artifacts import active
from mmx.model.diagnose import advisories
from mmx.model.exports import ExportService

router = APIRouter(prefix="/api/runs/{run_id}", tags=["outputs"])


@router.get("/export/{name}")
def export(run_id: str, name: str):
    """results_bundle | model_card | dataset_manifest | scenarios | audit_log, as a downloadable JSON file."""
    body = ExportService().get(run_id, name)
    return JSONResponse(body, headers={"Content-Disposition": f'attachment; filename="{name}_{run_id}.json"'})


@router.get("/decomposition")
def decomposition(run_id: str):
    """Grouped Shapley contributions of the active model (computed once, then cached)."""
    a = active(run_id)
    return {"model_id": a.model_id, **outputs.decomposition(a)}


@router.get("/change-log")
def change_log(run_id: str):
    return ExportService().change_log(run_id)


@router.get("/advisories")
def model_advisories(run_id: str):
    """Findings a refit cannot fix (collinear flighting, prior-dominated channels) and the test that would."""
    a = active(run_id)
    return {"model_id": a.model_id, "advisories": advisories(a.d, a.results())}


@router.get("/fit-series")
def fit_series(run_id: str, brand: str | None = None):
    """Weekly actual vs predicted revenue with the base (no media) line, for the active model."""
    from mmx.model.series import weekly

    a = active(run_id)
    return {"model_id": a.model_id, **weekly(a, brand or None)}


@router.get("/bridge")
def revenue_bridge(run_id: str, period_a: str, period_b: str, brand: str | None = None):
    """Revenue bridge between two periods (years like 2024 or quarters like 2025-Q2), by driver, reconciling exactly."""
    from mmx.model.bridge import bridge

    a = active(run_id)
    return {"model_id": a.model_id, **bridge(a, period_a, period_b, brand)}



@router.get("/promo-roi")
def promo(run_id: str):
    """Promotion and discount ROI by brand, from the active model's saved decomposition draws and the observed data."""
    from mmx.model.promo import promo_roi

    return promo_roi(active(run_id))



@router.get("/calibration-effect")
def calibration_effect(run_id: str):
    """For the active model's calibrated channels: ROAS before (the model the study was checked against), after, the
    study's own interval and, on synthetic runs, the sealed true value."""
    from mmx.model.calibration import CalibrationService

    a = active(run_id)
    cals = {c.proposal_id: c for c in CalibrationService().list(run_id)}
    res = a.results()
    roi = {r["key"]: r for r in res["roi"]}
    truth = {r["key"]: r["true_roas"] for r in (res.get("recovery") or [])}
    rows = []
    for c in a.spec.get("calibrations", []):
        prop = cals.get(c.get("proposal_id", ""))
        r = roi.get(c.get("key", ""))
        if prop is None or r is None:
            continue
        cur = prop.current_model or {}
        rows.append({"key": r["key"], "study": {"estimate": prop.study.estimate, "low": prop.study.ci_low, "high": prop.study.ci_high,
                                                "level": prop.study.ci_level, "source": prop.study.source},
                     "before": {"mean": cur.get("roas_mean"), "p05": cur.get("roas_p05"), "p95": cur.get("roas_p95"), "model_id": cur.get("model_id")},
                     "after": {"mean": r["roas"]["mean"], "p05": r["roas"]["p05"], "p95": r["roas"]["p95"], "model_id": a.model_id},
                     "true_roas": truth.get(r["key"])})
    return {"model_id": a.model_id, "rows": rows,
            "note": "Before = the model the study was checked against; after = the active (calibrated) model. "
                    + ("True ROAS from the sealed synthetic truth." if truth else "")}
