"""Insights tools (Tier 0, read-only). Every number the Insights Agent may say comes from one of these.

Each tool returns {"summary": ..., "table": [...], "stats": {...}}; 'stats' carries the statistics the
claim-type verifier looks for (P(X > Y), P(profit return > 1), contribution changes with intervals).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mmx.contracts.common import Tier
from mmx.core.errors import AppError, ErrorCode
from mmx.model import outputs
from mmx.model.artifacts import active
from mmx.tools import tool

METRICS = {"roas": "ROAS", "profit_return": "profit return", "mroas": "mROAS", "marginal_profit_return": "marginal profit return"}

# One-line definitions travel with every data tool's output, so an answer restates the real rule instead of inventing one.
DEFINITIONS = [
    "ROAS = incremental revenue / spend [kb:roas]",
    "profit return = ROAS x effective margin; breakeven 1.0 [kb:profit-return]",
    "mROAS and marginal profit return = return on the next rupee [kb:marginal]",
    "P(profitable) = P(profit return > 1): likely profitable if P >= 0.8, likely loss-making if P <= 0.2, otherwise not distinguishable [kb:decision-labels]",
    "every interval is a 90% interval (5th to 95th percentile of posterior draws); means are expected values, not true values [kb:uncertainty]",
]


def _with_defs(out: dict[str, Any]) -> dict[str, Any]:
    out["definitions"] = DEFINITIONS
    return out


def decision_label(row: dict[str, Any]) -> str:
    """Plain-language decision label (design 20.2): chance of making money + how well it is measured."""
    p = row.get("p_profitable", 0.0)
    n = int(round(p * 10))
    lab = row.get("label", "measured")
    meas = "Measured" if lab == "measured" else ("Borrowed from a sister brand" if lab.startswith("borrowed") else "Prior-dominated (not measurable from history)")
    return f"{n} in 10 chance this spend makes money · {meas}"


def _rows(run_id: str) -> tuple[Any, list[dict[str, Any]]]:
    a = active(run_id)
    return a, a.results()["roi"]


def _find(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    for r in rows:
        if r["key"].lower() == key.lower():
            return r
    raise AppError(ErrorCode.NOT_FOUND, f"Unknown channel '{key}'", detail={"known": [r["key"] for r in rows]})


def _brief(r: dict[str, Any], metric: str) -> dict[str, Any]:
    q = r[metric]
    return {"key": r["key"], "brand": r["brand"], "media": r["media"], "cell": r.get("cell"), "level": r["level"],
            "metric": METRICS[metric], "mean": round(q["mean"], 2), "p05": round(q["p05"], 2), "p95": round(q["p95"], 2),
            "breakeven_roas": round(r["breakeven_roas"], 2) if r.get("breakeven_roas") else None,
            "p_profitable": round(r["p_profitable"], 2), "label": r["label"], "decision_label": decision_label(r),
            "spend_cr": round(r["spend"] / 1e7, 2)}


@tool("roi_table", "insights", Tier.READ_ONLY, "ROI by channel, optionally for one brand or media type, ranked by a metric, with P(top > second).")
def roi_table(run_id: str, brand: str | None = None, media_type: str | None = None, metric: str = "profit_return") -> dict[str, Any]:
    if metric not in METRICS:
        raise AppError(ErrorCode.VALIDATION, f"Unknown metric '{metric}'", detail={"known": list(METRICS)})
    a, rows = _rows(run_id)
    sel = [r for r in rows if (not brand or r["brand"] == brand) and (not media_type or r["media_type"] == media_type.upper())]
    sel.sort(key=lambda r: -r[metric]["mean"])
    table = [_brief(r, metric) for r in sel]
    stats: dict[str, Any] = {"metric": METRICS[metric], "n_channels": len(table)}
    if len(sel) >= 2:
        dr = outputs.roi_draws(a)
        x, y = dr[f"{sel[0]['key']}__{metric}"], dr[f"{sel[1]['key']}__{metric}"]
        stats["p_top_beats_second"] = round(float(np.mean(x > y)), 2)
        stats["top"], stats["second"] = sel[0]["key"], sel[1]["key"]
    stats["profitable_count"] = sum(1 for r in sel if r["p_profitable"] >= 0.8)
    return _with_defs({"summary": f"{len(table)} channel(s) ranked by {METRICS[metric]}", "table": table, "stats": stats})


@tool("compare_channels", "insights", Tier.READ_ONLY, "P(A > B) and the difference with its 90% interval, from posterior draws.")
def compare_channels(run_id: str, a: str, b: str, metric: str = "roas") -> dict[str, Any]:
    art, rows = _rows(run_id)
    ra, rb = _find(rows, a), _find(rows, b)
    dr = outputs.roi_draws(art)
    xa, xb = dr[f"{ra['key']}__{metric}"], dr[f"{rb['key']}__{metric}"]
    p = float(np.mean(xa > xb))
    diff = xa - xb
    verdict = (f"{ra['key']} higher" if p >= 0.8 else f"{rb['key']} higher" if p <= 0.2 else "not distinguishable")
    return _with_defs({"summary": f"{METRICS[metric]}: P({ra['key']} > {rb['key']}) = {p:.2f}", "table": [_brief(ra, metric), _brief(rb, metric)],
            "stats": {"p_a_beats_b": round(p, 2), "a": ra["key"], "b": rb["key"], "difference_mean": round(float(diff.mean()), 2),
                      "difference_p05": round(float(np.percentile(diff, 5)), 2), "difference_p95": round(float(np.percentile(diff, 95)), 2),
                      "verdict": verdict, "metric": METRICS[metric]}})


@tool("profitability", "insights", Tier.READ_ONLY, "Does a channel make money: P(profit return > 1), profit return interval, breakeven ROAS.")
def profitability(run_id: str, key: str) -> dict[str, Any]:
    _, rows = _rows(run_id)
    r = _find(rows, key)
    return _with_defs({"summary": decision_label(r), "table": [_brief(r, "profit_return"), _brief(r, "roas")],
            "stats": {"key": r["key"], "p_profit_return_above_1": round(r["p_profitable"], 2),
                      "profit_return_mean": round(r["profit_return"]["mean"], 2), "profit_return_p05": round(r["profit_return"]["p05"], 2),
                      "profit_return_p95": round(r["profit_return"]["p95"], 2), "roas_mean": round(r["roas"]["mean"], 2),
                      "breakeven_roas": round(r["breakeven_roas"], 2) if r.get("breakeven_roas") else None,
                      "effective_margin": round(r["effective_margin"], 3), "label": r["label"]}})


@tool("saturation", "insights", Tier.READ_ONLY, "Is a channel saturated: average vs marginal return and its response curve.")
def saturation(run_id: str, key: str) -> dict[str, Any]:
    a, rows = _rows(run_id)
    r = _find(rows, key)
    curve = next((c for c in a.results()["curves"] if c["key"] == r["key"]), None)
    ratio = r["mroas"]["mean"] / r["roas"]["mean"] if r["roas"]["mean"] > 0 else None
    pts = [{"multiplier": p["multiplier"], "spend_cr": round(p["spend"] / 1e7, 2), "incremental_revenue_cr": round(p["mean"] / 1e7, 2),
            "beyond_history": p["beyond_history"]} for p in (curve["points"] if curve else [])]
    state = "strongly saturated" if ratio is not None and ratio < 0.4 else "moderately saturated" if ratio is not None and ratio < 0.75 else "not saturated"
    return _with_defs({"summary": f"{r['key']}: mROAS / ROAS = {ratio:.2f} ({state})" if ratio else f"{r['key']}: no curve",
            "table": pts, "stats": {"key": r["key"], "roas_mean": round(r["roas"]["mean"], 2), "mroas_mean": round(r["mroas"]["mean"], 2),
                                     "marginal_to_average_ratio": round(ratio, 2) if ratio else None, "state": state,
                                     "marginal_profit_return_mean": round(r["marginal_profit_return"]["mean"], 2)}})


def _period_slice(periods: list[str], spec: str) -> list[int]:
    spec = spec.strip().upper()
    if spec in periods:
        return [periods.index(spec)]
    if len(spec) == 4 and spec.isdigit():
        idx = [i for i, p in enumerate(periods) if p.startswith(spec)]
        if idx:
            return idx
    raise AppError(ErrorCode.VALIDATION, f"Unknown period '{spec}'", detail={"known": periods})


@tool("contribution_change", "insights", Tier.READ_ONLY,
      "Why revenue changed between two periods (quarters like 2025-Q3 or years like 2024): Shapley contribution change per driver, with intervals.")
def contribution_change(run_id: str, brand: str, period_a: str, period_b: str) -> dict[str, Any]:
    a = active(run_id)
    summ = outputs.decomposition(a)
    br = next((b for b in summ["brands"] if b["brand"] == brand), None)
    if br is None:
        raise AppError(ErrorCode.NOT_FOUND, f"No decomposition for brand '{brand}'")
    dr = outputs.decomposition_draws(a)
    phi, base, pred = dr[f"{brand}__phi"], dr[f"{brand}__baseline"], dr[f"{brand}__prediction"]
    groups = [g for g in _groups_of(a, brand)]
    ia, ib = _period_slice(br["periods"], period_a), _period_slice(br["periods"], period_b)
    na, nb = len(ia), len(ib)
    rows = []
    for g, meta in enumerate(groups):
        d = phi[:, ib, g].sum(1) - phi[:, ia, g].sum(1)
        rows.append({"driver": meta["group"], "type": meta["type"], "change_cr": round(float(d.mean()) / 1e7, 2),
                     "p05_cr": round(float(np.percentile(d, 5)) / 1e7, 2), "p95_cr": round(float(np.percentile(d, 95)) / 1e7, 2)})
    db = base[:, ib].sum(1) - base[:, ia].sum(1)
    rows.append({"driver": "Baseline (intercept + trend)", "type": "BASE", "change_cr": round(float(db.mean()) / 1e7, 2),
                 "p05_cr": round(float(np.percentile(db, 5)) / 1e7, 2), "p95_cr": round(float(np.percentile(db, 95)) / 1e7, 2)})
    rows.sort(key=lambda r: -abs(r["change_cr"]))
    dp = pred[:, ib].sum(1) - pred[:, ia].sum(1)
    act_a = sum(br["actual_observed_by_period"][i] for i in ia)
    act_b = sum(br["actual_observed_by_period"][i] for i in ib)
    note = "" if na == nb else f"Periods have different lengths ({na} vs {nb} quarter(s)); compare totals with care."
    return _with_defs({"summary": f"{brand}: predicted revenue change {period_a} -> {period_b} = {dp.mean() / 1e7:+.2f} Cr", "table": rows,
            "stats": {"brand": brand, "period_a": period_a, "period_b": period_b, "predicted_change_cr": round(float(dp.mean()) / 1e7, 2),
                      "predicted_change_p05_cr": round(float(np.percentile(dp, 5)) / 1e7, 2),
                      "predicted_change_p95_cr": round(float(np.percentile(dp, 95)) / 1e7, 2),
                      "actual_observed_change_cr": round((act_b - act_a) / 1e7, 2), "note": note, "contribution_change_available": True}})


def _groups_of(a, brand: str) -> list[dict[str, str]]:
    summ = outputs.decomposition(a)
    br = next(b for b in summ["brands"] if b["brand"] == brand)
    # contributions are sorted for display; recover the draw order from the brand_groups definition
    from mmx.model.shapley import brand_groups

    b = a.d.brands.index(brand)
    groups, _, _, _ = brand_groups(a.p, a.d, b, np.array([0]))
    assert len(groups) == len(br["contributions"])
    return groups


@tool("contributions", "insights", Tier.READ_ONLY, "What drives a brand's revenue: Shapley contributions by driver and by type, with intervals.")
def contributions(run_id: str, brand: str) -> dict[str, Any]:
    a = active(run_id)
    summ = outputs.decomposition(a)
    br = next((b for b in summ["brands"] if b["brand"] == brand), None)
    if br is None:
        raise AppError(ErrorCode.NOT_FOUND, f"No decomposition for brand '{brand}'")
    table = [{"driver": c["group"], "type": c["type"], "contribution_cr": round(c["total"]["mean"] / 1e7, 2),
              "p05_cr": round(c["total"]["p05"] / 1e7, 2), "p95_cr": round(c["total"]["p95"] / 1e7, 2),
              "share_pct": round(100 * c["share_of_prediction"], 1)} for c in br["contributions"]]
    base_share = br["baseline"]["mean"] / br["prediction"]["mean"]
    return _with_defs({"summary": f"{brand}: baseline {100 * base_share:.1f}% of predicted revenue", "table": table,
            "stats": {"brand": brand, "baseline_share_pct": round(100 * base_share, 1),
                      "predicted_revenue_cr": round(br["prediction"]["mean"] / 1e7, 2),
                      "type_rollup": [{"type": t["type"], "share_pct": round(100 * t["share_of_prediction"], 1)} for t in br["type_rollup"]]}})


@tool("model_status", "insights", Tier.READ_ONLY, "How trustworthy is the active model: scorecard, certification, notes.")
def model_status(run_id: str) -> dict[str, Any]:
    a = active(run_id)
    sc = a.status.get("scorecard", [])
    return {"summary": f"Model {a.model_id} ({a.spec.get('mode')} fit, {a.spec.get('variant')}); certified = {bool(a.status.get('certified'))}",
            "table": [{"check": r["check"], "value": r["value"], "status": r["status"]} for r in sc],
            "stats": {"model_id": a.model_id, "mode": a.spec.get("mode"), "certified": bool(a.status.get("certified")),
                      "fails": sum(1 for r in sc if r["status"] == "fail"), "warns": sum(1 for r in sc if r["status"] == "warn")}}


def media_type_map(run_id: str) -> dict[str, str]:
    """Media name -> media type for the active model (TV -> ATL, YOUTUBE -> DIGITAL), used by the type gate."""
    out: dict[str, str] = {}
    for r in active(run_id).results()["roi"]:
        out.setdefault(r["media"], r["media_type"])
        out.setdefault(r["media"].replace("_", " "), r["media_type"])
    return out


def catalogue(run_id: str) -> dict[str, Any]:
    """Allowed argument values, so the LLM can only pick real brands, channels and periods."""
    a = active(run_id)
    rows = a.results()["roi"]
    periods = []
    try:
        periods = outputs.decomposition(a)["brands"][0]["periods"]
    except Exception:
        pass
    return {"brands": sorted({r["brand"] for r in rows}), "channels": [r["key"] for r in rows],
            "media_types": sorted({r["media_type"] for r in rows}), "metrics": list(METRICS), "periods": periods}


# ---------------------------------------------------------------- concepts, live context, promotions
@tool("explain_concept", "insights", Tier.READ_ONLY,
      "Definitions, formulas, method logic and how-to from the curated knowledge base (cite as [kb:<id>]): ROI, ROAS, profit return, "
      "margins, intervals, decision labels, Shapley, MCMC, adstock, calibration, experiments, agents, privacy, how to operate.")
def explain_concept(run_id: str, query: str) -> dict[str, Any]:
    from mmx import knowledge

    exact = next((sec for sec in knowledge.sections() if query.strip().lower() in (sec.title.lower(), sec.id)), None)
    hits = knowledge.search(query, k=3)
    if exact:
        hits = [exact] + [h for h in hits if h.id != exact.id][:2]
    if not hits:
        raise AppError(ErrorCode.NOT_FOUND, "No knowledge section matches this question", detail={"sections": knowledge.ids()})
    return {"summary": "Knowledge sections: " + ", ".join(f"[kb:{s.id}]" for s in hits),
            "table": [s.public() for s in hits], "stats": {"sections": [s.id for s in hits]}}


@tool("run_context", "insights", Tier.READ_ONLY,
      "What happened in this run: the active model and why, Model Agent experiments, approved calibrations, data changes made by the Data Agent.")
def run_context(run_id: str, topic: str = "active_model") -> dict[str, Any]:
    from mmx.core.storage import get_store
    from mmx.model.calibration import CalibrationService
    from mmx.model.service import ModelService

    store = get_store()
    st = store.load(run_id)
    versions = ModelService(store).list(run_id)
    if topic == "active_model":
        v = next((x for x in versions if x.is_active), None)
        if v is None:
            raise AppError(ErrorCode.NOT_FOUND, "No active model")
        sc = v.scorecard
        return {"summary": f"Active model {v.model_id}: {v.spec.mode.value} fit, {'certified' if v.certified else 'preliminary'}",
                "table": [{"check": r.check, "value": r.value, "status": r.status} for r in sc],
                "stats": {"model_id": v.model_id, "mode": v.spec.mode.value, "certified": v.certified, "change": v.spec.change or "",
                          "parent_model": v.spec.parent_model or "", "started_by": v.spec.started_by, "seasonality_order": v.spec.fourier_order,
                          "calibrations": [c.get("key") for c in v.spec.calibrations], "fails": sum(r.status == "fail" for r in sc),
                          "warns": sum(r.status == "warn" for r in sc)}}
    if topic == "model_agent":
        runs = [a for a in st.agent_runs if a.agent == "model_agent"]
        exps = [v for v in versions if v.spec.started_by == "model_agent"]
        last = runs[-1] if runs else None
        return {"summary": f"{len(runs)} Model Agent run(s), {len(exps)} experiment(s)",
                "table": [{"model_id": v.model_id, "change": v.spec.change or "", "parent": v.spec.parent_model or "", "status": v.status} for v in exps],
                "stats": {"last_status": last.status.value if last else None,
                          "findings": [e.message for e in (last.events if last else []) if e.kind in ("verify", "escalate")][-4:]}}
    if topic == "calibrations":
        cals = CalibrationService(store).list(run_id)
        return {"summary": f"{sum(c.status == 'approved' for c in cals)} approved calibration(s) of {len(cals)}",
                "table": [{"channel": c.study.key, "status": c.status, "estimate": c.study.estimate, "interval_low": c.study.ci_low,
                           "interval_high": c.study.ci_high, "used_by": ", ".join(c.used_by_models)} for c in cals],
                "stats": {"approved": [c.study.key for c in cals if c.status == "approved"]}}
    if topic == "data_changes":
        steps = [s for s in st.recipe if not s.undone]
        return {"summary": f"{len(steps)} recipe step(s); {sum(1 for s in steps if s.approval_id)} approved by an analyst",
                "table": [{"fix": s.fix_code, "tier": int(s.tier), "applied_by": s.applied_by.value, "approved": bool(s.approval_id)} for s in steps],
                "stats": {"steps": len(steps), "by_agent": sum(1 for s in steps if s.applied_by.value == "agent"),
                          "approved": sum(1 for s in steps if s.approval_id), "open_issues": len(st.issues)}}
    raise AppError(ErrorCode.VALIDATION, f"Unknown topic '{topic}'", detail={"known": ["active_model", "model_agent", "calibrations", "data_changes"]})


@tool("promo_roi", "insights", Tier.READ_ONLY,
      "Promotion and discount ROI by brand: incremental promo revenue / discount cost, promo profit return, P(profitable).")
def promo_roi_tool(run_id: str, brand: str | None = None) -> dict[str, Any]:
    from mmx.model.promo import promo_roi

    res = promo_roi(active(run_id))
    rows = [r for r in res["brands"] if (not brand or r["brand"] == brand) and r["roi"]]
    if not rows:
        raise AppError(ErrorCode.NOT_FOUND, f"No promotions found{' for brand ' + brand if brand else ''}")
    table = [{"brand": r["brand"], "promo_weeks": r["promo_weeks"], "avg_depth_pct": round(r["avg_depth_pct"], 1),
              "discount_cost_cr": round(r["discount_cost"] / 1e7, 2), "incremental_revenue_cr": round(r["incremental_revenue"]["mean"] / 1e7, 2),
              "promo_roi": round(r["roi"]["mean"], 2), "promo_roi_p05": round(r["roi"]["p05"], 2), "promo_roi_p95": round(r["roi"]["p95"], 2),
              "promo_profit_return": round(r["profit_return"]["mean"], 2), "p_profitable": round(r["p_profitable"], 2)} for r in rows]
    return _with_defs({"summary": "Promo ROI = incremental promo revenue / discount cost [kb:promo-roi]", "table": table,
                       "stats": {"p_profit_return_above_1": None if len(rows) != 1 else round(rows[0]["p_profitable"], 2),
                                 "method": res["method"]}})
