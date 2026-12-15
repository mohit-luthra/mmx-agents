"""Locked scorecard (design 9.7). The Model Agent can read it, never change it."""

from __future__ import annotations

from typing import Any

import numpy as np

from mmx.contracts.model import ScoreRow
from mmx.model.data import ModelData
from mmx.model.posterior import expected_volume, full_mu

RHAT_OK, RHAT_WARN = 1.01, 1.05


def _brand_totals(ev_mean: np.ndarray, d: ModelData, weeks_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    actual = np.exp(d.y + np.log(d.ref_mean)[:, None, :])  # (B, T, C) units, nan where unobserved
    m = weeks_mask[:, :, None] & np.isfinite(actual)
    pred = np.where(m, ev_mean, 0).sum(2)
    act = np.where(m, actual, 0).sum(2)
    keep = weeks_mask & (act > 0)
    return act[keep], pred[keep]


def build_scorecard(trace: Any, p: dict[str, np.ndarray], d: ModelData, results: dict[str, Any], holdout_mask: np.ndarray | None,
                    full_fit: bool) -> list[ScoreRow]:
    import arviz as az

    rows: list[ScoreRow] = []
    names = [v for v in ("beta", "lam", "ec50", "b_price", "b_wd", "beta_r") if v in trace.posterior.data_vars]
    try:
        s = az.summary(trace, var_names=names)
        rhat, ess = float(s["r_hat"].max()), float(s["ess_bulk"].min())
    except Exception:
        rhat, ess = float("nan"), float("nan")
    div = int(trace.sample_stats["diverging"].sum()) if "diverging" in trace.sample_stats else 0
    st = "pass" if rhat < RHAT_OK else "warn" if rhat < RHAT_WARN else "fail"
    rows.append(ScoreRow(check="Max R-hat (media and controls)", value=f"{rhat:.3f}", threshold="< 1.01 strict, < 1.05 acceptable", status=st,
                         note="" if full_fit else "Quick fit: short chains; screening only"))
    rows.append(ScoreRow(check="Min bulk ESS", value=f"{ess:.0f}", threshold="> 400 (full fit)", status="pass" if ess > 400 else ("warn" if ess > 100 else "fail")))
    rows.append(ScoreRow(check="Divergent transitions", value=str(div), threshold="0", status="pass" if div == 0 else ("warn" if div < 20 else "fail")))

    ev = expected_volume(p, d, full_mu(p, d)).mean(0)  # (B, T, C)
    train = d.obs.copy()
    if holdout_mask is not None:
        train &= ~holdout_mask
    a, pr = _brand_totals(ev, d, train)
    mape = float(np.mean(np.abs(pr - a) / a)) if len(a) else float("nan")
    rows.append(ScoreRow(check="In-sample MAPE (brand-week)", value=f"{mape:.1%}", threshold="< 10%", status="pass" if mape < 0.10 else "warn"))
    la = np.log(a); r2 = 1 - np.sum((la - np.log(pr)) ** 2) / np.sum((la - la.mean()) ** 2) if len(a) > 1 else float("nan")
    rows.append(ScoreRow(check="R² (log, brand-week)", value=f"{r2:.3f}", threshold="reported, not used for selection", status="info"))
    if holdout_mask is not None and holdout_mask.any():
        ha, hp = _brand_totals(ev, d, holdout_mask & d.obs)
        hm = float(np.mean(np.abs(hp - ha) / ha)) if len(ha) else float("nan")
        rows.append(ScoreRow(check="Holdout MAPE (last weeks, scored once)", value=f"{hm:.1%}", threshold="< 15%", status="pass" if hm < 0.15 else "warn"))

    for b, brand in enumerate(d.brands):
        pn = float(np.mean(p["b_price"][:, b] < 0))
        rows.append(ScoreRow(check=f"Price elasticity sign · {brand}", value=f"P(<0) = {pn:.2f}", threshold="P > 0.9 (volume KPI)", status="pass" if pn > 0.9 else "warn"))
    for br in results["brands"]:
        bs = br["baseline_share"]
        stt = "fail" if bs is not None and bs < 0.20 else "pass" if bs is not None and bs <= 0.97 else "warn"
        rows.append(ScoreRow(check=f"Baseline share · {br['brand']}", value=f"{bs:.0%}" if bs is not None else "–", threshold="hard block < 20%; varies by category",
                             status=stt))
    pd_count = sum(1 for r in results["roi"] if r.get("label") == "prior-dominated")
    rows.append(ScoreRow(check="Prior-dominated media parameters", value=str(pd_count), threshold="reported; excluded from optimisation", status="info"))

    resid = []
    for b in range(d.B):
        for c in range(len(d.cells)):
            m = d.obs[b]
            if m.sum() > 20:
                e = d.y[b, m, c] - (np.log(ev[b, m, c]) - np.log(d.ref_mean[b, c]))
                resid.append(np.corrcoef(e[:-1], e[1:])[0, 1])
    ac = float(np.nanmax(np.abs(resid))) if resid else 0.0
    rows.append(ScoreRow(check="Residual autocorrelation (max |lag-1|)", value=f"{ac:.2f}", threshold="< 0.3", status="pass" if ac < 0.3 else "warn",
                         note="If persistent, the Model Agent may propose one AR(1) sensitivity fit"))
    return rows


def certifies(rows: list[ScoreRow], full_fit: bool) -> bool:
    return full_fit and not any(r.status == "fail" for r in rows)
