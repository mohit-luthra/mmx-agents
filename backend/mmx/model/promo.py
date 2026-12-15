"""Promotion and discount ROI, computed from the saved decomposition draws and the observed data (no refit).

- Incremental promo revenue: the Shapley contribution of the promo group (temporary price reductions, the
  post-promo dip and display), revenue scale, per posterior draw.
- Discount cost: revenue given away on every unit sold in promo weeks = units x pre-discount price x depth,
  from observed brand-weeks. Pre-discount price = net price / (1 - depth).
- Promo ROI = incremental promo revenue / discount cost; promo profit return = that x effective margin
  (margin weighted by where the discount was spent); breakeven 1.0.
Display costs and retailer funding are not in the data, so the cost side is the discount only.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mmx.model import outputs
from mmx.model.artifacts import Artifacts
from mmx.model.shapley import brand_groups


def _q(x: np.ndarray) -> dict[str, float]:
    return {"mean": float(x.mean()), "p05": float(np.percentile(x, 5)), "p95": float(np.percentile(x, 95))}


def promo_roi(a: Artifacts) -> dict[str, Any]:
    d, p = a.d, a.p
    summ = outputs.decomposition(a)
    dr = outputs.decomposition_draws(a)
    tpr = d.controls["tpr"]  # (B, T, C)
    rows = []
    tot_inc = None
    tot_cost = tot_cost_margin = 0.0
    for bsum in summ["brands"]:
        brand = bsum["brand"]
        b = d.brands.index(brand)
        groups, _, _, _ = brand_groups(p, d, b, np.array([0]))
        gi = next((i for i, g in enumerate(groups) if g["type"] == "PROMO"), None)
        if gi is None:
            continue
        inc = dr[f"{brand}__phi"][:, :, gi].sum(1)  # (draws,) full modelling window
        obs = (d.obs[b] & d.live[b])[:, None] & ~np.isnan(d.y[b])  # (T, C)
        vol = np.where(obs, np.exp(np.nan_to_num(d.y[b])) * d.ref_mean[b][None, :], 0.0)
        depth = np.clip(tpr[b], 0.0, 0.95)
        cost_tc = vol * d.net_price[b] * depth / (1.0 - depth)  # (T, C)
        cost = float(cost_tc.sum())
        promo_weeks = int(((depth > 0) & obs).any(1).sum())
        if cost <= 0:
            rows.append({"brand": brand, "promo_weeks": promo_weeks, "discount_cost": 0.0, "incremental_revenue": _q(inc), "roi": None,
                         "profit_return": None, "p_profitable": None, "effective_margin": None, "avg_depth_pct": 0.0})
            continue
        w = cost_tc.sum(0) / cost
        margin = float(np.nansum(w * d.margin[b]))
        roi = inc / cost
        pr = roi * margin
        avg_depth = float(depth[(depth > 0) & obs].mean() * 100) if ((depth > 0) & obs).any() else 0.0
        rows.append({"brand": brand, "promo_weeks": promo_weeks, "discount_cost": cost, "incremental_revenue": _q(inc), "roi": _q(roi),
                     "profit_return": _q(pr), "p_profitable": float(np.mean(pr > 1.0)), "effective_margin": margin, "avg_depth_pct": avg_depth})
        tot_inc = inc if tot_inc is None else tot_inc + inc
        tot_cost += cost
        tot_cost_margin += cost * margin
    total = None
    if tot_inc is not None and tot_cost > 0:
        m = tot_cost_margin / tot_cost
        total = {"discount_cost": tot_cost, "incremental_revenue": _q(tot_inc), "roi": _q(tot_inc / tot_cost),
                 "profit_return": _q(tot_inc / tot_cost * m), "p_profitable": float(np.mean(tot_inc / tot_cost * m > 1.0)), "effective_margin": m}
    return {"model_id": a.model_id, "brands": rows, "total": total,
            "method": "Incremental promo revenue = Shapley contribution of the promo group (TPR, post-promo dip, display), revenue scale. "
                      "Discount cost = units sold in promo weeks x pre-discount price x discount depth, observed data. "
                      "Promo profit return = promo ROI x effective margin; breakeven 1.0. Display and retailer funding costs are not in the data."}
