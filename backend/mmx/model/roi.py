"""ROI from posterior draws (design doc 10, 19.5; reporting levels per v1.4).

- National media: ROAS / profit return / mROAS at BRAND level; contribution share by cell.
- Retail media: ROAS per cell (spend is genuinely cell-specific).
- Volume model: incremental revenue = net realised price x incremental volume.
- Breakeven ROAS = 1 / effective margin, weighted by where the incremental revenue lands.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mmx.model.data import ModelData
from mmx.model.posterior import expected_volume, full_mu, national_terms, retail_terms

CURVE_MULTIPLIERS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
PRIOR_WIDTH_BETA = None  # computed lazily


def _q(x: np.ndarray) -> dict[str, float]:
    return {"mean": float(np.mean(x)), "p05": float(np.percentile(x, 5)), "p50": float(np.percentile(x, 50)), "p95": float(np.percentile(x, 95))}


def _prior_beta_width(wide: float, rng: np.random.Generator) -> float:
    mu = rng.normal(np.log(0.05), 1.0, 20000)
    tau = np.abs(rng.normal(0, 0.5, 20000))
    b = np.exp(mu + tau * wide * rng.normal(0, 1, 20000))
    return float(np.percentile(b, 95) - np.percentile(b, 5))


def compute(p: dict[str, np.ndarray], d: ModelData, keep_draws: dict[str, np.ndarray] | None = None) -> dict[str, Any]:
    """keep_draws: if given, filled with per-key draws of ROAS / profit return / mROAS (for P(X > Y) comparisons)."""
    rng = np.random.default_rng(0)
    nat = national_terms(p, d)
    ret = retail_terms(p, d)
    mu = full_mu(p, d, nat, ret)
    ev = expected_volume(p, d, mu)  # (D, B, T, C)
    live = d.live[None, :, :, None]
    price = d.net_price[None]
    bi = {b: i for i, b in enumerate(d.brands)}
    rows, curves = [], []

    def summarise(key, brand, media, mtype, level, cell, inc_rev_c, inc_rev_marg_c, spend_total, margin_c, extra):
        # inc_rev_c: (D, C) total incremental revenue by cell
        roas = inc_rev_c.sum(1) / spend_total
        profit = (inc_rev_c * margin_c[None]).sum(1) / spend_total
        cm_eff = np.divide(profit, roas, out=np.full_like(roas, np.nan), where=roas > 0)
        mroas = inc_rev_marg_c.sum(1) / (0.01 * spend_total)
        mprofit = (inc_rev_marg_c * margin_c[None]).sum(1) / (0.01 * spend_total)
        cm_marg = np.divide(mprofit, mroas, out=np.full_like(mroas, np.nan), where=mroas > 0)
        share = inc_rev_c.mean(0) / max(inc_rev_c.mean(0).sum(), 1e-9)
        cm_e = float(np.nanmean(cm_eff))
        if keep_draws is not None:
            keep_draws[f"{key}__roas"] = roas
            keep_draws[f"{key}__profit_return"] = profit
            keep_draws[f"{key}__mroas"] = mroas
            keep_draws[f"{key}__marginal_profit_return"] = mprofit
        return {
            "key": key, "brand": brand, "media": media, "media_type": mtype, "level": level, "cell": cell,
            "spend": float(spend_total), "incremental_revenue": _q(inc_rev_c.sum(1)),
            "roas": _q(roas), "profit_return": _q(profit), "mroas": _q(mroas), "marginal_profit_return": _q(mprofit),
            "effective_margin": cm_e, "marginal_effective_margin": float(np.nanmean(cm_marg)),
            "breakeven_roas": (1.0 / cm_e) if cm_e and cm_e > 0 else None,
            "p_profitable": float(np.mean(profit > 1.0)),
            "contribution_share_by_cell": {c: float(s) for c, s in zip(d.cells, share)},
            **extra,
        }

    # national media (brand level)
    for k, m in enumerate(d.national):
        b = bi[m.brand]
        spend = float(m.spend[d.live[b]].sum())
        if spend <= 0:
            continue
        evb = ev[:, b]
        inc_v = evb * (1.0 - np.exp(-nat[:, k]))  # (D, T, C)
        inc_rev = (inc_v * price[:, b] * live[:, b]).sum(1)  # (D, C)
        nat_up = national_terms(p, d, scale={k: 1.01})[:, k]
        marg_v = evb * (np.exp(nat_up - nat[:, k]) - 1.0)
        marg_rev = (marg_v * price[:, b] * live[:, b]).sum(1)
        bw = p["beta"][:, k]
        post_w = float(np.percentile(bw, 95) - np.percentile(bw, 5))
        prior_w = _prior_beta_width(2.0 if m.wide_prior else 1.0, rng)
        prior_dom = post_w > 0.8 * prior_w
        child = m.brand in d.parent
        label = "borrowed from " + d.parent[m.brand] if child else ("prior-dominated" if prior_dom else "measured")
        rows.append(summarise(m.key, m.brand, m.media, m.media_type, "brand", None, inc_rev, marg_rev, spend, d.margin[b],
                              {"label": label, "spend_proxy": bool(m.uses_spend_proxy), "posterior_prior_width_ratio": post_w / prior_w}))
        # response curve: scale the historical flighting pattern; constant cost per exposure assumed
        base_ev = evb * np.exp(-nat[:, k])
        pts = []
        for mult in CURVE_MULTIPLIERS:
            term = national_terms(p, d, scale={k: mult})[:, k] if mult not in (0.0, 1.0) else (np.zeros_like(nat[:, k]) if mult == 0 else nat[:, k])
            inc = ((base_ev * (np.exp(term) - 1.0)) * price[:, b] * live[:, b]).sum((1, 2))
            pts.append({"multiplier": mult, "spend": spend * mult, **_q(inc), "beyond_history": bool(mult > 1.2)})
        curves.append({"key": m.key, "brand": m.brand, "media": m.media, "points": pts})

    # retail media (cell level)
    for r, m in enumerate(d.retail):
        b, c = bi[m.brand], d.cells.index(m.cell)
        spend = float(m.spend[d.live[b]].sum())
        if spend <= 0:
            continue
        evc = ev[:, b, :, c]
        inc = (evc * (1.0 - np.exp(-ret[:, r])) * price[:, b, :, c] * d.live[b]).sum(1)
        up = retail_terms(p, d, scale={r: 1.01})[:, r]
        marg = (evc * (np.exp(up - ret[:, r]) - 1.0) * price[:, b, :, c] * d.live[b]).sum(1)
        inc_c = np.zeros((len(inc), len(d.cells))); inc_c[:, c] = inc
        marg_c = np.zeros_like(inc_c); marg_c[:, c] = marg
        rows.append(summarise(m.key, m.brand, m.media, "RETAIL", "cell", m.cell, inc_c, marg_c, spend, d.margin[b], {"label": "measured", "spend_proxy": False}))

    # brand totals and baseline share
    brands = []
    for b, brand in enumerate(d.brands):
        tot = (ev[:, b] * price[:, b] * live[:, b]).sum((1, 2))
        media_rev = sum(r["incremental_revenue"]["mean"] for r in rows if r["brand"] == brand)
        brands.append({"brand": brand, "total_revenue": float(tot.mean()), "media_revenue": float(media_rev),
                       "baseline_share": float(1 - media_rev / tot.mean()) if tot.mean() > 0 else None})
    return {"roi": rows, "curves": curves, "brands": brands}


def recovery(results: dict[str, Any], truth: dict[str, Any]) -> list[dict[str, Any]]:
    """True vs estimated ROAS with 90% interval coverage (matched-mode parameter-level truth)."""
    out = []
    for r in results["roi"]:
        tb = truth["brands"].get(r["brand"], {})
        if r["level"] == "brand":
            t = tb.get("national_media", {}).get(r["media"], {}).get("roas")
        else:
            t = tb.get("retail_media", {}).get(f"{r['media']}@{r['cell']}", {}).get("roas")
        if t is None:
            continue
        out.append({"key": r["key"], "brand": r["brand"], "media": r["media"], "level": r["level"], "label": r["label"],
                    "true_roas": t, "est_mean": r["roas"]["mean"], "p05": r["roas"]["p05"], "p95": r["roas"]["p95"],
                    "covered": bool(r["roas"]["p05"] <= t <= r["roas"]["p95"]), "abs_error": abs(r["roas"]["mean"] - t)})
    return out
