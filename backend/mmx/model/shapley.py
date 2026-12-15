"""Grouped Shapley contribution decomposition on the ORIGINAL revenue scale (design 9.8, 19.4, 19.23).

f(S) = sum over cells of E[V | groups in S present] x net price(S), per draw and week.
- Removed media: exposure 0 (carryover from before the window also 0).
- Removed promo: TPR, post-promo dip and display at 0.
- Removed price: price index at 1.00 AND net realised price at its reference (net price / index), so the
  direct INR effect is removed too (19.4). The price contribution therefore bundles elasticity and the
  INR conversion; it is not "the revenue effect of changing price" (19.23b).
- Removed distribution: weighted distribution at its period mean (log WD = 0), never 0.
- Removed festive / seasonality: pulses and Fourier terms at 0.
- Intercept and trend are never removed: they are the baseline.

Permutation-sampling Shapley with orderings common across draws. Efficiency holds exactly for every
ordering, so baseline + sum of contributions = model prediction for every draw and week. Shapley is
linear in the value function, so per-week values summed to quarters are exact aggregations.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mmx.model.data import ModelData
from mmx.model.math import mixture_mean_factor
from mmx.model.posterior import KAPPA, halo_term, national_terms, retail_terms

REFERENCE_LEVELS = [
    {"group": "Media (national, retail)", "removed_means": "exposure = 0, including carryover from before the window"},
    {"group": "Umbrella halo", "removed_means": "umbrella exposure = 0"},
    {"group": "Promo", "removed_means": "TPR = 0, post-promo dip = 0, display = 0"},
    {"group": "Price", "removed_means": "price index = 1.00 and net price at its reference (net price / index)"},
    {"group": "Distribution", "removed_means": "weighted distribution at its period mean (not 0)"},
    {"group": "Festive / seasonality", "removed_means": "festival pulses = 0, Fourier terms = 0"},
    {"group": "Baseline", "removed_means": "intercept and trend: never removed"},
]


def _quarters(d: ModelData) -> tuple[list[str], np.ndarray]:
    lab = [f"{w.year}-Q{(w.month - 1) // 3 + 1}" for w in d.weeks]
    periods = list(dict.fromkeys(lab))
    return periods, np.array([periods.index(x) for x in lab])


def brand_groups(p: dict[str, np.ndarray], d: ModelData, b: int, draws: np.ndarray) -> tuple[list[dict[str, str]], list[np.ndarray], np.ndarray, int | None]:
    """Log-additive component of each group (D', T, C), the always-on baseline, and the price group index."""
    brand = d.brands[b]
    sub = {k: v[draws] for k, v in p.items()}
    nat, ret = national_terms(sub, d), retail_terms(sub, d)
    c = d.controls
    T, C = d.T, len(d.cells)
    groups: list[dict[str, str]] = []
    comps: list[np.ndarray] = []
    for k, m in enumerate(d.national):
        if m.brand == brand and m.spend.sum() > 0:
            groups.append({"group": m.media, "type": m.media_type})
            comps.append(nat[:, k])
    by_media: dict[str, np.ndarray] = {}
    for r, m in enumerate(d.retail):
        if m.brand == brand:
            arr = by_media.setdefault(m.media, np.zeros((len(draws), T, C)))
            arr[:, :, d.cells.index(m.cell)] += ret[:, r]
    for media, arr in by_media.items():
        groups.append({"group": media, "type": "RETAIL"})
        comps.append(arr)
    h = halo_term(sub, d)
    if not isinstance(h, float):
        groups.append({"group": "Umbrella halo", "type": "HALO"})
        comps.append(np.broadcast_to(h[:, b], (len(draws), T, C)).copy())
    pb = lambda name: sub[name][:, b][:, None, None]  # noqa: E731
    groups.append({"group": "Promo", "type": "PROMO"})
    comps.append(pb("b_tpr") * c["tpr"][b] + pb("b_dip") * c["tpr_lag"][b] + pb("b_disp") * c["display"][b])
    groups.append({"group": "Price", "type": "PRICE"})
    comps.append(pb("b_price") * c["log_price"][b])
    price_idx = len(comps) - 1
    groups.append({"group": "Distribution", "type": "DISTRIBUTION"})
    comps.append(pb("b_wd") * c["log_wd"][b])
    season = np.einsum("tf,df->dt", d.fourier, sub["fourier_brand"][:, b])[:, :, None] + np.einsum("tf,dcf->dtc", d.fourier, sub["fourier_cell_dev"][:, b])
    fest = np.einsum("tf,df->dt", d.festive, sub["festive"][:, b])[:, :, None]
    groups.append({"group": "Festive and seasonality", "type": "SEASONALITY"})
    comps.append(season + fest)
    base = sub["alpha"][:, b][:, None, :] + sub["trend"][:, b][:, None, :] * d.trend[None, :, None]
    return groups, comps, base, price_idx


def decompose_brand(p: dict[str, np.ndarray], d: ModelData, b: int, n_draws: int = 100, orderings: int = 200, seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    D = len(p["alpha"])
    draws = np.sort(rng.choice(D, size=min(n_draws, D), replace=False))
    groups, comps, base, price_idx = brand_groups(p, d, b, draws)
    G = len(groups)
    periods, pidx = _quarters(d)
    P = len(periods)
    agg = np.zeros((d.T, P)); agg[np.arange(d.T), pidx] = 1.0

    pout = p.get("p_outlier", np.zeros(D))[draws]
    factor = mixture_mean_factor(p["resid_var"][draws, b], pout[:, None], KAPPA)  # (D', C)
    scale = (d.ref_mean[b][None, :] * factor)[:, None, :]  # (D', 1, C)
    netp = d.net_price[b]  # (T, C)
    ref_price = netp / np.exp(d.controls["log_price"][b])
    live = d.live[b].astype(float)[None, :, None]

    def value(logmu: np.ndarray, with_price: bool) -> np.ndarray:
        rev = np.exp(logmu) * scale * (netp if with_price else ref_price)[None] * live
        return rev.sum(2) @ agg  # (D', P)

    phi = np.zeros((len(draws), P, G))
    v_empty = value(base, False)
    for _ in range(orderings):
        order = rng.permutation(G)
        cur = base.copy()
        has_price = False
        prev = v_empty
        for g in order:
            cur = cur + comps[g]
            has_price = has_price or g == price_idx
            v = value(cur, has_price)
            phi[:, :, g] += v - prev
            prev = v
    phi /= orderings
    pred = value(base + sum(comps), True)
    recon = float(np.max(np.abs(v_empty + phi.sum(2) - pred)) / max(np.abs(pred).max(), 1.0))

    # actual revenue on observed brand-weeks (statistical view residual; executive view folds it into base)
    actual_v = np.exp(d.y[b] + np.log(d.ref_mean[b])[None, :])
    obs = d.obs[b]
    act = np.where(obs[:, None], actual_v * netp, 0.0).sum(1) @ agg  # (P,)
    pred_obs = (np.exp(base + sum(comps)) * scale * netp[None] * live * obs[None, :, None]).sum(2) @ agg  # (D', P)
    return {"brand": d.brands[b], "groups": groups, "periods": periods, "draws": draws, "phi": phi, "baseline": v_empty, "prediction": pred,
            "actual_observed": act, "prediction_observed": pred_obs, "reconciliation_rel_error": recon, "orderings": orderings}


def _q(x: np.ndarray) -> dict[str, float]:
    return {"mean": float(np.mean(x)), "p05": float(np.percentile(x, 5)), "p95": float(np.percentile(x, 95))}


def summarise(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """JSON-friendly summary for the UI and the results bundle (draw arrays are kept separately)."""
    out = []
    for r in parts:
        phi, base, pred = r["phi"], r["baseline"], r["prediction"]
        tot_pred = pred.sum(1)
        contribs = []
        for g, meta in enumerate(r["groups"]):
            tot = phi[:, :, g].sum(1)
            contribs.append({**meta, "total": _q(tot), "share_of_prediction": float(tot.mean() / tot_pred.mean()) if tot_pred.mean() else 0.0,
                             "by_period": [float(x) for x in phi[:, :, g].mean(0)]})
        types: dict[str, np.ndarray] = {}
        for g, meta in enumerate(r["groups"]):
            types[meta["type"]] = types.get(meta["type"], 0) + phi[:, :, g].sum(1)
        resid = r["actual_observed"] - r["prediction_observed"].mean(0)
        out.append({
            "brand": r["brand"], "periods": r["periods"], "baseline": _q(base.sum(1)), "baseline_by_period": [float(x) for x in base.mean(0)],
            "prediction": _q(tot_pred), "prediction_by_period": [float(x) for x in pred.mean(0)],
            "actual_observed_by_period": [float(x) for x in r["actual_observed"]], "residual_observed_by_period": [float(x) for x in resid],
            "residual_observed_total": float(resid.sum()),
            "contributions": sorted(contribs, key=lambda c: -abs(c["total"]["mean"])),
            "type_rollup": [{"type": t, "total": _q(v), "share_of_prediction": float(v.mean() / tot_pred.mean()) if tot_pred.mean() else 0.0}
                            for t, v in sorted(types.items(), key=lambda kv: -abs(kv[1].mean()))],
            "reconciliation_rel_error": r["reconciliation_rel_error"], "orderings": r["orderings"], "draws": int(len(r["draws"])),
        })
    return {"brands": out, "reference_levels": REFERENCE_LEVELS, "scale": "revenue, INR (original scale; exact mixture expectation)",
            "method": "grouped Shapley, permutation sampling with orderings common across draws; exact efficiency per ordering"}


def decompose(p: dict[str, np.ndarray], d: ModelData, n_draws: int = 100, orderings: int = 200) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    parts = [decompose_brand(p, d, b, n_draws, orderings, seed=b) for b in range(d.B) if d.live[b].any()]
    arrays: dict[str, np.ndarray] = {}
    for r in parts:
        arrays[f"{r['brand']}__phi"] = r["phi"]
        arrays[f"{r['brand']}__baseline"] = r["baseline"]
        arrays[f"{r['brand']}__prediction"] = r["prediction"]
    return summarise(parts), arrays


def exact_shapley(values_fn, G: int) -> np.ndarray:
    """Exact Shapley for small G (validation): values_fn(frozenset) -> array; returns (G, ...)"""
    from itertools import combinations
    from math import factorial

    cache: dict[frozenset, np.ndarray] = {}

    def v(s: frozenset) -> np.ndarray:
        if s not in cache:
            cache[s] = values_fn(s)
        return cache[s]

    out = []
    for i in range(G):
        others = [j for j in range(G) if j != i]
        acc = 0
        for k in range(G):
            for S in combinations(others, k):
                s = frozenset(S)
                acc = acc + factorial(k) * factorial(G - k - 1) / factorial(G) * (v(s | {i}) - v(s))
        out.append(acc)
    return np.array(out)
