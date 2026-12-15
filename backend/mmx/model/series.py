"""Weekly model-fit series: actual vs predicted revenue, with the base (no media) and the media-driven gap.

Meridian-style "model fit" view, computed from the saved posterior draws (no refit):
- predicted = E[revenue | all drivers] with the exact mixture expectation, 90% interval across draws
- base      = E[revenue | media and umbrella halo switched off]; everything else (price, distribution, promo,
              seasonality, trend) stays. The gap predicted - base is the media-driven revenue.
- actual    = observed revenue, shown only for brand-weeks where every sales channel is observed.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mmx.model.artifacts import Artifacts
from mmx.model.posterior import base_mu, expected_volume, full_mu


def weekly(a: Artifacts, brand: str | None = None) -> dict[str, Any]:
    d, p = a.d, a.p
    bidx = [d.brands.index(brand)] if brand else list(range(d.B))
    price = d.net_price[None]  # (1, B, T, C)
    live = d.live[None, :, :, None].astype(float)
    pred = (expected_volume(p, d, full_mu(p, d)) * price * live)[:, bidx].sum((1, 3))  # (D, T)
    base = (expected_volume(p, d, base_mu(p, d)) * price * live)[:, bidx].sum((1, 3))
    act = np.full(d.T, np.nan)
    full_obs = np.ones(d.T, bool)
    tot = np.zeros(d.T)
    for b in bidx:
        if not d.live[b].any():
            continue
        v = np.exp(d.y[b] + np.log(d.ref_mean[b])[None, :]) * d.net_price[b]  # (T, C)
        obs_b = d.obs[b] & d.live[b]  # (T,) brand-weeks with every cell observed
        full_obs &= obs_b | ~d.live[b]
        tot += np.where(obs_b[:, None], v, 0.0).sum(1)
    act[full_obs] = tot[full_obs]
    # start at the first week any selected brand is on sale (a launch brand has no history before launch)
    t0 = int(np.argmax(d.live[bidx].any(0))) if d.live[bidx].any() else 0
    pred, base, act = pred[:, t0:], base[:, t0:], act[t0:]
    weeks = [str(w.date()) for w in d.weeks[t0:]]
    pm, bm = pred.mean(0), base.mean(0)
    mask = ~np.isnan(act) & (pm > 0)
    mape = float(np.mean(np.abs(act[mask] - pm[mask]) / act[mask]) * 100) if mask.any() else None
    hw = int(a.spec.get("holdout_weeks", 0) or 0)
    hold_mape = None
    if hw:
        hm = mask.copy()
        hm[:-hw] = False
        hold_mape = float(np.mean(np.abs(act[hm] - pm[hm]) / act[hm]) * 100) if hm.any() else None
    return {
        "holdout_weeks": hw, "holdout_mape_pct": hold_mape,
        "brand": brand or "All brands", "weeks": weeks,
        "actual": [None if np.isnan(x) else float(x) for x in act],
        "predicted": [float(x) for x in pm],
        "predicted_p05": [float(x) for x in np.percentile(pred, 5, axis=0)],
        "predicted_p95": [float(x) for x in np.percentile(pred, 95, axis=0)],
        "base": [float(x) for x in bm],
        "media_share_pct": float((pm.sum() - bm.sum()) / pm.sum() * 100) if pm.sum() else 0.0,
        "weekly_mape_pct": mape,
        "definition": "Base = expected revenue with all media and the umbrella halo switched off (price, distribution, promo, "
                      "seasonality and trend unchanged). The shaded gap above it is media-driven revenue.",
    }
