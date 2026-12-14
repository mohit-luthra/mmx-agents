"""Sealed ground truth, computed from the DGP mean structure.

Uses the same definitions as the model's reporting (design doc 10, 19.5):
national-media ROAS and profit return at brand level only; national media
contribution by cell; retail media ROAS per cell. Full period, window = all weeks.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mmx.synth import company as co
from mmx.synth.dgp import Simulation


def _rev(sim: Simulation, b: str, c: str, vol: np.ndarray) -> np.ndarray:
    return vol * sim.brands[b].net_price[c]


def compute_truth(sim: Simulation) -> dict[str, Any]:
    out: dict[str, Any] = {"seed": sim.seed, "mode": sim.mode, "brands": {}}
    for b, bs in sim.brands.items():
        spec = bs.spec
        base_vol = {c: sim.expected_volume(b, c) for c in co.SALES_CHANNELS}
        base_rev = {c: _rev(sim, b, c, base_vol[c]) for c in co.SALES_CHANNELS}
        total_rev = float(sum(v.sum() for v in base_rev.values()))
        national: dict[str, Any] = {}
        media_rev_total = 0.0
        for m in bs.exposure:
            spend = float(bs.spend[m].sum())
            by_cell = {}
            for c in co.SALES_CHANNELS:
                cf = sim.expected_volume(b, c, drop={m})
                d_units = base_vol[c] - cf
                by_cell[c] = {"units": float(d_units.sum()), "revenue": float(_rev(sim, b, c, d_units).sum())}
            inc_rev = sum(v["revenue"] for v in by_cell.values())
            inc_profit = sum(v["revenue"] * spec.contribution_margin[c] for c, v in by_cell.items())
            media_rev_total += inc_rev
            national[m] = {
                "type": co.NATIONAL_MEDIA[m][0],
                "spend": spend,
                "incremental_revenue": inc_rev,
                "roas": inc_rev / spend if spend > 0 else None,
                "profit_return": inc_profit / spend if spend > 0 else None,
                "effective_margin": inc_profit / inc_rev if inc_rev > 0 else None,
                "contribution_by_cell": by_cell,
                "params": {k: bs.params[m][k] for k in ("beta", "lam", "ec50", "slope", "scale")},
                "cell_weight": bs.cell_weight[m],
            }
        retail: dict[str, Any] = {}
        for (c, m), spend_arr in bs.retail_spend.items():
            spend = float(spend_arr.sum())
            cf = sim.expected_volume(b, c, drop_retail={m})
            inc = float(_rev(sim, b, c, base_vol[c] - cf).sum())
            media_rev_total += inc
            retail[f"{m}@{c}"] = {
                "spend": spend,
                "incremental_revenue": inc,
                "roas": inc / spend if spend > 0 else None,
                "profit_return": inc * spec.contribution_margin[c] / spend if spend > 0 else None,
            }
        out["brands"][b] = {
            "name": spec.name,
            "category": spec.category,
            "launch_week": spec.launch_week,
            "total_revenue": total_rev,
            "media_revenue_share": media_rev_total / total_rev if total_rev else None,
            "national_media": national,
            "retail_media": retail,
            "contribution_margin": spec.contribution_margin,
            "price_elasticity": spec.price_elasticity,
            "wd_elasticity": spec.wd_elasticity,
        }
    return out
