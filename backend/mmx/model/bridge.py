"""Revenue bridge (Meridian / due-to waterfall): what moved revenue between two periods, by driver, with intervals.

Built from the saved Shapley decomposition draws. Shapley is linear in the value function, so per-period
contributions add up exactly: start + sum of driver changes = end, for every draw.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mmx.core.errors import AppError, ErrorCode
from mmx.model import outputs
from mmx.model.artifacts import Artifacts
from mmx.model.shapley import brand_groups


def _sel(periods: list[str], spec: str) -> list[int]:
    spec = spec.strip().upper()
    idx = [i for i, p in enumerate(periods) if p == spec or (len(spec) == 4 and p.startswith(spec))]
    if not idx:
        raise AppError(ErrorCode.VALIDATION, f"Unknown period '{spec}'", detail={"known": periods})
    return idx


def bridge(a: Artifacts, period_a: str, period_b: str, brand: str | None = None) -> dict[str, Any]:
    summ = outputs.decomposition(a)
    dr = outputs.decomposition_draws(a)
    brands = [b["brand"] for b in summ["brands"] if brand in (None, "", "All", b["brand"])]
    if not brands:
        raise AppError(ErrorCode.NOT_FOUND, f"No decomposition for brand '{brand}'")
    periods = summ["brands"][0]["periods"]
    ia, ib = _sel(periods, period_a), _sel(periods, period_b)
    acc: dict[tuple[str, str], np.ndarray] = {}
    start = end = 0.0
    start_d = end_d = None
    for br in brands:
        b = a.d.brands.index(br)
        groups, _, _, _ = brand_groups(a.p, a.d, b, np.array([0]))
        phi, base, pred = dr[f"{br}__phi"], dr[f"{br}__baseline"], dr[f"{br}__prediction"]
        for g, meta in enumerate(groups):
            key = (meta["group"] if meta["type"] not in ("PROMO", "PRICE", "DISTRIBUTION", "SEASONALITY", "HALO") else meta["group"], meta["type"])
            acc[key] = acc.get(key, 0) + (phi[:, ib, g].sum(1) - phi[:, ia, g].sum(1))
        acc[("Base trend", "BASE")] = acc.get(("Base trend", "BASE"), 0) + (base[:, ib].sum(1) - base[:, ia].sum(1))
        sa, sb = pred[:, ia].sum(1), pred[:, ib].sum(1)
        start_d = sa if start_d is None else start_d + sa
        end_d = sb if end_d is None else end_d + sb
    steps = []
    for (name, typ), v in acc.items():
        steps.append({"driver": name, "type": typ, "change": float(v.mean()), "p05": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95))})
    steps.sort(key=lambda s: -abs(s["change"]))
    start, end = float(start_d.mean()), float(end_d.mean())
    return {"brand": brand or "All brands", "period_a": period_a, "period_b": period_b, "start": start, "end": end,
            "change": end - start, "change_p05": float(np.percentile(end_d - start_d, 5)), "change_p95": float(np.percentile(end_d - start_d, 95)),
            "steps": steps, "reconciles": abs(start + sum(s["change"] for s in steps) - end) < 1e-6 * max(abs(end), 1.0),
            "periods": periods,
            "note": "Predicted revenue (model expectation). Drivers are Shapley contributions on the revenue scale; they add up exactly."}
