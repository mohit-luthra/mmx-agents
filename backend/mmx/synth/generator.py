"""Turn a simulation into the files an analyst actually receives, then plant problems."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from mmx.core.registry import discover
from mmx.synth import company as co
from mmx.synth.dgp import Mode, Simulation, realise_volume, simulate
from mmx.synth.injectors import INJECTORS, InjectionContext
from mmx.synth.truth import compute_truth


@dataclass
class GeneratedDataset:
    seed: int
    mode: Mode
    files: dict[str, pd.DataFrame]  # raw, with planted problems
    clean_files: dict[str, pd.DataFrame]  # same files before planting (sealed)
    truth: dict[str, Any]
    planted: list[dict[str, Any]]


def _clean_files(sim: Simulation, vol: dict[tuple[str, str], np.ndarray]) -> dict[str, pd.DataFrame]:
    wk = sim.weeks.strftime("%Y-%m-%d")
    files: dict[str, pd.DataFrame] = {}

    for b, bs in sim.brands.items():
        rows = []
        for c in co.SALES_CHANNELS:
            v = np.round(vol[(b, c)])
            rows.append(pd.DataFrame({
                "week_start": wk, "brand": b, "brand_name": bs.spec.name, "sales_channel": c,
                "volume_units": v, "sales_value_inr": np.round(v * bs.net_price[c], 2),
            }))
        files[f"sales_{b}.csv"] = pd.concat(rows, ignore_index=True)

    nat = []
    for b, bs in sim.brands.items():
        for m, x in bs.exposure.items():
            unit = co.NATIONAL_MEDIA[m][1]
            nat.append(pd.DataFrame({
                "week_start": wk, "brand": b, "media": m,
                "spend_inr": np.round(bs.spend[m], 2),
                "exposure": np.round(x, 2) if unit != "spend_proxy" else np.nan,
                "exposure_unit": unit,
            }))
    nat.append(pd.DataFrame({
        "week_start": wk, "brand": "UMBRELLA", "media": "TV",
        "spend_inr": np.round(sim.umbrella_spend, 2), "exposure": np.round(sim.umbrella_grp, 2), "exposure_unit": "grp",
    }))
    files["media_national.csv"] = pd.concat(nat, ignore_index=True)

    ret = []
    for b, bs in sim.brands.items():
        for (c, m), r in bs.retail_exposure.items():
            ret.append(pd.DataFrame({
                "week_start": wk, "brand": b, "sales_channel": c, "media": m,
                "spend_inr": np.round(bs.retail_spend[(c, m)], 2), "impressions": np.round(r),
            }))
    files["media_retail.csv"] = pd.concat(ret, ignore_index=True)

    tr = []
    for b, bs in sim.brands.items():
        for c in co.SALES_CHANNELS:
            tr.append(pd.DataFrame({
                "week_start": wk, "brand": b, "sales_channel": c,
                "price_index": np.round(bs.price_index[c], 4),
                "net_price_inr": np.round(bs.net_price[c], 2),
                "tpr_depth": np.round(bs.tpr[c], 3),
                "display_flag": bs.display[c].astype(int),
                "weighted_distribution": np.round(bs.wd[c], 4),
                "oos_pct": np.round(bs.oos[c], 4),
            }))
    files["trade.csv"] = pd.concat(tr, ignore_index=True)

    files["margins.csv"] = pd.DataFrame([
        {"brand": b, "sales_channel": c, "contribution_margin": bs.spec.contribution_margin[c]}
        for b, bs in sim.brands.items() for c in co.SALES_CHANNELS
    ])

    months = pd.date_range(co.START_DATE, periods=36, freq="MS")
    trk = []
    for b, bs in sim.brands.items():
        launch = sim.weeks[min(bs.spec.launch_week, len(sim.weeks) - 1)] if bs.spec.launch_week else months[0]
        aw = np.clip(0.35 + 0.002 * np.arange(len(months)), 0, 0.9)
        trk.append(pd.DataFrame({
            "month_start": months.strftime("%Y-%m-%d"), "brand": b,
            "awareness_pct": np.where(months >= launch, np.round(aw, 3), np.nan),
        }))
    files["brand_tracker.csv"] = pd.concat(trk, ignore_index=True)
    return files


def _lift_studies(truth: dict[str, Any], rng: np.random.Generator) -> pd.DataFrame:
    yt = truth["brands"]["A"]["national_media"].get("YOUTUBE", {})
    est = float(yt.get("roas") or 1.5) * float(rng.uniform(0.9, 1.1))
    return pd.DataFrame([
        {"study_id": "LS-001", "brand": "A", "channel": "YOUTUBE", "metric_type": "awareness_lift",
         "estimate": 0.06, "ci_low": 0.03, "ci_high": 0.09, "start": "2024-06-03", "end": "2024-07-15", "geography": "national"},
        {"study_id": "LS-002", "brand": "A", "channel": "YOUTUBE", "metric_type": "incremental_roas",
         "estimate": round(est, 2), "ci_low": round(est * 0.7, 2), "ci_high": round(est * 1.3, 2),
         "start": "2025-02-03", "end": "2025-03-17", "geography": "MH,KA,TN,DL"},
    ])


def generate(seed: int, mode: Mode = "matched") -> GeneratedDataset:
    discover("mmx.synth.injectors")
    sim = simulate(seed, mode)
    rng = np.random.default_rng(seed + 1)
    vol = realise_volume(sim, rng)
    clean = _clean_files(sim, vol)
    truth = compute_truth(sim)
    clean["lift_studies.csv"] = _lift_studies(truth, np.random.default_rng(seed + 2))

    files = {k: v.copy() for k, v in clean.items()}
    ctx = InjectionContext(rng=np.random.default_rng(seed + 3), sim=sim, files=files)
    planted = []
    for key, inj in INJECTORS.items():
        rec = inj.apply(ctx)
        planted.append({"key": key, "description": inj.description, "expected_validator": inj.expected_validator, **rec})
    truth["planted"] = planted
    return GeneratedDataset(seed, mode, ctx.files, clean, truth, planted)
