"""Deterministic model diagnosis for the Model Agent (design 4, 9.7, 19.8, 20.4).

Produces (a) candidate experiments, each exactly ONE change, and (b) advisory findings that a refit
cannot fix (collinear flighting, prior-dominated channels) with the remedy: a lift study through the
calibration protocol, or a geo test. The locked scorecard decides; the agent cannot edit it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mmx.contracts.model import ModelVersion
from mmx.model.data import ModelData

FOURIER_CAP = 3


def _row(v: ModelVersion, prefix: str):
    return next((r for r in v.scorecard if r.check.startswith(prefix)), None)


def score(v: ModelVersion) -> tuple[int, int, float]:
    """(fails, warns, error metric) - lower is better. Holdout MAPE if present, else in-sample MAPE."""
    fails = sum(1 for r in v.scorecard if r.status == "fail")
    warns = sum(1 for r in v.scorecard if r.status == "warn")
    hm = _row(v, "Holdout MAPE") or _row(v, "In-sample MAPE")
    err = float(hm.value.strip("%")) if hm and hm.value.strip("%").replace(".", "", 1).isdigit() else 99.0
    return fails, warns, err


def better(new: ModelVersion, old: ModelVersion) -> tuple[bool, str]:
    a, b = score(new), score(old)
    if a[0] != b[0]:
        return a[0] < b[0], f"scorecard fails {b[0]} -> {a[0]}"
    if a[1] != b[1]:
        if a[2] > b[2] + 0.5:
            return False, f"warnings {b[1]} -> {a[1]} but error worsened {b[2]:.1f}% -> {a[2]:.1f}%"
        return a[1] < b[1], f"scorecard warnings {b[1]} -> {a[1]}"
    if abs(a[2] - b[2]) >= 0.2:
        return a[2] < b[2], f"error {b[2]:.1f}% -> {a[2]:.1f}%"
    return False, "no material difference on the locked scorecard"


def candidates(v: ModelVersion, tried: set[str]) -> list[dict[str, Any]]:
    out = []
    rh, div, ess = _row(v, "Max R-hat"), _row(v, "Divergent"), _row(v, "Min bulk ESS")
    if any(r is not None and r.status != "pass" for r in (rh, div, ess)):
        ta = min(0.97, max(v.spec.target_accept, 0.9) + 0.05)
        out.append({"id": "sampler", "change": f"Raise target_accept to {ta:.2f} and tune longer (sampler only; the model is unchanged)",
                    "overrides": {"target_accept": ta, "tune": max(v.spec.tune, 500)},
                    "evidence": f"R-hat {rh.value if rh else '-'}, ESS {ess.value if ess else '-'}, divergences {div.value if div else '-'}"})
    ac = _row(v, "Residual autocorrelation")
    if ac and ac.status != "pass" and v.spec.fourier_order < FOURIER_CAP:
        out.append({"id": f"fourier{v.spec.fourier_order + 1}", "change": f"Add one Fourier harmonic: order {v.spec.fourier_order} -> {v.spec.fourier_order + 1} "
                    f"(cap {FOURIER_CAP}; the holdout decides)", "overrides": {"fourier_order": v.spec.fourier_order + 1},
                    "evidence": f"residual lag-1 autocorrelation {ac.value}"})
    sampler_checks = ("Max R-hat", "Min bulk ESS", "Divergent")
    fails = [r for r in v.scorecard if r.status == "fail" and not r.check.startswith(sampler_checks)]  # structural, not sampling
    if fails and v.spec.variant.value == "champion":
        out.append({"id": "fallback", "change": "Fit the per-brand fallback (no pooling, Gaussian errors) for comparison",
                    "overrides": {"variant": "fallback"}, "evidence": "; ".join(f"{r.check} = {r.value}" for r in fails[:3])})
    return [c for c in out if c["id"] not in tried]


def advisories(d: ModelData, results: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    by_brand: dict[str, list] = {}
    for m in d.national:
        by_brand.setdefault(m.brand, []).append(m)
    for brand, ms in by_brand.items():
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                x, y = ms[i].exposure, ms[j].exposure
                live = d.live[d.brands.index(brand)] & ((x > 0) | (y > 0))
                if live.sum() < 20 or x[live].std() == 0 or y[live].std() == 0:
                    continue
                r = float(np.corrcoef(x[live], y[live])[0, 1])
                if r > 0.66:
                    out.append({"kind": "collinearity", "brand": brand, "channels": [ms[i].key, ms[j].key], "correlation": round(r, 2),
                                "finding": f"{ms[i].key} and {ms[j].key} were flighted together (correlation {r:.2f}): history cannot separate their effects, "
                                           "so their ROAS can trade off against each other.",
                                "remedy": f"Calibrate one of them with a lift study (Model page, Calibration), or run a geo test that varies "
                                          f"{ms[j].media} independently of {ms[i].media}."})
    for r in results.get("roi", []):
        if r.get("label") == "prior-dominated":
            out.append({"kind": "prior_dominated", "brand": r["brand"], "channels": [r["key"]],
                        "finding": f"{r['key']} is prior-dominated: the data barely moved the prior.",
                        "remedy": f"Not measurable from history. A 6-week geo holdout in 4 states would resolve {r['key']}; feed the result back through calibration."})
        elif r["roas"]["p05"] > 0 and r["roas"]["p95"] / max(r["roas"]["p05"], 1e-9) > 12 and r["level"] == "brand" and r["spend"] > 0:
            out.append({"kind": "wide_interval", "brand": r["brand"], "channels": [r["key"]],
                        "finding": f"{r['key']} ROAS interval is wide ({r['roas']['p05']:.2f} to {r['roas']['p95']:.2f}).",
                        "remedy": "A geo test or a lift study would narrow it; until then budget moves on this channel are labelled weakly supported."})
    out.sort(key=lambda a: (a["kind"] != "collinearity", -a.get("correlation", 0)))
    return out
