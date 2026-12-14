"""Data-generating process.

Log-linear volume per brand x sales-channel cell (design doc 9.2):

  log V = alpha + trend + season + festive + b_wd log WD + b_price log PriceIdx
          + promo(TPR, display, post-promo dip)
          + sum_m beta_bm * w_bcm * Hill(Adstock(e_bm))      national media (brand level)
          + beta_rm * Hill(Adstock(r_bcm))                   retail media (own cell)
          + halo (umbrella campaign)
          + noise

mode="matched": the functional forms the model will assume.
mode="stress":  Weibull adstock, promo x TV interaction, a latent demand
                confounder that TV planning follows, demand-following retail
                spend (reverse causality), D<->E cannibalisation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from mmx.synth import company as co
from mmx.synth.transforms import adstock, geometric_weights, hill, weibull_weights

Mode = Literal["matched", "stress"]
NOISE_SIGMA = 0.05


@dataclass
class BrandSim:
    spec: co.BrandSpec
    exposure: dict[str, np.ndarray] = field(default_factory=dict)  # national media -> weekly exposure
    spend: dict[str, np.ndarray] = field(default_factory=dict)
    retail_exposure: dict[tuple[str, str], np.ndarray] = field(default_factory=dict)  # (cell, media)
    retail_spend: dict[tuple[str, str], np.ndarray] = field(default_factory=dict)
    base_log: dict[str, np.ndarray] = field(default_factory=dict)  # cell -> non-media log mean
    tpr: dict[str, np.ndarray] = field(default_factory=dict)
    display: dict[str, np.ndarray] = field(default_factory=dict)
    price_index: dict[str, np.ndarray] = field(default_factory=dict)
    net_price: dict[str, np.ndarray] = field(default_factory=dict)
    wd: dict[str, np.ndarray] = field(default_factory=dict)
    oos: dict[str, np.ndarray] = field(default_factory=dict)
    params: dict[str, dict[str, float]] = field(default_factory=dict)  # media -> {lam, ec50, slope, beta, scale}
    cell_weight: dict[str, dict[str, float]] = field(default_factory=dict)  # media -> cell -> w
    live: np.ndarray | None = None  # bool mask: brand on sale


@dataclass
class Simulation:
    seed: int
    mode: Mode
    weeks: pd.DatetimeIndex
    brands: dict[str, BrandSim]
    umbrella_grp: np.ndarray
    umbrella_spend: np.ndarray
    halo_beta: float
    confounder: np.ndarray
    sigma: float

    # ---------- mean structure (used for truth counterfactuals) ----------
    def media_term(self, b: str, cell: str, drop: set[str] | None = None, drop_retail: set[str] | None = None) -> np.ndarray:
        drop = drop or set()
        drop_retail = drop_retail or set()
        bs = self.brands[b]
        n = len(self.weeks)
        total = np.zeros(n)
        tv_h = np.zeros(n)
        for m, x in bs.exposure.items():
            p = bs.params[m]
            if m in drop or p["beta"] == 0.0 or p["scale"] == 0.0:
                continue
            h = hill(adstock(x / p["scale"], self._weights(p)), p["ec50"], p["slope"])
            term = p["beta"] * bs.cell_weight[m][cell] * h
            total += term
            if m == "TV":
                tv_h = term
        if self.mode == "stress":
            total += 1.5 * tv_h * bs.tpr[cell]  # promo x TV interaction (not in the model)
        for (c, m), r in bs.retail_exposure.items():
            if c != cell or m in drop_retail:
                continue
            p = bs.params[f"{m}@{c}"]
            total += p["beta"] * hill(adstock(r / p["scale"], self._weights(p)), p["ec50"], p["slope"])
        if "UMBRELLA" not in drop:
            total += self.halo_beta * hill(adstock(self.umbrella_grp / 40.0, geometric_weights(0.6)), 1.0, 1.5)
        return total

    def _weights(self, p: dict[str, float]) -> np.ndarray:
        if self.mode == "stress":
            return weibull_weights(p["wb_shape"], p["wb_scale"])
        return geometric_weights(p["lam"])

    def log_mean(self, b: str, cell: str, **drop) -> np.ndarray:
        bs = self.brands[b]
        lm = bs.base_log[cell] + self.media_term(b, cell, **drop)
        return np.where(bs.live, lm, -np.inf)

    def expected_volume(self, b: str, cell: str, **drop) -> np.ndarray:
        lm = self.log_mean(b, cell, **drop)
        return np.where(np.isfinite(lm), np.exp(lm + 0.5 * self.sigma**2), 0.0)


# ---------------------------------------------------------------- helpers
def _festive_pulses(weeks: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    out = {}
    for name, dates in co.FESTIVALS.items():
        pulse = np.zeros(len(weeks))
        for d in pd.to_datetime(dates):
            k = int(np.argmin(np.abs((weeks - d).days)))
            for off, val in ((-2, 0.5), (-1, 1.0), (0, 1.0), (1, 0.4)):
                if 0 <= k + off < len(weeks):
                    pulse[k + off] = max(pulse[k + off], val)
        out[name] = pulse
    return out


def _flighting(kind: str, n: int, rng: np.random.Generator, festive: np.ndarray, template: np.ndarray | None = None) -> np.ndarray:
    if kind == "none":
        return np.zeros(n)
    if kind == "always_on":
        on = np.ones(n) * rng.uniform(0.8, 1.2, n)
    elif kind == "burst":
        if template is not None:
            on = (template > 0).astype(float) * rng.uniform(0.85, 1.15, n)  # co-flighted (planted collinearity)
        else:
            on = np.zeros(n)
            t = int(rng.integers(0, 4))
            while t < n:
                length = int(rng.integers(4, 7))
                on[t : t + length] = rng.uniform(0.8, 1.2, min(length, n - t))
                t += length + int(rng.integers(3, 7))
    elif kind == "sparse":
        on = np.zeros(n)
        start = int(rng.integers(20, n - 20))
        on[start : start + 6] = 1.0
    elif kind == "regional":
        on = np.zeros(n)
        for start in rng.choice(np.arange(10, n - 10), size=2, replace=False):
            on[start : start + 4] = 1.0
        return on
    else:
        raise ValueError(kind)
    return on * (1.0 + 0.6 * festive)


def _season(weeks: pd.DatetimeIndex, amp: float, summer: bool) -> np.ndarray:
    woy = weeks.isocalendar().week.to_numpy().astype(float)
    if summer:
        s = amp * np.exp(-(((woy - 20.0) / 7.0) ** 2))
    else:
        s = amp * np.sin(2 * np.pi * woy / 52.0)
    return s - s.mean()


# ---------------------------------------------------------------- simulate
def simulate(seed: int, mode: Mode = "matched") -> Simulation:
    rng = np.random.default_rng(seed)
    weeks = pd.date_range(co.START_DATE, periods=co.N_WEEKS, freq="W-MON")
    n = len(weeks)
    t = np.arange(n)
    pulses = _festive_pulses(weeks)
    festive_any = np.maximum(pulses["diwali"], pulses["holi"])

    # latent demand confounder (stress only): AR(1)
    conf = np.zeros(n)
    if mode == "stress":
        for i in range(1, n):
            conf[i] = 0.8 * conf[i - 1] + rng.normal(0, 0.03)

    umbrella_grp = np.where(pulses["diwali"] > 0, rng.uniform(80, 120, n), 0.0)
    umbrella_spend = umbrella_grp * co.UMBRELLA_COST_PER_GRP

    brands: dict[str, BrandSim] = {}
    for spec in co.BRANDS:
        bs = BrandSim(spec=spec)
        live = t >= spec.launch_week
        bs.live = live

        # --- national media exposure + spend ---
        tv_pattern = None
        for m, plan in spec.media.items():
            mtype, unit, lam, cost = co.NATIONAL_MEDIA[m]
            template = tv_pattern if (m == "YOUTUBE" and tv_pattern is not None and plan.flighting == "burst") else None
            on = _flighting(plan.flighting, n, rng, festive_any, template)
            if mode == "stress" and m == "TV":
                on = on * np.exp(4.0 * conf)  # TV follows expected demand: confounded
            x = on * plan.weekly_exposure * live
            if m == "TV":
                tv_pattern = x
            bs.exposure[m] = x
            bs.spend[m] = x * cost * rng.uniform(0.95, 1.05, n)
            scale = float(x[x > 0].mean()) if (x > 0).any() else 0.0
            bs.params[m] = {
                "beta": plan.beta, "lam": lam, "ec50": plan.ec50, "slope": plan.slope, "scale": scale,
                "wb_shape": 1.6, "wb_scale": 1.0 + 4.0 * lam,
            }
            tilt = plan.cell_tilt or {c: 1.0 for c in co.SALES_CHANNELS}
            norm = sum(spec.channel_share[c] * tilt.get(c, 1.0) for c in co.SALES_CHANNELS)
            bs.cell_weight[m] = {c: tilt.get(c, 1.0) / norm for c in co.SALES_CHANNELS}

        # --- non-media drivers per cell ---
        trend = 0.03 * t / 52.0
        season = _season(weeks, spec.season_amp, spec.summer_peak)
        festive = (0.08 if not spec.summer_peak else 0.05) * pulses["diwali"] + (0.04 if spec.category in ("Beverages", "Foods") else 0.0) * pulses["holi"]
        price_step_week = int(rng.integers(60, 100))
        for c in co.SALES_CHANNELS:
            share = spec.channel_share[c]
            wd0 = {"GT": 0.78, "MT": 0.62, "ECOM": 0.90, "QCOM": 0.55}[c] * rng.uniform(0.9, 1.05)
            walk = np.cumsum(rng.normal(0, 0.004, n))
            wd = np.clip(wd0 + walk - walk.mean(), 0.2, 0.98)
            if spec.launch_week > 0:
                ramp = np.clip((t - spec.launch_week + 1) / 20.0, 0.0, 1.0)
                wd = np.where(live, np.clip(0.12 + (wd0 - 0.12) * ramp, 0.05, 0.98), 0.0)
            pidx = np.where(t >= price_step_week, 1.05, 1.0) * rng.normal(1.0, 0.008, n)
            promo_on = rng.random(n) < spec.promo_rate
            tpr = np.where(promo_on, rng.uniform(0.10, 0.30, n), 0.0) * live
            display = (promo_on & (rng.random(n) < 0.6)).astype(float) * live
            tpr_eff = 0.45 * tpr / (tpr + 0.12)
            dip = np.concatenate([[0.0], tpr_eff[:-1]])
            oos = np.clip(rng.normal(0.03, 0.01, n), 0, 0.2) * live

            alpha = np.log(spec.base_units * share) - 0.10
            base = (
                alpha + trend + season + festive
                + spec.wd_elasticity * np.log(np.where(wd > 0, wd, 1.0) / wd0)
                + spec.price_elasticity * np.log(pidx)
                + tpr_eff - 0.35 * dip + 0.05 * display
                + conf
            )
            bs.base_log[c] = base
            bs.tpr[c] = tpr
            bs.display[c] = display
            bs.price_index[c] = pidx
            bs.net_price[c] = spec.base_price * spec.channel_price_mult[c] * pidx * (1.0 - tpr)
            bs.wd[c] = wd
            bs.oos[c] = oos

        # --- retail media (own cell only) ---
        for m, plan in spec.retail.items():
            cell, unit, lam, cost = co.RETAIL_MEDIA[m]
            on = _flighting(plan.flighting, n, rng, festive_any)
            if mode == "stress":
                demand = np.exp(bs.base_log[cell] - bs.base_log[cell].mean())
                on = on * demand  # bids follow demand: reverse causality
            r = on * plan.weekly_exposure * live
            bs.retail_exposure[(cell, m)] = r
            bs.retail_spend[(cell, m)] = r * cost * rng.uniform(0.95, 1.05, n)
            scale = float(r[r > 0].mean()) if (r > 0).any() else 0.0
            bs.params[f"{m}@{cell}"] = {
                "beta": plan.beta, "lam": lam, "ec50": plan.ec50, "slope": plan.slope, "scale": scale,
                "wb_shape": 1.6, "wb_scale": 1.0 + 4.0 * lam,
            }
        brands[spec.code] = bs

    sim = Simulation(seed, mode, weeks, brands, umbrella_grp, umbrella_spend, 0.02, conf, NOISE_SIGMA)

    # stress: E cannibalises D after launch (not modelled)
    if mode == "stress":
        e_live = brands["E"].live.astype(float)
        for c in co.SALES_CHANNELS:
            brands["D"].base_log[c] = brands["D"].base_log[c] - 0.04 * e_live
    return sim


def realise_volume(sim: Simulation, rng: np.random.Generator) -> dict[tuple[str, str], np.ndarray]:
    """Draw observed volume per (brand, cell)."""
    out = {}
    for b in sim.brands:
        for c in co.SALES_CHANNELS:
            lm = sim.log_mean(b, c)
            if sim.mode == "stress":
                outlier = rng.random(len(lm)) < 0.05
                eps = rng.normal(0, sim.sigma, len(lm)) * np.where(outlier, 3.0, 1.0)
            else:
                eps = rng.normal(0, sim.sigma, len(lm))
            out[(b, c)] = np.where(np.isfinite(lm), np.exp(lm + eps), 0.0)
    return out
