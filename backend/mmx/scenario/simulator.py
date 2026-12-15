"""Plan simulator: brand revenue and profit for a media plan, on every posterior draw (design 11).

Planning basis (stored with every scenario):
- The plan quarter is the next 13 weeks. Non-media drivers (distribution, price, promo, festive,
  seasonality) are held at the SAME QUARTER LAST YEAR, which is in the data.
- A plan scales each channel's historical weekly flighting pattern in that quarter by a multiplier.
  Spend = multiplier x last year's quarter spend (constant cost per exposure).
- Opening adstock comes from actual media before the quarter; the effect is measured over the quarter
  plus an 8-week carryover tail (tail-week media held at actual), so carryover is counted, not dropped.
- Other channels stay at their plan multiplier (1.0 = last year) while one moves.

Exactness and speed: adstock is linear in exposure, so for a multiplier m on the quarter's flighting
the adstocked exposure is exactly A(m) = A_fixed + m * A_quarter (A_fixed = carryover from history and the
tail weeks). The media term is beta x Hill(A(m)) in closed form, smooth in m, with an analytic gradient.
The optimizer uses those gradients, so SLSQP with multi-start takes seconds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mmx.model.artifacts import Artifacts
from mmx.model.math import hill, geo_weights, lag_matrix, mixture_mean_factor
from mmx.model.posterior import KAPPA, base_mu, halo_term

MAX_MULT = 3.0
GRID = np.array([0.0, MAX_MULT])  # kept for callers that read the allowed multiplier range
HORIZON, TAIL = 13, 8


@dataclass
class Channel:
    idx: int
    key: str
    brand: str
    b: int
    media: str
    media_type: str
    pot: str  # budget pot: ATL / BTL / DIGITAL / RETAIL
    kind: str  # national | retail
    cell: int | None
    spend: float  # last year's quarter spend (INR)
    weekly_cap_mult: float  # 1.2 x historical weekly max / quarter weekly max
    label: str
    hist_weeks_near: int  # weeks in history with weekly spend within +-25% of plan level at m=1


class PlanSimulator:
    def __init__(self, a: Artifacts, horizon: int = HORIZON, tail: int = TAIL, roi_rows: list[dict] | None = None) -> None:
        d, p = a.d, a.p
        self.a, self.d = a, d
        T = d.T
        self.w0 = max(T - 52, 9)
        self.w1 = min(self.w0 + horizon, T)
        self.e1 = min(self.w1 + tail, T)
        self.eval_t = np.arange(self.w0, self.e1)
        self.win_t = np.arange(self.w0, self.w1)
        self.weeks = [str(w.date()) for w in d.weeks[self.w0:self.w1]]
        self.D = len(p["alpha"])
        self.B, self.C = d.B, len(d.cells)
        labels = {r["key"]: r.get("label", "measured") for r in (roi_rows or [])}

        base = base_mu(p, d) + halo_term(p, d)  # (D, B, T, C)
        self.base = base[:, :, self.eval_t, :]
        # media without spend in the plan quarter cannot be scaled; their actual carryover is kept as a fixed term
        self._fixed_media(p, d)
        pout = p.get("p_outlier", np.zeros(self.D))
        self.factor = mixture_mean_factor(p["resid_var"], pout[:, None, None], KAPPA)  # (D, B, C)
        self.price = d.net_price[:, self.eval_t, :]  # (B, Te, C)
        self.live = d.live[:, self.eval_t].astype(float)  # (B, Te)
        self.ref = d.ref_mean  # (B, C)
        self.margin = d.margin  # (B, C)
        self.resid_sd = np.sqrt(p["resid_var"])  # (D, B, C)
        self.pout = pout

        self.channels: list[Channel] = []
        self.hist_spend: list[np.ndarray] = []  # weekly spend before the plan quarter (support checks)
        self.A_fix: list[np.ndarray] = []  # (D, Te) adstocked exposure that does not scale with the plan
        self.A_win: list[np.ndarray] = []  # (D, Te) adstocked exposure from the plan quarter (scales with m)
        self.hp: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []  # beta, ec50, slope (D,)
        self.cellw: list[np.ndarray | None] = []  # national: (D, C)
        bi = {b: i for i, b in enumerate(d.brands)}
        for k, m in enumerate(d.national):
            self._add(k, m, "national", None, bi[m.brand], p["lam"][:, k], p["ec50"][:, k], p["slope"][:, k], p["beta"][:, k],
                      labels.get(m.key, "measured"), p["cell_w"][:, k])
        for r, m in enumerate(d.retail):
            self._add(r, m, "retail", d.cells.index(m.cell), bi[m.brand], p["lam_r"][:, r], p["ec50_r"][:, r], p["slope_r"][:, r], p["beta_r"][:, r],
                      labels.get(m.key, "measured"), None)
        self.n = len(self.channels)
        self.spend0 = np.array([c.spend for c in self.channels])
        self._noise: dict[int, np.ndarray] = {}
        self.base_rev = self.revenue(np.ones(self.n))  # (D, B)

    # ------------------------------------------------------------------ setup
    def _add(self, k, m, kind, cell, b, lam, ec50, slope, beta, label, cw) -> None:
        win_spend = float(m.spend[self.win_t].sum())
        if win_spend <= 0:
            return  # nothing to scale (e.g. not live last year); stays at actual
        w = geo_weights(lam)  # (D, L+1)
        x_fix = m.exposure.copy(); x_fix[self.win_t] = 0.0
        x_win = np.zeros_like(m.exposure); x_win[self.win_t] = m.exposure[self.win_t]
        a_fix = w @ lag_matrix(x_fix)[self.eval_t].T  # (D, Te)
        a_win = w @ lag_matrix(x_win)[self.eval_t].T
        sp = m.spend
        qmax = float(sp[self.win_t].max())
        hmax = float(sp[: self.w0].max()) if self.w0 > 0 else qmax
        cap = 1.2 * max(hmax, qmax) / qmax if qmax > 0 else 1.0
        level = sp[self.win_t][sp[self.win_t] > 0].mean()
        hist = sp[: self.w0]
        near = int(((hist > 0.75 * level) & (hist < 1.25 * level * 1.3)).sum())
        self.channels.append(Channel(len(self.channels), m.key, m.brand, b, m.media, m.media_type,
                                     m.media_type if m.media_type in ("ATL", "BTL", "DIGITAL", "RETAIL") else "OTHER",
                                     kind, cell, win_spend, float(cap), label, near))
        self.A_fix.append(a_fix)
        self.A_win.append(a_win)
        self.hp.append((beta, ec50, slope))
        self.cellw.append(cw)
        self.hist_spend.append(hist[hist > 0])

    def _fixed_media(self, p, d) -> None:
        from mmx.model.posterior import national_terms, retail_terms

        bi = {b: i for i, b in enumerate(d.brands)}
        nat, ret = national_terms(p, d), retail_terms(p, d)
        for k, m in enumerate(d.national):
            if float(m.spend[self.win_t].sum()) <= 0:
                self.base[:, bi[m.brand]] += nat[:, k][:, self.eval_t, :]
        for r, m in enumerate(d.retail):
            if float(m.spend[self.win_t].sum()) <= 0:
                self.base[:, bi[m.brand], :, d.cells.index(m.cell)] += ret[:, r][:, self.eval_t]

    def weekly_support(self, j: int, mult: float) -> tuple[bool, int]:
        """(weakly supported?, number of historical weeks with spend near the planned weekly level)."""
        ch = self.channels[j]
        level = mult * ch.spend / max(len(self.win_t), 1)
        h = self.hist_spend[j]
        near = int(((h > 0.75 * level) & (h < 1.25 * level)).sum()) if level > 0 else len(h)
        return near < 4, near

    def _term(self, j: int, mult: float, grad: bool = False):
        """(D, Te) media term of channel j at a multiplier (exact closed form); optionally d term / d m."""
        beta, ec, sl = self.hp[j]
        A = np.clip(self.A_fix[j] + float(mult) * self.A_win[j], 1e-12, None)
        As, es = A ** sl[:, None], ec[:, None] ** sl[:, None]
        h = As / (As + es)
        t = beta[:, None] * h
        if not grad:
            return t
        dh = sl[:, None] * As / A * es / (As + es) ** 2
        return t, beta[:, None] * dh * self.A_win[j]

    # ------------------------------------------------------------------ evaluation
    def log_mu(self, mult: np.ndarray) -> np.ndarray:
        mu = self.base.copy()  # (D, B, Te, C)
        for j, ch in enumerate(self.channels):
            t = self._term(j, mult[j])
            if ch.kind == "national":
                mu[:, ch.b] += t[:, :, None] * self.cellw[j][:, None, :]
            else:
                mu[:, ch.b, :, ch.cell] += t
        return mu

    def revenue_cells(self, mult: np.ndarray, predictive: int | None = None) -> np.ndarray:
        """(D, B, Te, C) revenue in INR. predictive=seed adds mixture demand noise (common random numbers)."""
        mu = self.log_mu(mult)
        if predictive is None:
            ev = np.exp(mu) * (self.ref * self.factor)[:, :, None, :]
        else:
            ev = np.exp(mu + self.noise(predictive)) * self.ref[None, :, None, :]
        return ev * self.price[None] * self.live[None, :, :, None]

    def value_grad(self, mult: np.ndarray, bidx: list[int], kind: str = "profit", predictive: int | None = None,
                   channels: list[int] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Per-draw scope value (D,) and its gradient w.r.t. the multipliers of `channels` (D, len(channels)).
        kind: 'revenue' or 'profit' (revenue x channel margin). Exact: d/dm of exp(mu) is exp(mu) x d term/dm."""
        channels = list(range(self.n)) if channels is None else channels
        mu = self.base.copy()
        dterms: dict[int, np.ndarray] = {}
        for j, ch in enumerate(self.channels):
            if j in channels:
                t, dt = self._term(j, mult[j], grad=True)
                dterms[j] = dt
            else:
                t = self._term(j, mult[j])
            if ch.kind == "national":
                mu[:, ch.b] += t[:, :, None] * self.cellw[j][:, None, :]
            else:
                mu[:, ch.b, :, ch.cell] += t
        if predictive is None:
            ev = np.exp(mu) * (self.ref * self.factor)[:, :, None, :]
        else:
            ev = np.exp(mu + self.noise(predictive)) * self.ref[None, :, None, :]
        w = self.price[None] * self.live[None, :, :, None]
        if kind == "profit":
            w = w * self.margin[None, :, None, :]
        val_cells = ev * w  # (D, B, Te, C)
        val = val_cells[:, bidx].sum((1, 2, 3))
        grad = np.zeros((self.D, len(channels)))
        bset = set(bidx)
        for i, j in enumerate(channels):
            ch = self.channels[j]
            if ch.b not in bset:
                continue
            vb = val_cells[:, ch.b]  # (D, Te, C)
            if ch.kind == "national":
                grad[:, i] = np.einsum("dtc,dt,dc->d", vb, dterms[j], self.cellw[j])
            else:
                grad[:, i] = (vb[:, :, ch.cell] * dterms[j]).sum(1)
        return val, grad

    def revenue(self, mult: np.ndarray, predictive: int | None = None) -> np.ndarray:
        return self.revenue_cells(mult, predictive).sum((2, 3))  # (D, B)

    def profit(self, mult: np.ndarray) -> np.ndarray:
        """(D, B) contribution profit (revenue x channel margin)."""
        rc = self.revenue_cells(mult).sum(2)  # (D, B, C)
        return (rc * self.margin[None]).sum(2)

    def noise(self, seed: int) -> np.ndarray:
        """Posterior-predictive demand noise: (1-p) N(0, s^2) + p N(0, (kappa s)^2) per draw, brand-week, cell."""
        if seed not in self._noise:
            rng = np.random.default_rng(seed)
            shape = (self.D, self.B, len(self.eval_t), self.C)
            z = rng.standard_normal(shape)
            out = rng.random((self.D, self.B, len(self.eval_t), 1)) < self.pout[:, None, None, None]  # outlier week shared by a brand's cells
            sd = self.resid_sd[:, :, None, :] * np.where(out, KAPPA, 1.0)
            self._noise[seed] = z * sd
        return self._noise[seed]

    def spend(self, mult: np.ndarray) -> np.ndarray:
        return mult * self.spend0

    def channel_mroas(self, mult: np.ndarray, j: int, h: float = 0.02) -> np.ndarray:
        """(D,) marginal revenue per extra INR at this plan (brand-total, all cells)."""
        ch = self.channels[j]
        up = mult.copy(); up[j] += h
        return (self.revenue(up)[:, ch.b] - self.revenue(mult)[:, ch.b]) / (h * ch.spend)

    def channel_mprofit(self, mult: np.ndarray, j: int, h: float = 0.02) -> np.ndarray:
        ch = self.channels[j]
        up = mult.copy(); up[j] += h
        return (self.profit(up)[:, ch.b] - self.profit(mult)[:, ch.b]) / (h * ch.spend)

    def basis(self) -> dict:
        return {"plan_weeks": f"{self.weeks[0]} to {self.weeks[-1]} (same quarter last year, {len(self.weeks)} weeks)",
                "tail_weeks": int(self.e1 - self.w1),
                "drivers": "distribution, price, promo, festive and seasonality held at the same quarter last year",
                "spend": "multiplier x last year's quarter spend for that channel; constant cost per exposure",
                "carryover": "opening adstock from actual history; effect counted over the quarter plus the tail"}
