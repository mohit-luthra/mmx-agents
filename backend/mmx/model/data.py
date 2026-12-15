"""Build model-ready arrays from the panel's three fact tables.

Grain is preserved: sales by brand x cell x week, national media by brand x media
x week, retail media by brand x cell x media x week. Nothing is joined wide.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from mmx.core.errors import AppError, ErrorCode
from mmx.core.hashing import hash_obj
from mmx.data.taxonomy import CANONICAL_MEDIA
from mmx.model.calendar import festival_pulses, fourier
from mmx.model.math import lag_matrix

CELLS = ["GT", "MT", "ECOM", "QCOM"]
REF_WEEKS = 52


@dataclass
class MediaSeries:
    key: str  # "B:TV" or "A:AMAZON_ADS@ECOM"
    brand: str
    media: str
    cell: str | None  # None = national (all cells)
    media_type: str
    exposure: np.ndarray  # (T,) scaled by mean of non-zero weeks
    spend: np.ndarray  # (T,) INR
    scale: float
    xlag: np.ndarray  # (T, L+1)
    wide_prior: bool = False
    uses_spend_proxy: bool = False


@dataclass
class ModelData:
    weeks: pd.DatetimeIndex
    brands: list[str]
    cells: list[str]
    y: np.ndarray  # (B, T, C) log volume relative to reference mean; nan where not in model
    obs: np.ndarray  # (B, T) bool: brand-week enters the joint likelihood
    partial_excluded: int  # brand-weeks dropped because one cell was masked
    ref_mean: np.ndarray  # (B, C) reference-period mean volume
    share: np.ndarray  # (B, C) s_bc, sums to 1 per brand (frozen)
    share_source: dict[str, str]
    live: np.ndarray  # (B, T) brand on sale
    controls: dict[str, np.ndarray]  # name -> (B, T, C)
    fourier: np.ndarray  # (T, 2K)
    festive: np.ndarray  # (T, F)
    festive_names: list[str]
    trend: np.ndarray  # (T,)
    national: list[MediaSeries]
    retail: list[MediaSeries]
    halo: MediaSeries | None
    net_price: np.ndarray  # (B, T, C)
    margin: np.ndarray  # (B, C)
    margin_source: str
    parent: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    spend_outside_window: float = 0.0

    @property
    def B(self) -> int:
        return len(self.brands)

    @property
    def T(self) -> int:
        return len(self.weeks)

    def fingerprint(self) -> str:
        return hash_obj({"y": np.nan_to_num(self.y).round(6).tobytes().hex()[:4096], "media": [m.key for m in self.national + self.retail],
                         "weeks": [str(self.weeks[0]), str(self.weeks[-1])]})


def _scale(x: np.ndarray) -> float:
    nz = x[x > 0]
    return float(nz.mean()) if len(nz) else 0.0


def build_model_data(panel_dir: Path, margins: pd.DataFrame | None, parent: dict[str, str] | None = None,
                     fourier_order: int = 2) -> ModelData:
    try:
        sales = pd.read_csv(panel_dir / "sales_cell_week.csv")
        nat = pd.read_csv(panel_dir / "national_media_week.csv")
        ret = pd.read_csv(panel_dir / "retail_media_week.csv")
    except FileNotFoundError as exc:
        raise AppError(ErrorCode.CONTRACT_BLOCKED, "Model-ready panel not found", fix="Build the panel on the Model-ready panel page first.") from exc

    notes: list[str] = []
    sales["week_start"] = pd.to_datetime(sales["week_start"])
    weeks = pd.DatetimeIndex(sorted(sales["week_start"].unique()))
    brands = sorted(map(str, sales["brand"].unique()))
    B, T, C = len(brands), len(weeks), len(CELLS)
    wi = {w: i for i, w in enumerate(weeks)}
    bi = {b: i for i, b in enumerate(brands)}
    ci = {c: i for i, c in enumerate(CELLS)}

    vol = np.full((B, T, C), np.nan)
    inm = np.zeros((B, T, C), bool)
    price_idx = np.ones((B, T, C)); wd = np.full((B, T, C), np.nan); tpr = np.zeros((B, T, C))
    disp = np.zeros((B, T, C)); netp = np.full((B, T, C), np.nan)
    for r in sales.itertuples(index=False):
        if str(r.sales_channel) not in ci:
            continue
        b, t, c = bi[str(r.brand)], wi[r.week_start], ci[str(r.sales_channel)]
        v = getattr(r, "volume_units", np.nan)
        flags = str(getattr(r, "flags", "") or "")
        if bool(r.in_model) and pd.notna(v) and v > 0 and "genuine_zero" not in flags:
            vol[b, t, c], inm[b, t, c] = float(v), True
        for arr, col in ((price_idx, "price_index"), (wd, "weighted_distribution"), (tpr, "tpr_depth"), (disp, "display_flag"), (netp, "net_price_inr")):
            val = getattr(r, col, np.nan)
            if pd.notna(val):
                arr[b, t, c] = float(val)

    live = np.isfinite(vol).any(axis=2) | (np.nan_to_num(wd) > 0).any(axis=2)
    obs = inm.all(axis=2)
    partial = int((inm.any(axis=2) & ~obs).sum())
    if partial:
        notes.append(f"{partial} brand-week(s) had a masked cell (stockout, genuine zero or gap) and are excluded from the joint likelihood.")

    # reference-period means and channel shares (frozen; design 9.2 / 19.1)
    ref_mean = np.ones((B, C)); share = np.zeros((B, C)); share_source = {}
    mature = []
    for b in range(B):
        idx = np.where(obs[b])[0]
        ref = idx[:REF_WEEKS]
        if len(ref):
            ref_mean[b] = np.nanmean(vol[b, ref], axis=0)
        if len(idx) >= REF_WEEKS:
            s = ref_mean[b] / ref_mean[b].sum(); share[b] = s; share_source[brands[b]] = "measured (first 52 weeks)"; mature.append(b)
    for b in range(B):
        if share[b].sum() == 0:
            par = (parent or {}).get(brands[b])
            src = share[bi[par]] if par in bi and share[bi[par]].sum() > 0 else (share[mature].mean(axis=0) if mature else np.full(C, 1 / C))
            share[b] = src / src.sum()
            share_source[brands[b]] = f"prior-derived from {par}" if par in bi else "prior-derived (mature-brand average)"
            notes.append(f"Brand {brands[b]} has fewer than {REF_WEEKS} weeks: channel weights are prior-derived, not measured.")

    y = np.where(np.isfinite(vol), np.log(np.where(np.isfinite(vol), vol, 1.0)) - np.log(ref_mean)[:, None, :], np.nan)

    # controls (centred; missing filled neutrally, only used where observed)
    wd_mean = np.nanmean(np.where(wd > 0, wd, np.nan), axis=1, keepdims=True)
    log_wd = np.where(wd > 0, np.log(np.where(wd > 0, wd, 1.0) / np.where(np.isfinite(wd_mean), wd_mean, 1.0)), 0.0)
    tpr_lag = np.concatenate([np.zeros((B, 1, C)), tpr[:, :-1, :]], axis=1)
    controls = {"log_wd": log_wd, "log_price": np.log(np.clip(price_idx, 0.2, 5.0)), "tpr": tpr, "tpr_lag": tpr_lag, "display": disp}
    netp = np.where(np.isfinite(netp), netp, np.nanmean(netp, axis=1, keepdims=True))

    # national media
    nat["week_start"] = pd.to_datetime(nat["week_start"])
    nat = nat[nat["in_model"].astype(bool)]
    flags = nat["flags"].fillna("").astype(str)
    national: list[MediaSeries] = []
    halo = None
    outside = nat[~nat["week_start"].isin(wi)]
    if len(outside) and float(outside["spend_inr"].sum()) > 0:
        notes.append(f"INR {float(outside['spend_inr'].sum()):,.0f} of national spend falls outside the modelling window "
                     f"({outside['week_start'].min().date()} to {outside['week_start'].max().date()}) and is excluded from ROAS.")
    outside_spend = float(outside["spend_inr"].sum()) if len(outside) else 0.0
    for (brand, media), g in nat.groupby(["brand", "media"]):
        brand, media = str(brand), str(media)
        sp = np.zeros(T); ex = np.zeros(T)
        for r in g.itertuples(index=False):
            if r.week_start in wi:
                t = wi[r.week_start]
                sp[t] += float(r.spend_inr or 0)
                e = r.exposure if pd.notna(r.exposure) and float(r.exposure) > 0 else np.nan
                ex[t] += float(e) if pd.notna(e) else 0.0
        proxy = ex.sum() == 0
        x = sp if proxy else ex
        sc = _scale(x)
        gflags = " ".join(flags[g.index])
        if brand.upper() in {"UMBRELLA", "ALL", "CORPORATE", "MASTERBRAND"}:
            if "halo" in gflags and sc > 0:
                halo = MediaSeries("HALO", brand, media, None, "ATL", x / sc, sp, sc, lag_matrix(x / sc), uses_spend_proxy=proxy)
            continue
        if brand not in bi or sc == 0:
            continue
        national.append(MediaSeries(f"{brand}:{media}", brand, media, None, CANONICAL_MEDIA.get(media, "OTHER"), x / sc, sp, sc,
                                    lag_matrix(x / sc), wide_prior="channel_wide_prior" in gflags, uses_spend_proxy=proxy))
        if proxy:
            notes.append(f"{brand}:{media} has no exposure data; spend is used as the exposure proxy.")

    # retail media (own cell)
    retail: list[MediaSeries] = []
    if len(ret):
        ret["week_start"] = pd.to_datetime(ret["week_start"])
        ret = ret[ret["in_model"].astype(bool)]
        for (brand, cell, media), g in ret.groupby(["brand", "sales_channel", "media"]):
            brand, cell, media = str(brand), str(cell), str(media)
            if brand not in bi or cell not in ci:
                continue
            sp = np.zeros(T); ex = np.zeros(T)
            for r in g.itertuples(index=False):
                if r.week_start in wi:
                    sp[wi[r.week_start]] += float(r.spend_inr or 0)
                    ex[wi[r.week_start]] += float(r.impressions or 0)
            x = ex if ex.sum() > 0 else sp
            sc = _scale(x)
            if sc > 0:
                retail.append(MediaSeries(f"{brand}:{media}@{cell}", brand, media, cell, "RETAIL", x / sc, sp, sc, lag_matrix(x / sc)))

    # margins (brand x cell), brand-level fallback
    margin = np.full((B, C), np.nan); msrc = "channel contribution margins"
    if margins is not None and len(margins):
        for r in margins.itertuples(index=False):
            if str(r.brand) in bi and str(r.sales_channel) in ci:
                margin[bi[str(r.brand)], ci[str(r.sales_channel)]] = float(r.contribution_margin)
    if np.isnan(margin).any():
        margin = np.where(np.isnan(margin), 0.35, margin)
        msrc = "default 35% where missing (flagged)"
        notes.append("Some contribution margins were missing; 35% used and flagged.")

    fest = festival_pulses(weeks)
    return ModelData(
        weeks=weeks, brands=brands, cells=CELLS, y=y, obs=obs, partial_excluded=partial, ref_mean=ref_mean, share=share,
        share_source=share_source, live=live, controls=controls, fourier=fourier(weeks, fourier_order),
        festive=np.column_stack(list(fest.values())), festive_names=list(fest), trend=(np.arange(T) - T / 2) / 52.0,
        national=national, retail=retail, halo=halo, net_price=netp, margin=margin, margin_source=msrc, parent=dict(parent or {}), notes=notes, spend_outside_window=outside_spend,
    )
