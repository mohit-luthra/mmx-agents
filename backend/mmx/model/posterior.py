"""Posterior draws -> numpy; the mean structure re-implemented exactly as in the PyMC graph."""

from __future__ import annotations

from typing import Any

import numpy as np

from mmx.model.data import ModelData
from mmx.model.math import media_effect, mixture_mean_factor

KAPPA = 3.0
_VARS = ["alpha", "trend", "fourier_brand", "fourier_cell_dev", "festive", "b_wd", "b_price", "b_tpr", "b_dip", "b_disp",
         "beta", "lam", "ec50", "slope", "cell_w", "beta_r", "lam_r", "ec50_r", "slope_r", "beta_halo", "lam_halo", "p_outlier"]


def extract(trace: Any, data: ModelData, max_draws: int = 200, seed: int = 0) -> dict[str, np.ndarray]:
    post = trace.posterior
    out: dict[str, np.ndarray] = {}
    names = list(post.data_vars)
    for v in _VARS + [n for n in names if n.startswith("chol_") and n.endswith("_stds")] + [n for n in names if n.startswith("sigma_")]:
        if v in names:
            arr = np.asarray(post[v].values)
            out[v] = arr.reshape((-1,) + arr.shape[2:])
    n = len(next(iter(out.values())))
    keep = np.sort(np.random.default_rng(seed).choice(n, size=min(max_draws, n), replace=False))
    out = {k: v[keep] for k, v in out.items()}
    # per-brand residual variance per cell: (D, B, C)
    D, C = len(keep), len(data.cells)
    var = np.zeros((D, data.B, C))
    for b, brand in enumerate(data.brands):
        if f"chol_{brand}_stds" in out:
            var[:, b, :] = out[f"chol_{brand}_stds"] ** 2
        elif f"sigma_{brand}" in out:
            var[:, b, :] = out[f"sigma_{brand}"] ** 2
    out["resid_var"] = var
    return out


def national_terms(p: dict[str, np.ndarray], d: ModelData, scale: dict[int, float] | None = None) -> np.ndarray:
    """(D, K, T, C) contribution of each national series to log volume. scale multiplies exposure of series k."""
    scale = scale or {}
    D = len(p["beta"]) if "beta" in p else 0
    out = np.zeros((D, len(d.national), d.T, len(d.cells)))
    for k, m in enumerate(d.national):
        h = media_effect(m.xlag * scale.get(k, 1.0), p["lam"][:, k], p["ec50"][:, k], p["slope"][:, k])  # (D, T)
        out[:, k] = p["beta"][:, k, None, None] * h[:, :, None] * p["cell_w"][:, k, None, :]
    return out


def retail_terms(p: dict[str, np.ndarray], d: ModelData, scale: dict[int, float] | None = None) -> np.ndarray:
    """(D, R, T): contribution of retail series r to log volume in its own cell."""
    scale = scale or {}
    D = len(p["beta_r"]) if "beta_r" in p else 0
    out = np.zeros((D, len(d.retail), d.T))
    for r, m in enumerate(d.retail):
        h = media_effect(m.xlag * scale.get(r, 1.0), p["lam_r"][:, r], p["ec50_r"][:, r], p["slope_r"][:, r])
        out[:, r] = p["beta_r"][:, r, None] * h
    return out


def base_mu(p: dict[str, np.ndarray], d: ModelData) -> np.ndarray:
    """(D, B, T, C) non-media part of log volume (relative to reference mean)."""
    four = d.fourier
    season = np.einsum("tf,dbf->dbt", four, p["fourier_brand"])[..., None] + np.einsum("tf,dbcf->dbtc", four, p["fourier_cell_dev"])
    fest = np.einsum("tf,dbf->dbt", d.festive, p["festive"])[..., None]
    c = d.controls
    ctl = (p["b_wd"][:, :, None, None] * c["log_wd"] + p["b_price"][:, :, None, None] * c["log_price"]
           + p["b_tpr"][:, :, None, None] * c["tpr"] + p["b_dip"][:, :, None, None] * c["tpr_lag"] + p["b_disp"][:, :, None, None] * c["display"])
    return p["alpha"][:, :, None, :] + p["trend"][:, :, None, :] * d.trend[None, None, :, None] + season + fest + ctl


def halo_term(p: dict[str, np.ndarray], d: ModelData) -> np.ndarray:
    if d.halo is None or "beta_halo" not in p:
        return 0.0
    h = media_effect(d.halo.xlag, p["lam_halo"], np.ones(len(p["lam_halo"])), np.full(len(p["lam_halo"]), 1.5))  # (D, T)
    return p["beta_halo"][:, :, None, None] * h[:, None, :, None]


def full_mu(p, d, nat=None, ret=None) -> np.ndarray:
    nat = national_terms(p, d) if nat is None else nat
    ret = retail_terms(p, d) if ret is None else ret
    mu = base_mu(p, d) + halo_term(p, d)
    bi = {b: i for i, b in enumerate(d.brands)}
    for k, m in enumerate(d.national):
        mu[:, bi[m.brand]] += nat[:, k]
    for r, m in enumerate(d.retail):
        mu[:, bi[m.brand], :, d.cells.index(m.cell)] += ret[:, r]
    return mu


def expected_volume(p, d, mu) -> np.ndarray:
    """(D, B, T, C) E[V] in units, exact mixture expectation per cell."""
    pout = p.get("p_outlier", np.zeros(len(mu)))
    factor = mixture_mean_factor(p["resid_var"], pout[:, None, None], KAPPA)  # (D, B, C)
    return np.exp(mu) * d.ref_mean[None, :, None, :] * factor[:, :, None, :]
