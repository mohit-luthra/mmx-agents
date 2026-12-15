"""Hierarchical Bayesian MMM in PyMC, sampled with nutpie (design doc 9.2).

log V_bct (relative to reference mean) =
    alpha_bc + trend_bc t + Fourier_b + festive_b
  + b_wd log WD + b_price log PriceIdx + b_tpr TPR + b_dip TPR_{t-1} + b_disp Display
  + sum_k beta_k w_kc Hill(Adstock(e_k))          national media, brand level, pooled across brands by media type
  + beta_r Hill(Adstock(r))                       retail media, own cell only
  + beta_halo_b Hill(Adstock(umbrella))           cross-brand halo
  + eps,  eps_b.t ~ (1-p) MVN(0, S_b) + p MVN(0, kappa^2 S_b)   [champion]
          eps_bct ~ N(0, sigma_bc)                               [fallback]

Cell multipliers w_kc = exp(eta_kc) / sum_c s_bc exp(eta_kc), so the sales-weighted mean is 1.
A child brand (launch) borrows beta/adstock/saturation from its parent brand.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pymc as pm
import pytensor.tensor as pt

from mmx.model.data import ModelData
from mmx.model.engines import ENGINES

KAPPA = 3.0


def index_maps(d: ModelData) -> dict[str, Any]:
    bi = {b: i for i, b in enumerate(d.brands)}
    K = len(d.national)
    types = sorted({m.media for m in d.national})
    ti = {t: i for i, t in enumerate(types)}
    k_by_key = {m.key: k for k, m in enumerate(d.national)}
    src = np.arange(K)
    child = np.zeros(K, bool)
    for k, m in enumerate(d.national):
        par = d.parent.get(m.brand)
        if par and f"{par}:{m.media}" in k_by_key:
            src[k] = k_by_key[f"{par}:{m.media}"]
            child[k] = True
    return {
        "bi": bi, "K": K, "types": types,
        "k_brand": np.array([bi[m.brand] for m in d.national], int),
        "k_type": np.array([ti[m.media] for m in d.national], int),
        "src": src, "child": child,
        "wide": np.array([2.0 if m.wide_prior else 1.0 for m in d.national]),
        "r_brand": np.array([bi[m.brand] for m in d.retail], int),
        "r_cell": np.array([d.cells.index(m.cell) for m in d.retail], int),
    }


def _geo_weights_pt(lam, L):
    w = lam[:, None] ** pt.arange(L + 1)[None, :]
    return w / w.sum(axis=1, keepdims=True)


def _hill_pt(a, ec50, slope):
    a = pt.clip(a, 1e-9, np.inf)
    return a ** slope[:, None] / (a ** slope[:, None] + ec50[:, None] ** slope[:, None])


def build(d: ModelData, spec: dict[str, Any]) -> pm.Model:
    pooled = spec.get("pooling", True)
    likelihood = spec.get("likelihood", "mixture_mvn")
    ix = index_maps(d)
    B, T, C, K = d.B, d.T, len(d.cells), ix["K"]
    L = d.national[0].xlag.shape[1] - 1 if d.national else 8
    F2 = d.fourier.shape[1]
    coords = {"brand": d.brands, "cell": d.cells, "media_k": [m.key for m in d.national], "type": ix["types"],
              "retail_k": [m.key for m in d.retail], "fourier": list(range(F2)), "festival": d.festive_names}
    with pm.Model(coords=coords) as model:
        # ---------- base ----------
        alpha = pm.Normal("alpha", 0.0, 0.5, dims=("brand", "cell"))
        trend = pm.Normal("trend", 0.0, 0.1, dims=("brand", "cell"))
        g_brand = pm.Normal("fourier_brand", 0.0, 0.2, dims=("brand", "fourier"))
        g_cell = pm.Normal("fourier_cell_dev", 0.0, 0.05, dims=("brand", "cell", "fourier"))
        fest = pm.Normal("festive", 0.0, 0.15, dims=("brand", "festival"))
        b_wd = pm.Normal("b_wd", 0.5, 0.5, dims="brand")
        b_price = pm.Normal("b_price", -1.0, 0.75, dims="brand")
        b_tpr = pm.Normal("b_tpr", 1.0, 1.0, dims="brand")
        b_dip = pm.Normal("b_dip", -0.3, 0.5, dims="brand")
        b_disp = pm.Normal("b_disp", 0.05, 0.1, dims="brand")

        four = pt.as_tensor(d.fourier)  # (T, F2)
        season = pt.einsum("tf,bf->bt", four, g_brand)[:, :, None] + pt.einsum("tf,bcf->btc", four, g_cell)
        festive = pt.einsum("tf,bf->bt", pt.as_tensor(d.festive), fest)[:, :, None]
        ctr = d.controls
        base = (alpha[:, None, :] + trend[:, None, :] * pt.as_tensor(d.trend)[None, :, None] + season + festive
                + b_wd[:, None, None] * ctr["log_wd"] + b_price[:, None, None] * ctr["log_price"]
                + b_tpr[:, None, None] * ctr["tpr"] + b_dip[:, None, None] * ctr["tpr_lag"] + b_disp[:, None, None] * ctr["display"])

        mu = base
        # ---------- national media ----------
        if K:
            z = pm.Normal("beta_z", 0.0, 1.0, dims="media_k")
            if pooled:
                mu_t = pm.Normal("beta_type_mu", np.log(0.05), 1.0, dims="type")
                tau_t = pm.HalfNormal("beta_type_tau", 0.5, dims="type")
                log_b_pool = mu_t[ix["k_type"]] + tau_t[ix["k_type"]] * ix["wide"] * z
                tau_child = tau_t[ix["k_type"]]
            else:
                log_b_pool = np.log(0.05) + 1.0 * ix["wide"] * z
                tau_child = pt.ones(K) * 0.5
            child_idx = np.where(ix["child"])[0]
            log_b = log_b_pool
            if len(child_idx):
                log_b = pt.set_subtensor(log_b[child_idx], log_b_pool[ix["src"][child_idx]] + tau_child[child_idx] * z[child_idx])
            beta = pm.Deterministic("beta", pt.exp(log_b), dims="media_k")
            lam = pm.Beta("lam_raw", 2.0, 2.0, dims="media_k")[ix["src"]]
            ec50 = pm.LogNormal("ec50_raw", 0.0, 0.4, dims="media_k")[ix["src"]]
            slope = pm.LogNormal("slope_raw", np.log(1.5), 0.25, dims="media_k")[ix["src"]]
            pm.Deterministic("lam", lam, dims="media_k")
            pm.Deterministic("ec50", ec50, dims="media_k")
            pm.Deterministic("slope", slope, dims="media_k")

            sig_eta = pm.HalfNormal("eta_sigma", 0.15)
            eta = pm.Normal("eta", 0.0, 1.0, dims=("media_k", "cell")) * sig_eta * (~ix["child"])[:, None]
            share_k = pt.as_tensor(d.share[ix["k_brand"]])  # (K, C)
            w = pt.exp(eta) / (share_k * pt.exp(eta)).sum(axis=1, keepdims=True)
            pm.Deterministic("cell_w", w, dims=("media_k", "cell"))

            X = pt.as_tensor(np.stack([m.xlag for m in d.national]))  # (K, T, L+1)
            A = pt.einsum("ktl,kl->kt", X, _geo_weights_pt(lam, L))
            H = _hill_pt(A, ec50, slope)  # (K, T)
            contrib = beta[:, None, None] * H[:, :, None] * w[:, None, :]  # (K, T, C)
            onehot = np.zeros((B, K)); onehot[ix["k_brand"], np.arange(K)] = 1.0
            mu = mu + pt.einsum("bk,ktc->btc", pt.as_tensor(onehot), contrib)

        # ---------- retail media ----------
        if d.retail:
            R = len(d.retail)
            beta_r = pm.HalfNormal("beta_r", 0.1, dims="retail_k")
            lam_r = pm.Beta("lam_r", 2.0, 2.0, dims="retail_k")
            ec_r = pm.LogNormal("ec50_r", 0.0, 0.4, dims="retail_k")
            sl_r = pm.LogNormal("slope_r", np.log(1.5), 0.25, dims="retail_k")
            Xr = pt.as_tensor(np.stack([m.xlag for m in d.retail]))
            Hr = _hill_pt(pt.einsum("ktl,kl->kt", Xr, _geo_weights_pt(lam_r, L)), ec_r, sl_r)
            oh = np.zeros((R, B, C)); oh[np.arange(R), ix["r_brand"], ix["r_cell"]] = 1.0
            mu = mu + pt.einsum("kt,kbc->btc", beta_r[:, None] * Hr, pt.as_tensor(oh))

        # ---------- halo ----------
        if d.halo is not None:
            b_halo = pm.HalfNormal("beta_halo", 0.03, dims="brand")
            lam_h = pm.Beta("lam_halo", 2.0, 2.0)
            Hh = _hill_pt(pt.dot(pt.as_tensor(d.halo.xlag), _geo_weights_pt(lam_h[None], L)[0])[None, :], pt.ones(1), pt.ones(1) * 1.5)[0]
            mu = mu + b_halo[:, None, None] * Hh[None, :, None]

        pm.Deterministic("mu", mu, dims=("brand", None, "cell")) if spec.get("store_mu") else None

        # ---------- calibration (design 9.4a): approved lift-study priors as a likelihood on implied ROAS ----------
        # implied ROAS = sum_{t in window, c} E[V] (1 - exp(-term)) x net price / spend; E[V] uses exp(mu) x reference mean
        # (the mixture mean factor, ~1.00x, is omitted inside the graph and stated in the model card)
        keys_n = {m.key: k for k, m in enumerate(d.national)}
        keys_r = {m.key: r for r, m in enumerate(d.retail)}
        for i, cal in enumerate(spec.get("calibrations") or []):
            key = cal["key"]
            if key in keys_n:
                k = keys_n[key]; series = d.national[k]; b = ix["k_brand"][k]
                term = contrib[k]  # (T, C)
                ev = pt.exp(mu[b]) * d.ref_mean[b][None, :]
                cells_rev = ev * (1.0 - pt.exp(-term)) * d.net_price[b]
            elif key in keys_r:
                r = keys_r[key]; series = d.retail[r]; b = ix["r_brand"][r]; c = ix["r_cell"][r]
                term = beta_r[r] * Hr[r]  # (T,)
                ev = pt.exp(mu[b][:, c]) * d.ref_mean[b, c]
                cells_rev = (ev * (1.0 - pt.exp(-term)) * d.net_price[b][:, c])[:, None]
            else:
                continue
            wk = np.zeros(T, bool)
            if cal.get("week_indices"):
                wk[np.array(cal["week_indices"], int)] = True
            else:
                wk[:] = True
            wk &= d.live[b]
            spend = float(series.spend[wk].sum())
            if spend <= 0:
                continue
            roas = cells_rev[np.where(wk)[0]].sum() / spend
            pm.Normal(f"calib_{i}", mu=pt.log(roas + 1e-9), sigma=float(cal["log_roas_sd"]), observed=float(cal["log_roas_mu"]))

        # ---------- likelihood ----------
        p_out = pm.Beta("p_outlier", 1.0, 19.0) if likelihood == "mixture_mvn" else None
        for b, brand in enumerate(d.brands):
            idx = np.where(d.obs[b])[0]
            if len(idx) == 0:
                continue
            yb = d.y[b, idx, :]
            mub = mu[b][idx]
            if likelihood == "mixture_mvn":
                chol, _, _ = pm.LKJCholeskyCov(f"chol_{brand}", n=C, eta=4.0, sd_dist=pm.HalfNormal.dist(0.1), compute_corr=True)
                comp = [pm.MvNormal.dist(mu=mub, chol=chol), pm.MvNormal.dist(mu=mub, chol=KAPPA * chol)]
                pm.Mixture(f"y_{brand}", w=pt.stack([1.0 - p_out, p_out]), comp_dists=comp, observed=yb)
            else:
                sig = pm.HalfNormal(f"sigma_{brand}", 0.1, shape=C)
                pm.Normal(f"y_{brand}", mu=mub, sigma=sig[None, :], observed=yb)
    return model


def _progress_adapter(progress: Any):
    """Turn nutpie's per-chain progress objects into one summary dict. Runs on nutpie's background thread:
    it reads attributes defensively and swallows every error, so progress reporting can never affect sampling."""

    def cb(chains: Any) -> None:
        try:
            chains = list(chains)
            progress({"draws_done": sum(int(getattr(c, "finished_draws", 0) or 0) for c in chains),
                      "draws_total": sum(int(getattr(c, "total_draws", 0) or 0) for c in chains),
                      "divergences": sum(int(getattr(c, "divergences", 0) or 0) for c in chains),
                      "tuning": any(bool(getattr(c, "tuning", False)) for c in chains)})
        except Exception:
            pass

    return cb


class PymcHierarchical:
    key = "pymc_hier"

    def fit(self, data: ModelData, spec: dict[str, Any], progress: Any = None):
        model = build(data, spec)
        kw = dict(draws=int(spec.get("draws", 300)), tune=int(spec.get("tune", 300)), chains=int(spec.get("chains", 2)))
        try:
            import inspect

            import nutpie  # fast Rust NUTS, compiled through numba: no C compiler needed

            compiled = nutpie.compile_pymc_model(model)
            extra: dict[str, Any] = {}
            if progress is not None and "progress_callback" in inspect.signature(nutpie.sample).parameters:
                extra = {"progress_callback": _progress_adapter(progress), "progress_rate": 3000}
            return nutpie.sample(compiled, seed=int(spec.get("seed", 1)), progress_bar=False,
                                 target_accept=float(spec.get("target_accept", 0.9)), **kw, **extra)
        except ImportError:
            # same model, PyMC's own NUTS: slower, but keeps the pipeline working if nutpie is unavailable
            with model:
                return pm.sample(random_seed=int(spec.get("seed", 1)), target_accept=float(spec.get("target_accept", 0.9)),
                                 progressbar=False, cores=1, **kw)


ENGINES.add(PymcHierarchical.key, PymcHierarchical())
