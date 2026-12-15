"""Numpy versions of the model's transforms. The PyMC graph uses the same formulas.

Adstock is normalised geometric over L+1 lags (design 19.12), applied as a lag
matrix so the same code works in numpy and pytensor. Pre-sample carryover is zero.
"""

from __future__ import annotations

import numpy as np

MAX_LAG = 8


def lag_matrix(x: np.ndarray, max_lag: int = MAX_LAG) -> np.ndarray:
    """(T,) -> (T, L+1) with column l = x shifted by l (zeros before the sample)."""
    T = len(x)
    out = np.zeros((T, max_lag + 1))
    for lag in range(max_lag + 1):
        out[lag:, lag] = x[: T - lag]
    return out


def geo_weights(lam, max_lag: int = MAX_LAG):
    """Works on scalars or arrays of draws (broadcast on the last axis = lags)."""
    lam = np.asarray(lam)[..., None]
    w = lam ** np.arange(max_lag + 1)
    return w / w.sum(axis=-1, keepdims=True)


def hill(a, ec50, slope):
    a = np.clip(a, 1e-12, None)
    return a**slope / (a**slope + ec50**slope)


def media_effect(xlag: np.ndarray, lam, ec50, slope) -> np.ndarray:
    """xlag (T, L+1); params arrays of shape (D,) -> (D, T)."""
    w = geo_weights(lam)  # (D, L+1)
    a = w @ xlag.T  # (D, T)
    return hill(a, np.asarray(ec50)[:, None], np.asarray(slope)[:, None])


def mixture_mean_factor(var, p, kappa):
    """E[exp(eps)] for eps ~ (1-p) N(0, var) + p N(0, kappa^2 var), exactly (design 9.2)."""
    return (1 - p) * np.exp(0.5 * var) + p * np.exp(0.5 * kappa**2 * var)
