"""Media transforms shared by the DGP and (later) the model engine.

Geometric adstock is normalised: A_t = (1-lam) * sum_{l=0..L} lam^l x_{t-l}
(design doc 19.12), so A stays on the scale of x.
"""

from __future__ import annotations

import numpy as np

ADSTOCK_MAX_LAG = 8


def geometric_weights(lam: float, max_lag: int = ADSTOCK_MAX_LAG) -> np.ndarray:
    w = lam ** np.arange(max_lag + 1)
    return w / w.sum()


def weibull_weights(shape: float, scale: float, max_lag: int = ADSTOCK_MAX_LAG) -> np.ndarray:
    lags = np.arange(max_lag + 1, dtype=float) + 1.0
    w = (shape / scale) * (lags / scale) ** (shape - 1) * np.exp(-((lags / scale) ** shape))
    return w / w.sum()


def adstock(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Causal convolution; pre-sample carryover is zero (burn-in handled by the caller)."""
    out = np.convolve(x, weights)[: len(x)]
    return out


def hill(a: np.ndarray, ec50: float, slope: float) -> np.ndarray:
    a = np.clip(a, 0.0, None)
    num = a**slope
    return num / (num + ec50**slope)
