"""Indian festival calendar used as event pulses (date-based: festivals move every year)."""

from __future__ import annotations

import numpy as np
import pandas as pd

FESTIVALS: dict[str, list[str]] = {
    "diwali": ["2022-10-24", "2023-11-12", "2024-11-01", "2025-10-20", "2026-11-08"],
    "holi": ["2023-03-08", "2024-03-25", "2025-03-14", "2026-03-04"],
}
# pulse shape around the festival week: T-2 .. T+1
_SHAPE = ((-2, 0.5), (-1, 1.0), (0, 1.0), (1, 0.4))


def festival_pulses(weeks: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    out = {}
    for name, dates in FESTIVALS.items():
        pulse = np.zeros(len(weeks))
        for d in pd.to_datetime(dates):
            if d < weeks.min() - pd.Timedelta(days=21) or d > weeks.max() + pd.Timedelta(days=21):
                continue
            k = int(np.argmin(np.abs((weeks - d).days)))
            for off, val in _SHAPE:
                if 0 <= k + off < len(weeks):
                    pulse[k + off] = max(pulse[k + off], val)
        out[name] = pulse
    return out


def fourier(weeks: pd.DatetimeIndex, order: int) -> np.ndarray:
    woy = weeks.isocalendar().week.to_numpy().astype(float)
    cols = []
    for k in range(1, order + 1):
        cols += [np.sin(2 * np.pi * k * woy / 52.18), np.cos(2 * np.pi * k * woy / 52.18)]
    return np.column_stack(cols) if cols else np.zeros((len(weeks), 0))
