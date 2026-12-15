"""Derived model outputs, computed once and cached next to the model (decomposition, ROI draws).

Models fitted before these outputs existed get them on first request, from the saved draws.
"""

from __future__ import annotations

import json
import threading
from typing import Any

import numpy as np

from mmx.core.storage import atomic_write_text
from mmx.model.artifacts import Artifacts

_lock = threading.Lock()


def _jsonable(o: Any) -> Any:
    from mmx.model.jobs import _jsonable as j

    return j(o)


def decomposition(a: Artifacts) -> dict[str, Any]:
    f = a.mdir / "decomposition.json"
    with _lock:
        if not f.exists():
            from mmx.model.shapley import decompose

            summ, arrays = decompose(a.p, a.d)
            np.savez_compressed(a.mdir / "decomposition_draws.npz", **arrays)
            atomic_write_text(f, json.dumps(summ, default=_jsonable))
    return json.loads(f.read_text(encoding="utf-8"))


def decomposition_draws(a: Artifacts) -> dict[str, np.ndarray]:
    decomposition(a)
    with np.load(a.mdir / "decomposition_draws.npz") as z:
        return {k: z[k] for k in z.files}


def roi_draws(a: Artifacts) -> dict[str, np.ndarray]:
    f = a.mdir / "roi_draws.npz"
    with _lock:
        if not f.exists():
            from mmx.model.roi import compute

            keep: dict[str, np.ndarray] = {}
            compute(a.p, a.d, keep)
            np.savez_compressed(f, **keep)
    with np.load(f) as z:
        return {k: z[k] for k in z.files}
