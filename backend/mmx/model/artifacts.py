"""Load a fitted model (posterior draws + the exact model data it was fitted on) for downstream use.

Everything after the fit (decomposition, scenario simulation, insights, exports) reads the model through
this one loader, so they all see the same draws and the same arrays. The loader refuses a model whose
data fingerprint no longer matches the current panel (design 19.18: never show stale results as current).
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mmx.core.errors import AppError, ErrorCode
from mmx.core.storage import read_text, RunStore, get_store
from mmx.model.data import ModelData, build_model_data


@dataclass
class Artifacts:
    run_id: str
    model_id: str
    mdir: Path
    spec: dict[str, Any]
    status: dict[str, Any]
    d: ModelData
    p: dict[str, np.ndarray]

    def results(self) -> dict[str, Any]:
        return json.loads((self.mdir / "results.json").read_text(encoding="utf-8"))

    def cache_json(self, name: str) -> Path:
        return self.mdir / name


_cache: dict[tuple[str, str], Artifacts] = {}
_lock = threading.Lock()


def load(run_id: str, model_id: str, store: RunStore | None = None) -> Artifacts:
    store = store or get_store()
    key = (run_id, model_id)
    with _lock:
        if key in _cache:
            return _cache[key]
    rd = store.run_dir(run_id)
    mdir = rd / "models" / model_id
    if not (mdir / "draws.npz").exists():
        raise AppError(ErrorCode.NOT_FOUND, f"Model '{model_id}' has no saved posterior draws", fix="Fit the model, or choose a completed version.")
    spec = json.loads(read_text(mdir / "spec.json"))
    status = json.loads(read_text(mdir / "status.json"))
    margins = pd.read_csv(rd / "raw" / "margins.csv") if (rd / "raw" / "margins.csv").exists() else None
    d = build_model_data(rd / "panel", margins, spec.get("parent_brands"), spec.get("fourier_order", 2))
    if status.get("data_fingerprint") and status["data_fingerprint"] != d.fingerprint():
        raise AppError(ErrorCode.CONTRACT_BLOCKED, "This model was fitted on a different version of the panel",
                       fix="Refit the model on the current panel, or restore the data the model was fitted on.")
    with np.load(mdir / "draws.npz") as z:
        p = {k: z[k] for k in z.files}
    a = Artifacts(run_id, model_id, mdir, spec, status, d, p)
    with _lock:
        _cache[key] = a
    return a


def active(run_id: str, store: RunStore | None = None) -> Artifacts:
    store = store or get_store()
    mid = store.load(run_id).meta.get("active_model")
    if not mid:
        raise AppError(ErrorCode.CONTRACT_BLOCKED, "No active model for this run", fix="Fit a model on the Model page and make it active.")
    return load(run_id, mid, store)


def forget(run_id: str) -> None:
    with _lock:
        for k in [k for k in _cache if k[0] == run_id]:
            _cache.pop(k, None)
