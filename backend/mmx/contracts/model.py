from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import Field

from mmx.contracts.base import Contract


class FitMode(str, Enum):
    QUICK = "quick"  # screening: same spec, fewer draws; never certifies ROI
    FULL = "full"  # production: certifies if the scorecard passes
    VALIDATION = "validation"  # quick fit with the last N weeks held out, scored once


class Variant(str, Enum):
    CHAMPION = "champion"  # pooled hierarchy + mixture likelihood + cross-cell correlation
    FALLBACK = "fallback"  # no cross-brand pooling, independent Gaussian errors


PRESETS: dict[str, dict[str, int]] = {
    "quick": {"chains": 2, "tune": 250, "draws": 250, "holdout_weeks": 0},
    "full": {"chains": 4, "tune": 1000, "draws": 1000, "holdout_weeks": 0},
    "validation": {"chains": 2, "tune": 250, "draws": 250, "holdout_weeks": 13},
}


class ModelSpec(Contract):
    engine: str = "pymc_hier"
    mode: FitMode = FitMode.QUICK
    variant: Variant = Variant.CHAMPION
    chains: int = 2
    tune: int = 250
    draws: int = 250
    seed: int = 1
    holdout_weeks: int = 0
    fourier_order: int = 2
    target_accept: float = 0.9
    parent_brands: dict[str, str] = Field(default_factory=dict)
    calibrations: list[dict[str, Any]] = Field(default_factory=list)  # approved lift-study priors (design 9.4a)
    change: str | None = None  # the one change vs the parent model (experiment log)
    parent_model: str | None = None
    started_by: str = "human"


class FitRequest(Contract):
    mode: FitMode = FitMode.QUICK
    variant: Variant = Variant.CHAMPION
    seed: int = 1
    fourier_order: int | None = Field(None, ge=1, le=3)  # capped at 3 (design 19.8)
    target_accept: float | None = Field(None, ge=0.8, le=0.99)
    tune: int | None = Field(None, ge=100, le=3000)
    calibration_ids: list[str] = Field(default_factory=list)
    change: str | None = None
    parent_model: str | None = None
    started_by: str = "human"
    inherit_active: bool = True  # fill unset settings (seasonality order, sampler, approved calibrations) from the active model


class ScoreRow(Contract):
    check: str
    value: str
    threshold: str
    status: Literal["pass", "warn", "fail", "info"]
    note: str = ""


class ModelVersion(Contract):
    model_id: str
    run_id: str
    spec: ModelSpec
    status: Literal["queued", "running", "completed", "failed"]
    phase: str = ""
    created_at: str
    finished_at: str | None = None
    elapsed_s: float = 0.0
    sampler_s: float | None = None
    error: str | None = None
    dataset_version: str = ""
    spec_hash: str = ""
    data_fingerprint: str = ""
    library_versions: dict[str, str] = Field(default_factory=dict)
    scorecard: list[ScoreRow] = Field(default_factory=list)
    certified: bool = False
    notes: list[str] = Field(default_factory=list)
    is_active: bool = False
    matches_current_data: bool = True
    progress: dict[str, Any] | None = None  # live sampler progress (draws done / total, divergences, last advance)
    stalled: bool = False  # alive, but no new draws for longer than the stall threshold
    stalled_for_s: int | None = None


class ModelResults(Contract):
    model_id: str
    roi: list[dict[str, Any]]
    curves: list[dict[str, Any]]
    brands: list[dict[str, Any]]
    recovery: list[dict[str, Any]] | None = None
    recovery_mode: str | None = None
