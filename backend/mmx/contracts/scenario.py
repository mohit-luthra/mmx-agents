from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import Field

from mmx.contracts.base import Contract


class ScenarioMode(str, Enum):
    REALLOCATE_BRAND = "reallocate_brand"  # within-brand, each brand's budget fixed
    PORTFOLIO = "portfolio"  # cross-brand, total fixed, brands fungible (CMO view)
    GOAL_SEEK = "goal_seek"  # minimum spend to hit a revenue target
    SIZING = "sizing"  # spend while marginal profit return > hurdle
    CUT = "cut"  # smallest loss for an X% budget cut
    WHAT_IF = "what_if"  # evaluate a plan the user typed


class ScenarioRequest(Contract):
    mode: ScenarioMode = ScenarioMode.REALLOCATE_BRAND
    brands: list[str] = Field(default_factory=list, description="Empty = all brands with spend in the plan quarter")
    lower: float = Field(0.7, ge=0.0, le=1.0, description="Per-channel lower bound, x last year's quarter spend")
    upper: float = Field(1.3, ge=1.0, le=3.0, description="Per-channel upper bound, x last year's quarter spend")
    enforce_weekly_cap: bool = True  # weekly spend <= 1.2 x historical weekly max
    allow_pot_moves: bool = False  # ATL / BTL / digital / retail budgets are separate by default
    include_weak: bool = False  # include prior-dominated and borrowed channels in optimisation
    budget_change_pct: float = Field(0.0, ge=-90, le=100, description="Portfolio: change in total budget, %")
    cut_pct: float = Field(10.0, ge=0, le=60)
    target_growth_pct: float = Field(1.0, ge=-50, le=100, description="Goal-seek: brand revenue growth vs last year's quarter")
    target_kind: Literal["expected", "probability"] = "expected"
    target_probability: float = Field(0.8, ge=0.5, le=0.99)
    hurdle: float = Field(1.0, ge=0.5, le=3.0, description="Sizing: stop where marginal profit return falls to this")
    risk: Literal["neutral", "cvar"] = "neutral"
    risk_lambda: float = Field(0.5, ge=0.0, le=5.0)
    multipliers: dict[str, float] = Field(default_factory=dict, description="What-if: channel key -> multiplier")
    starts: int = Field(4, ge=1, le=12)
    name: str | None = None


class AllocationRow(Contract):
    key: str
    brand: str
    media: str
    pot: str
    current_spend: float
    new_spend: float
    change_pct: float
    multiplier: float
    lower: float
    upper: float
    at_bound: str | None = None
    optimised: bool = True
    excluded_reason: str | None = None
    mroas_new: float | None = None
    marginal_profit_new: float | None = None
    beyond_history: bool = False
    weakly_supported: bool = False


class Check(Contract):
    name: str
    status: Literal["pass", "warn", "fail", "info"]
    detail: str


class ScenarioResult(Contract):
    scenario_id: str
    run_id: str
    model_id: str
    created_at: str
    request: ScenarioRequest
    status: Literal["optimal", "infeasible", "evaluated"]
    headline: str
    basis: dict[str, Any]
    allocation: list[AllocationRow] = Field(default_factory=list)
    totals: dict[str, Any] = Field(default_factory=dict)
    outcome: dict[str, Any] = Field(default_factory=dict)
    checks: list[Check] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    binding: list[str] = Field(default_factory=list)
    relaxations: list[str] = Field(default_factory=list)
    runtime_s: float = 0.0
    saved: bool = False
    source: str = "deterministic"
    narrative: str | None = None
