from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from mmx.contracts.base import Contract


class Question(Contract):
    question: str = Field(min_length=2, max_length=500)


class ToolCallRecord(Contract):
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class GateResult(Contract):
    name: str
    passed: bool
    detail: str


class InsightAnswer(Contract):
    question: str
    intent: str
    answer: str
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    gates: list[GateResult] = Field(default_factory=list)
    claim_types: list[str] = Field(default_factory=list)
    source: Literal["live", "replay", "fallback", "deterministic"] = "deterministic"
    provider: str = ""
    model: str = ""
    llm_calls: int = 0
    latency_ms: int = 0
    regenerated: bool = False
    fell_back_to_table: bool = False
    scenario: dict[str, Any] | None = None
    created_at: str = ""


class MenuParam(Contract):
    name: str
    label: str
    options: list[str]


class MenuTemplate(Contract):
    template_id: str
    label: str
    params: list[MenuParam]


class TemplateRequest(Contract):
    template_id: str
    params: dict[str, str] = Field(default_factory=dict)


class ScenarioGoal(Contract):
    goal: str = Field(min_length=3, max_length=500)


class ScenarioAgentAnswer(Contract):
    goal: str
    request: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    narrative: str
    gates: list[GateResult] = Field(default_factory=list)
    source: Literal["live", "replay", "fallback", "deterministic"] = "deterministic"
    provider: str = ""
    model: str = ""
    llm_calls: int = 0
    parse_notes: list[str] = Field(default_factory=list)
    error: str | None = None
    alternative: dict[str, Any] | None = None  # relaxed scenario run when the requested one is infeasible (clearly labelled)
    alternative_note: str | None = None


class Reconcile(Contract):
    key: str
    platform_roas: float = Field(gt=0, le=200)
