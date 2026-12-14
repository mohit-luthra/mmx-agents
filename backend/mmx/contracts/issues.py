from __future__ import annotations

from typing import Any

from pydantic import Field

from mmx.contracts.base import Contract

from mmx.contracts.common import Severity, Tier


class FixCandidate(Contract):
    fix_code: str
    params: dict[str, Any] = Field(default_factory=dict)
    tier: Tier
    rationale: str


class Issue(Contract):
    issue_id: str  # deterministic: validator + location hash
    validator: str
    title: str
    message: str
    severity: Severity
    file: str | None = None
    brand: str | None = None
    media: str | None = None
    column: str | None = None
    rows_affected: int = 0
    evidence: dict[str, Any] = Field(default_factory=dict)
    candidates: list[FixCandidate] = Field(default_factory=list)
    resolved: bool = False
