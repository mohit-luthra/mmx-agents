"""Validators: deterministic checks that produce Issues with candidate fixes.

One file per validator. Add a check by adding a file; nothing else changes.
Validators only read the working set; they never modify data.
"""

from __future__ import annotations

from typing import Any, Protocol

from mmx.contracts.common import Severity, Tier
from mmx.contracts.issues import FixCandidate, Issue
from mmx.core.hashing import hash_obj
from mmx.core.registry import Registry
from mmx.data.working import WorkingSet


class Validator(Protocol):
    key: str
    order: int  # lower runs first; the contract check is 0

    def run(self, ws: WorkingSet) -> list[Issue]: ...


VALIDATORS: Registry[Validator] = Registry("validator")


def make_issue(
    validator: str,
    title: str,
    message: str,
    severity: Severity,
    location: dict[str, Any],
    candidates: list[FixCandidate] | None = None,
    evidence: dict[str, Any] | None = None,
    rows_affected: int = 0,
) -> Issue:
    return Issue(
        issue_id=f"{validator}:{hash_obj(location)}",
        validator=validator,
        title=title,
        message=message,
        severity=severity,
        file=location.get("file"),
        brand=location.get("brand"),
        media=location.get("media"),
        column=location.get("column"),
        rows_affected=rows_affected,
        evidence=evidence or {},
        candidates=candidates or [],
    )


def fix(code: str, tier: Tier, rationale: str, **params: Any) -> FixCandidate:
    return FixCandidate(fix_code=code, params=params, tier=tier, rationale=rationale)
