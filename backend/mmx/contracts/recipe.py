from __future__ import annotations

from typing import Any

from pydantic import Field

from mmx.contracts.base import Contract

from mmx.contracts.common import Actor, Tier


class RecipeStep(Contract):
    """One replayable transformation of the working copy. Raw files are never touched."""

    step_id: str
    fix_code: str
    params: dict[str, Any] = Field(default_factory=dict)
    tier: Tier
    issue_id: str | None = None
    applied_by: Actor
    approval_id: str | None = None
    applied_at: str
    undone: bool = False
