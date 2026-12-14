from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import Field

from mmx.contracts.base import Contract

from mmx.contracts.common import Actor, Tier


class ProposalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    APPLIED = "applied"
    EXPIRED = "expired"


class Preview(Contract):
    """Before/after preview shown to the approver."""

    rows_affected: int
    summary: str
    before: list[dict[str, Any]] = Field(default_factory=list)
    after: list[dict[str, Any]] = Field(default_factory=list)


class Proposal(Contract):
    proposal_id: str
    issue_id: str
    fix_code: str
    params: dict[str, Any]
    tier: Tier
    rationale: str
    evidence: dict[str, Any] = Field(default_factory=dict)
    preview: Preview | None = None
    proposed_by: Actor
    created_at: str
    status: ProposalStatus = ProposalStatus.PENDING
    decided_by: str | None = None
    decided_at: str | None = None
    decision_note: str | None = None


class ApprovalToken(Contract):
    """Bound to exact parameters + run + dataset version + user + expiry."""

    token: str
    proposal_id: str
    user: str
    expires_at: str
