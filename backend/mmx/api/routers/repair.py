from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from mmx.api.deps import get_service
from mmx.contracts.approvals import Preview, Proposal
from mmx.contracts.common import Actor
from mmx.contracts.recipe import RecipeStep
from mmx.contracts.runs import RunState
from mmx.core.config import get_settings
from mmx.pipeline.service import RunService

router = APIRouter(prefix="/api/runs/{run_id}", tags=["repair"])


class OptionRequest(BaseModel):
    option: int = 0
    rationale: str | None = None


class DecisionRequest(BaseModel):
    user: str | None = None
    note: str | None = None


class PreviewRequest(BaseModel):
    fix_code: str
    params: dict[str, Any]


class ApproveResponse(BaseModel):
    proposal: Proposal
    step: RecipeStep


@router.post("/issues/{issue_id}/apply", response_model=RecipeStep)
def apply_fix(run_id: str, issue_id: str, req: OptionRequest, svc: RunService = Depends(get_service)):
    """Tier 0/1 only. Tier 2 returns APPROVAL_REQUIRED."""
    return svc.apply_mechanical(run_id, issue_id, req.option, Actor.HUMAN)


@router.post("/issues/{issue_id}/propose", response_model=Proposal)
def propose(run_id: str, issue_id: str, req: OptionRequest, svc: RunService = Depends(get_service)):
    return svc.propose(run_id, issue_id, req.option, Actor.HUMAN, req.rationale)


@router.post("/proposals/{proposal_id}/approve", response_model=ApproveResponse)
def approve(run_id: str, proposal_id: str, req: DecisionRequest, svc: RunService = Depends(get_service)):
    """Issues a token bound to the exact parameters, then applies with that token."""
    user = req.user or get_settings().default_user
    prop, tok = svc.approve(run_id, proposal_id, user, req.note)
    step = svc.apply_approved(run_id, proposal_id, tok)
    return ApproveResponse(proposal=svc.get_proposal(run_id, proposal_id), step=step)


@router.post("/proposals/{proposal_id}/reject", response_model=Proposal)
def reject(run_id: str, proposal_id: str, req: DecisionRequest, svc: RunService = Depends(get_service)):
    return svc.reject(run_id, proposal_id, req.user or get_settings().default_user, req.note)


@router.post("/recipe/{step_id}/undo", response_model=RunState)
def undo(run_id: str, step_id: str, req: DecisionRequest, svc: RunService = Depends(get_service)):
    return svc.undo(run_id, step_id, req.user or get_settings().default_user)


@router.post("/preview", response_model=Preview)
def preview(run_id: str, req: PreviewRequest, svc: RunService = Depends(get_service)):
    return svc.preview_fix(run_id, req.fix_code, req.params)
