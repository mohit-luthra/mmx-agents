from fastapi import APIRouter
from pydantic import Field

from mmx.contracts.base import Contract
from mmx.model.calibration import CalibrationProposal, CalibrationService, LiftStudy

router = APIRouter(prefix="/api/runs/{run_id}/calibrations", tags=["calibration"])


class Decision(Contract):
    approve: bool
    user: str = Field("analyst", max_length=60)
    param_hash: str


@router.get("", response_model=list[CalibrationProposal])
def list_calibrations(run_id: str):
    return CalibrationService().list(run_id)


@router.post("/check", response_model=CalibrationProposal)
def check(run_id: str, study: LiftStudy):
    """Calibration protocol: estimand check, overlap check, prior from the study's own interval."""
    return CalibrationService().check(run_id, study)


@router.post("/{proposal_id}/decide", response_model=CalibrationProposal)
def decide(run_id: str, proposal_id: str, d: Decision):
    """Tier 2: approve or reject the exact prior (bound to its parameter hash)."""
    return CalibrationService().decide(run_id, proposal_id, d.approve, d.user, d.param_hash)
