from fastapi import APIRouter, Depends

from mmx.agents import AGENTS
from mmx.api.deps import get_service
from mmx.contracts.agents import AgentRun
from mmx.core.errors import AppError, ErrorCode
from mmx.core.registry import discover
from mmx.pipeline.service import RunService

router = APIRouter(prefix="/api/runs/{run_id}/agents", tags=["agents"])
discover("mmx.agents")


@router.post("/{agent}/start", response_model=AgentRun)
def start(run_id: str, agent: str, svc: RunService = Depends(get_service)):
    svc.get(run_id)  # 404 if missing
    if agent not in AGENTS:
        raise AppError(ErrorCode.NOT_FOUND, f"Unknown agent '{agent}'", detail={"known": list(AGENTS)})
    try:
        return AGENTS.get(agent).start(run_id, background=True)
    except RuntimeError as exc:
        raise AppError(ErrorCode.RUN_LOCKED, str(exc), fix="Wait for the current agent run to finish.") from exc


@router.get("", response_model=list[AgentRun])
def list_agent_runs(run_id: str, svc: RunService = Depends(get_service)):
    return svc.get(run_id).agent_runs
