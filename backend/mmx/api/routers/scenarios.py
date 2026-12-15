from fastapi import APIRouter
from pydantic import Field

from mmx.contracts.base import Contract
from mmx.contracts.scenario import ScenarioRequest, ScenarioResult
from mmx.scenario.service import ScenarioService

router = APIRouter(prefix="/api/runs/{run_id}/scenarios", tags=["scenarios"])


class SaveRequest(Contract):
    name: str | None = Field(None, max_length=120)
    narrative: str | None = Field(None, max_length=2000)


@router.get("/basis")
def basis(run_id: str):
    """Plan quarter, assumptions and every channel's last-year quarter spend (for the form and what-if)."""
    return ScenarioService().basis(run_id)


@router.get("/frontier")
def frontier(run_id: str, brands: str | None = None):
    """Budget frontier: expected profit and net profit after spend at total budgets from 0.2x to 1.5x (cached per model)."""
    return ScenarioService().frontier(run_id, [b for b in (brands or "").split(",") if b])


@router.post("/run", response_model=ScenarioResult)
def run(run_id: str, req: ScenarioRequest):
    """Run the optimizer / goal-seek / what-if deterministically (not saved until you save it)."""
    return ScenarioService().run(run_id, req)


@router.get("", response_model=list[ScenarioResult])
def list_saved(run_id: str):
    return ScenarioService().list(run_id)


@router.post("/{scenario_id}/save", response_model=ScenarioResult)
def save(run_id: str, scenario_id: str, req: SaveRequest):
    return ScenarioService().save(run_id, scenario_id, req.name, req.narrative)
