from fastapi import APIRouter

from mmx.agents.insights_agent import InsightsAgent
from mmx.agents.scenario_agent import ScenarioAgent
from mmx.contracts.insights import InsightAnswer, Question, Reconcile, ScenarioAgentAnswer, ScenarioGoal, TemplateRequest
from mmx.model.exports import ExportService

router = APIRouter(prefix="/api/runs/{run_id}", tags=["insights"])
_ins = InsightsAgent()


@router.post("/insights/ask", response_model=InsightAnswer)
def ask(run_id: str, q: Question):
    """Free-text question: route -> read-only tools -> compose -> numeric grounding + claim-type gates."""
    return _ins.ask(run_id, q.question)


@router.get("/insights/menu")
def menu(run_id: str):
    """Question menu (works with the LLM off): fixed templates over the same tools."""
    return _ins.menu(run_id)


@router.post("/insights/template", response_model=InsightAnswer)
def template(run_id: str, req: TemplateRequest):
    return _ins.run_template(run_id, req.template_id, req.params)


@router.get("/insights/history")
def history(run_id: str):
    return _ins.history(run_id)


@router.post("/insights/reconcile")
def reconcile(run_id: str, req: Reconcile):
    """Platform-reported ROAS vs MMM incremental ROAS, with the reasons they differ."""
    return ExportService().reconcile(run_id, req.key, req.platform_roas)


@router.post("/scenario-agent", response_model=ScenarioAgentAnswer)
def scenario_agent(run_id: str, g: ScenarioGoal):
    """Plain-language goal -> typed request -> deterministic optimizer -> grounded narrative."""
    return ScenarioAgent().answer(run_id, g.goal)
