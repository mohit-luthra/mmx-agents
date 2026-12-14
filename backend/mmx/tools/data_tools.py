from mmx.contracts.common import Actor, Tier
from mmx.pipeline.service import RunService
from mmx.tools import tool

_svc = RunService()


@tool("validate_dataset", "data", Tier.READ_ONLY, "Re-run every validator on the working copy.")
def validate_dataset(run_id: str):
    return _svc.revalidate(run_id)


@tool("apply_mechanical_fix", "data", Tier.MECHANICAL, "Apply a Tier 1 fix that has deterministic proof.")
def apply_mechanical_fix(run_id: str, issue_id: str, option: int):
    return _svc.apply_mechanical(run_id, issue_id, option, Actor.AGENT)


@tool("propose_fix", "data", Tier.MEANING, "Propose a Tier 2 fix for human approval (never applies it).")
def propose_fix(run_id: str, issue_id: str, option: int, rationale: str | None = None):
    return _svc.propose(run_id, issue_id, option, Actor.AGENT, rationale)


@tool("build_panel", "data", Tier.READ_ONLY, "Build the three fact tables and check model readiness.")
def build_panel(run_id: str):
    return _svc.build_panel(run_id)
