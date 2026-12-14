"""Introspection: what plugins are installed. Shows the extension model at a glance."""

from fastapi import APIRouter

from mmx.agents import AGENTS
from mmx.core.registry import discover
from mmx.fixes import FIXES
from mmx.llm.providers import PROVIDERS
from mmx.synth.injectors import INJECTORS
from mmx.tools import TOOLS
from mmx.validators import VALIDATORS

router = APIRouter(prefix="/api/meta", tags=["meta"])


@router.get("/registries")
def registries() -> dict:
    for pkg in ("mmx.validators", "mmx.fixes", "mmx.llm.providers", "mmx.agents", "mmx.tools", "mmx.synth.injectors"):
        discover(pkg)
    return {
        "validators": list(VALIDATORS),
        "fix_codes": [{"key": k, "title": f.title} for k, f in FIXES.items()],
        "llm_providers": list(PROVIDERS),
        "agents": list(AGENTS),
        "tools": [{"name": t.name, "stage": t.stage, "tier": int(t.tier), "description": t.description} for _, t in TOOLS.items()],
        "synthetic_injectors": [{"key": k, "description": i.description} for k, i in INJECTORS.items()],
    }
