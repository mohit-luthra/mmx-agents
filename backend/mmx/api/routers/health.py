from fastapi import APIRouter

from mmx import __version__
from mmx.core.config import get_settings
from mmx.llm.gateway import get_gateway

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
def health() -> dict:
    g = get_gateway()
    return {"status": "ok", "version": __version__, "environment": get_settings().environment,
            "llm": {"provider": g.s.llm_provider, "available": g.available(), "breaker_open": g.breaker_open}}
