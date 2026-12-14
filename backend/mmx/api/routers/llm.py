from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

from mmx.contracts.llm import GatewayStatus, LLMResult
from mmx.core.errors import AppError, ErrorCode
from mmx.llm.gateway import get_gateway

router = APIRouter(prefix="/api/llm", tags=["llm"])


class LLMConfig(BaseModel):
    provider: Literal["none", "groq", "openai", "anthropic", "ollama"] | None = None
    model: str | None = None
    egress: Literal["off", "redacted", "stats"] | None = None


@router.get("/status", response_model=GatewayStatus)
def status():
    return get_gateway().status()


@router.post("/config", response_model=GatewayStatus)
def configure(cfg: LLMConfig):
    """Runtime switch for the session. Persistent defaults live in backend/.env."""
    try:
        get_gateway().configure(cfg.provider, cfg.model, cfg.egress)
    except ValueError as exc:
        raise AppError(ErrorCode.VALIDATION, str(exc)) from exc
    return get_gateway().status()


@router.post("/test", response_model=LLMResult)
def test():
    return get_gateway().test_connection()


@router.post("/reset-breaker", response_model=GatewayStatus)
def reset_breaker():
    get_gateway().reset_breaker()
    return get_gateway().status()
