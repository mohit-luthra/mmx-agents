from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from mmx.contracts.base import Contract

from mmx.contracts.common import Source


class ChatMessage(Contract):
    role: Literal["system", "user", "assistant"]
    content: str


class LLMResult(Contract):
    ok: bool
    text: str = ""
    data: dict[str, Any] | None = None  # parsed JSON when requested
    provider: str = "none"
    model: str = ""
    source: Source = Source.DETERMINISTIC
    latency_ms: int = 0
    tokens_in: int | None = None
    tokens_out: int | None = None
    error: str | None = None


class ProviderStatus(Contract):
    name: str
    configured: bool
    model: str
    is_active: bool
    is_fallback: bool


class GatewayStatus(Contract):
    active_provider: str
    active_model: str
    fallback_provider: str
    egress: str
    replay_cache: bool
    breaker_open: bool
    consecutive_failures: int
    calls_this_session: int
    providers: list[ProviderStatus] = Field(default_factory=list)
