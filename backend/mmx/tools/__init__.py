"""Typed tool registry: the only surface agents can call.

Each tool declares the stage it belongs to and its tier. The supervisor only
exposes the current stage's tools; humans call the same service functions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from mmx.contracts.common import Tier
from mmx.core.errors import AppError, ErrorCode
from mmx.core.registry import Registry


@dataclass(frozen=True)
class Tool:
    name: str
    stage: str
    tier: Tier
    description: str
    fn: Callable[..., Any]


TOOLS: Registry[Tool] = Registry("tool")


def tool(name: str, stage: str, tier: Tier, description: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        TOOLS.add(name, Tool(name, stage, tier, description, fn))
        return fn

    return deco


def call(name: str, stage: str, **kwargs: Any) -> Any:
    t = TOOLS.get(name)
    if t.stage != stage:
        raise AppError(ErrorCode.VALIDATION, f"Tool '{name}' is not available in stage '{stage}'")
    return t.fn(**kwargs)
