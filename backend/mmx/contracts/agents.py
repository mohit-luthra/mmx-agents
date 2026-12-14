from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import Field

from mmx.contracts.base import Contract

from mmx.contracts.common import Source


class EventKind(str, Enum):
    OBSERVE = "observe"
    PLAN = "plan"
    ACT = "act"
    VERIFY = "verify"
    ESCALATE = "escalate"
    LLM = "llm"
    INFO = "info"
    DONE = "done"


class AgentEvent(Contract):
    seq: int
    ts: str
    kind: EventKind
    message: str
    source: Source = Source.DETERMINISTIC
    data: dict[str, Any] = Field(default_factory=dict)


class AgentRunStatus(str, Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    ESCALATED = "escalated"
    FAILED = "failed"


class DiagnosticBrief(Contract):
    """Handed to the human when an agent stops without finishing."""

    reason: str
    tried: list[str]
    remaining_issues: list[str]
    options: list[str]


class AgentRun(Contract):
    agent_run_id: str
    agent: str
    status: AgentRunStatus = AgentRunStatus.RUNNING
    started_at: str
    finished_at: str | None = None
    iterations: int = 0
    llm_calls: int = 0
    llm_mode: str = "none"
    events: list[AgentEvent] = Field(default_factory=list)
    brief: DiagnosticBrief | None = None
