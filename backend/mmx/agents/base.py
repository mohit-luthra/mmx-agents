from __future__ import annotations

import threading
import traceback
import uuid
from typing import Any

from mmx.contracts.agents import AgentEvent, AgentRun, AgentRunStatus, DiagnosticBrief, EventKind
from mmx.contracts.common import Source
from mmx.core.logging import get_logger
from mmx.core.storage import RunStore, get_store, now_iso

log = get_logger(__name__)


class AgentContext:
    """Event sink + bookkeeping for one agent run, persisted after every event."""

    def __init__(self, store: RunStore, run_id: str, agent_run: AgentRun) -> None:
        self.store, self.run_id, self.agent_run = store, run_id, agent_run

    def emit(self, kind: EventKind, message: str, source: Source = Source.DETERMINISTIC, **data: Any) -> None:
        with self.store.edit(self.run_id) as st:
            ar = next(a for a in st.agent_runs if a.agent_run_id == self.agent_run.agent_run_id)
            ev = AgentEvent(seq=len(ar.events) + 1, ts=now_iso(), kind=kind, message=message, source=source, data=data)
            ar.events.append(ev)
            self.agent_run = ar

    def update(self, **fields: Any) -> None:
        with self.store.edit(self.run_id) as st:
            ar = next(a for a in st.agent_runs if a.agent_run_id == self.agent_run.agent_run_id)
            for k, v in fields.items():
                setattr(ar, k, v)
            self.agent_run = ar


class BaseAgent:
    key = "base"
    stage = "none"

    def loop(self, ctx: AgentContext) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def start(self, run_id: str, background: bool = True, store: RunStore | None = None) -> AgentRun:
        store = store or get_store()
        ar = AgentRun(agent_run_id=f"ag_{uuid.uuid4().hex[:8]}", agent=self.key, started_at=now_iso())
        with store.edit(run_id) as st:
            if any(a.status == AgentRunStatus.RUNNING and a.agent == self.key for a in st.agent_runs):
                raise RuntimeError(f"{self.key} is already running on this run")
            st.agent_runs.append(ar)
        ctx = AgentContext(store, run_id, ar)

        def _run() -> None:
            try:
                self.loop(ctx)
            except Exception as exc:  # the agent fails safe: status + brief, never a crash
                log.error("agent %s failed: %s", self.key, traceback.format_exc())
                ctx.emit(EventKind.ESCALATE, f"Agent stopped on an unexpected error: {exc}")
                ctx.update(status=AgentRunStatus.FAILED, finished_at=now_iso(),
                           brief=DiagnosticBrief(reason=str(exc), tried=[], remaining_issues=[], options=["Continue in Manual mode with the same tools."]))

        if background:
            threading.Thread(target=_run, daemon=True, name=f"{self.key}-{ar.agent_run_id}").start()
        else:
            _run()
        return ctx.agent_run
