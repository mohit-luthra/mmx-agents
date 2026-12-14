from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import Field

from mmx.contracts.base import Contract

from mmx.contracts.agents import AgentRun
from mmx.contracts.approvals import Proposal
from mmx.contracts.common import StageStatus
from mmx.contracts.data import DatasetProfile, FileRole, PanelSummary
from mmx.contracts.issues import Issue
from mmx.contracts.recipe import RecipeStep


class RunKind(str, Enum):
    SYNTHETIC = "synthetic"
    UPLOAD = "upload"


class FileInfo(Contract):
    filename: str
    role: FileRole
    rows: int
    sha: str


class RunState(Contract):
    run_id: str
    name: str
    kind: RunKind
    created_at: str
    updated_at: str = ""
    seed: int | None = None
    synth_mode: str | None = None
    files: list[FileInfo] = Field(default_factory=list)
    profile: DatasetProfile | None = None
    issues: list[Issue] = Field(default_factory=list)
    recipe: list[RecipeStep] = Field(default_factory=list)
    proposals: list[Proposal] = Field(default_factory=list)
    agent_runs: list[AgentRun] = Field(default_factory=list)
    panel: PanelSummary | None = None
    stages: dict[str, StageStatus] = Field(
        default_factory=lambda: {
            "ingest": StageStatus.PENDING,
            "validate": StageStatus.PENDING,
            "repair": StageStatus.PENDING,
            "panel": StageStatus.PENDING,
            "model": StageStatus.PENDING,
            "results": StageStatus.PENDING,
            "scenarios": StageStatus.PENDING,
        }
    )
    meta: dict[str, Any] = Field(default_factory=dict)

    def active_recipe(self) -> list[RecipeStep]:
        return [s for s in self.recipe if not s.undone]


class RunSummary(Contract):
    run_id: str
    name: str
    kind: RunKind
    created_at: str
    seed: int | None
    open_issues: int
    pending_approvals: int
    stages: dict[str, StageStatus]
