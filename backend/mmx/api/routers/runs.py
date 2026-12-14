from typing import Literal

from fastapi import APIRouter, Depends, File, Form, UploadFile
from pydantic import BaseModel, Field

from mmx.api.deps import get_service
from mmx.contracts.runs import RunState, RunSummary
from mmx.pipeline.service import RunService

router = APIRouter(prefix="/api/runs", tags=["runs"])


class SyntheticRequest(BaseModel):
    seed: int = Field(42, ge=0, le=2**31 - 1)
    mode: Literal["matched", "stress"] = "matched"
    name: str | None = None


@router.get("", response_model=list[RunSummary])
def list_runs(svc: RunService = Depends(get_service)):
    return svc.summaries()


@router.post("/synthetic", response_model=RunState)
def create_synthetic(req: SyntheticRequest, svc: RunService = Depends(get_service)):
    return svc.create_synthetic(req.seed, req.mode, req.name)


@router.post("/upload", response_model=RunState)
async def upload(files: list[UploadFile] = File(...), name: str | None = Form(None), svc: RunService = Depends(get_service)):
    payload = [(f.filename or "file.csv", await f.read()) for f in files]
    return svc.create_from_uploads(payload, name)


@router.get("/{run_id}", response_model=RunState)
def get_run(run_id: str, svc: RunService = Depends(get_service)):
    return svc.get(run_id)


@router.post("/{run_id}/validate", response_model=RunState)
def validate(run_id: str, svc: RunService = Depends(get_service)):
    return svc.revalidate(run_id)


@router.post("/{run_id}/panel", response_model=RunState)
def build_panel(run_id: str, svc: RunService = Depends(get_service)):
    return svc.build_panel(run_id)


@router.get("/{run_id}/files/{filename}")
def file_page(run_id: str, filename: str, offset: int = 0, limit: int = 50, flagged: bool = False, svc: RunService = Depends(get_service)):
    return svc.table_page(run_id, filename, offset, min(limit, 500), flagged)


@router.get("/{run_id}/actions")
def actions(run_id: str, svc: RunService = Depends(get_service)):
    return svc.actions(run_id)


@router.get("/{run_id}/llm-audit")
def llm_audit(run_id: str, svc: RunService = Depends(get_service)):
    return svc.store.read_jsonl(run_id, "llm_audit.jsonl")


@router.get("/{run_id}/version")
def version(run_id: str, svc: RunService = Depends(get_service)):
    return {"run_id": run_id, "dataset_version": svc.dataset_version(run_id)}


@router.get("/{run_id}/evaluation")
def evaluation(run_id: str, svc: RunService = Depends(get_service)):
    return svc.evaluation(run_id)
