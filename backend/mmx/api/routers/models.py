from fastapi import APIRouter, Depends

from mmx.contracts.model import FitRequest, ModelResults, ModelVersion
from mmx.model.service import ModelService

router = APIRouter(prefix="/api/runs/{run_id}/models", tags=["models"])


def get_models() -> ModelService:
    return ModelService()


@router.get("", response_model=list[ModelVersion])
def list_models(run_id: str, svc: ModelService = Depends(get_models)):
    return svc.list(run_id)


@router.post("", response_model=ModelVersion)
def start_fit(run_id: str, req: FitRequest, svc: ModelService = Depends(get_models)):
    """Run live: starts a fit in a separate process and returns immediately (poll the version)."""
    return svc.start(run_id, req)


@router.get("/{model_id}", response_model=ModelVersion)
def get_model(run_id: str, model_id: str, svc: ModelService = Depends(get_models)):
    return svc.get(run_id, model_id)


@router.get("/{model_id}/results", response_model=ModelResults)
def results(run_id: str, model_id: str, svc: ModelService = Depends(get_models)):
    return svc.results(run_id, model_id)


@router.post("/{model_id}/activate", response_model=ModelVersion)
def activate(run_id: str, model_id: str, svc: ModelService = Depends(get_models)):
    """Load a saved model: make it the one the Results views use."""
    return svc.activate(run_id, model_id)


@router.post("/{model_id}/stop", response_model=ModelVersion)
def stop(run_id: str, model_id: str, svc: ModelService = Depends(get_models)):
    """Stop a running fit (for example one flagged as stalled). Saved models are unaffected."""
    return svc.stop(run_id, model_id)
