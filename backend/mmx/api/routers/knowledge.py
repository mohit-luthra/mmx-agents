"""Methodology knowledge base: the same curated sections the Insights Agent cites."""

from fastapi import APIRouter

from mmx import knowledge

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])


@router.get("")
def sections() -> dict:
    return {"sections": [s.public() | {"keywords": s.keywords} for s in knowledge.sections()]}


@router.get("/search")
def search(q: str) -> dict:
    return {"query": q, "sections": [s.public() for s in knowledge.search(q)]}
