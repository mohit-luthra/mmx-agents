from functools import lru_cache

from mmx.pipeline.service import RunService


@lru_cache(maxsize=1)
def get_service() -> RunService:
    return RunService()
