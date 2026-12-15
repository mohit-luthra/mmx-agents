"""Model engines (plugins). The champion is the hierarchical PyMC engine; a Meridian adapter could be added here later."""

from __future__ import annotations

from typing import Any, Protocol

from mmx.core.registry import Registry
from mmx.model.data import ModelData


class Engine(Protocol):
    key: str

    def fit(self, data: ModelData, spec: dict[str, Any], progress: Any = None) -> Any:
        """Return an xarray DataTree with a /posterior group (and sample_stats). `progress`, if given, is called with
        {"draws_done", "draws_total", "divergences", "tuning"} while sampling; it must never raise."""


ENGINES: Registry[Engine] = Registry("model engine")
