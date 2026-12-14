"""Planted data problems. One file per problem; each registers itself.

Add a new planted problem by adding a file here. Nothing else changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd

from mmx.core.registry import Registry
from mmx.synth.dgp import Simulation


@dataclass
class InjectionContext:
    rng: np.random.Generator
    sim: Simulation
    files: dict[str, pd.DataFrame]
    used: set[tuple[str, str]] = field(default_factory=set)  # (brand, media/cell) already targeted

    def pick_brand(self, candidates: list[str], tag: str) -> str:
        free = [b for b in candidates if (b, tag) not in self.used and (b, "*") not in self.used]
        choice = str(self.rng.choice(free or candidates))
        self.used.add((choice, tag))
        return choice


class Injector(Protocol):
    key: str
    description: str
    expected_validator: str

    def apply(self, ctx: InjectionContext) -> dict[str, Any]: ...


INJECTORS: Registry[Injector] = Registry("injector")
