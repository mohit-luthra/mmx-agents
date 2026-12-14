"""Generic plugin registry.

A feature is added by dropping a new module into a plugin package; the module
registers itself with a decorator. `discover()` imports every module in the
package, so no existing file has to change.
"""

from __future__ import annotations

import importlib
import pkgutil
from typing import Callable, Generic, Iterator, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, T] = {}

    def register(self, key: str) -> Callable[[T], T]:
        def deco(obj: T) -> T:
            if key in self._items:
                raise ValueError(f"{self.kind} '{key}' is already registered")
            self._items[key] = obj
            return obj

        return deco

    def add(self, key: str, obj: T) -> None:
        self.register(key)(obj)

    def get(self, key: str) -> T:
        try:
            return self._items[key]
        except KeyError as exc:
            raise KeyError(f"Unknown {self.kind} '{key}'. Known: {sorted(self._items)}") from exc

    def __contains__(self, key: object) -> bool:
        return key in self._items

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._items))

    def items(self) -> list[tuple[str, T]]:
        return sorted(self._items.items())

    def __len__(self) -> int:
        return len(self._items)


def discover(package_name: str) -> list[str]:
    """Import every module in `package_name` (non-recursive) so plugins register."""
    package = importlib.import_module(package_name)
    loaded = []
    for mod in pkgutil.iter_modules(package.__path__):
        if mod.name.startswith("_"):
            continue
        importlib.import_module(f"{package_name}.{mod.name}")
        loaded.append(mod.name)
    return loaded
