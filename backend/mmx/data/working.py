"""Working copy of a run's files.

Raw files are immutable. The working copy is rebuilt by replaying the recipe on
raw files. Rows are never deleted: exclusions are `_exclude` + `_flags`, and a
changed value keeps the original in `orig_<column>` (visible in every view).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from mmx.contracts.data import FileRole


@dataclass
class WorkingSet:
    files: dict[str, pd.DataFrame]
    roles: dict[str, FileRole]
    notes: dict[str, list[str]] = field(default_factory=dict)  # run-level annotations (e.g. acknowledged issues)

    @classmethod
    def from_raw(cls, raw: dict[str, pd.DataFrame], roles: dict[str, FileRole]) -> "WorkingSet":
        files = {}
        for name, df in raw.items():
            w = df.copy()
            w.insert(0, "_row", range(len(w)))
            w["_exclude"] = False
            w["_flags"] = ""
            files[name] = w
        return cls(files=files, roles=dict(roles))

    def copy(self) -> "WorkingSet":
        return WorkingSet({k: v.copy() for k, v in self.files.items()}, dict(self.roles), {k: list(v) for k, v in self.notes.items()})

    def by_role(self, role: FileRole) -> dict[str, pd.DataFrame]:
        return {n: df for n, df in self.files.items() if self.roles.get(n) == role}

    def active(self, name: str) -> pd.DataFrame:
        df = self.files[name]
        return df[~df["_exclude"]]

    def stacked(self, role: FileRole) -> pd.DataFrame:
        frames = [df[~df["_exclude"]].assign(_file=n) for n, df in self.by_role(role).items()]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    # --- mutation helpers used by fix codes ---
    def set_values(self, name: str, mask: pd.Series, column: str, values) -> int:
        df = self.files[name]
        orig = f"orig_{column}"
        if orig not in df.columns:
            df[orig] = df[column]
        df.loc[mask, column] = values
        return int(mask.sum())

    def flag(self, name: str, mask: pd.Series, flag: str, exclude: bool = False) -> int:
        df = self.files[name]
        df.loc[mask, "_flags"] = df.loc[mask, "_flags"].map(lambda f: f"{f};{flag}" if f else flag)
        if exclude:
            df.loc[mask, "_exclude"] = True
        return int(mask.sum())

    def add_rows(self, name: str, rows: pd.DataFrame, flag: str) -> int:
        df = self.files[name]
        rows = rows.copy()
        start = int(df["_row"].max()) + 1 if len(df) else 0
        rows["_row"] = range(start, start + len(rows))
        rows["_exclude"] = False
        rows["_flags"] = flag
        self.files[name] = pd.concat([df, rows[[c for c in df.columns if c in rows.columns]]], ignore_index=True)
        return len(rows)
