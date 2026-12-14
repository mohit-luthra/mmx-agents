"""Fix codes: the fixed vocabulary of repairs. One file per fix (or small family).

Fixes act on the working copy only. Rows are never deleted: exclusions are
flags, changed values keep `orig_<col>`. Every fix is replayable from params.
"""

from __future__ import annotations

from typing import Any, Protocol

import pandas as pd

from mmx.contracts.approvals import Preview
from mmx.core.errors import AppError, ErrorCode
from mmx.core.registry import Registry
from mmx.data.working import WorkingSet


class FixCode(Protocol):
    key: str
    title: str

    def apply(self, ws: WorkingSet, params: dict[str, Any]) -> int: ...

    def describe(self, params: dict[str, Any]) -> str: ...


FIXES: Registry[FixCode] = Registry("fix code")


def require(params: dict[str, Any], *keys: str) -> None:
    missing = [k for k in keys if params.get(k) in (None, "")]
    if missing:
        raise AppError(ErrorCode.FIX_NOT_APPLICABLE, f"Missing parameter(s): {', '.join(missing)}")


def file_or_fail(ws: WorkingSet, name: str) -> pd.DataFrame:
    if name not in ws.files:
        raise AppError(ErrorCode.FIX_NOT_APPLICABLE, f"File '{name}' not in this run")
    return ws.files[name]


def _public(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c == "_flags" or c == "_exclude" or not c.startswith("_")]


def preview(ws: WorkingSet, fix_code: str, params: dict[str, Any], limit: int = 5) -> Preview:
    """Apply on a copy and diff by stable row id."""
    fc = FIXES.get(fix_code)
    after = ws.copy()
    n = fc.apply(after, params)
    before_rows, after_rows = [], []
    for name, adf in after.files.items():
        bdf = ws.files.get(name)
        if bdf is None:
            continue
        b = bdf.set_index("_row")
        a = adf.set_index("_row")
        new_ids = a.index.difference(b.index)
        common = a.index.intersection(b.index)
        cols = [c for c in b.columns if c in a.columns]
        ba, aa = b.loc[common, cols].astype(object), a.loc[common, cols].astype(object)
        diff = (ba != aa) & ~(ba.isna() & aa.isna())
        any_change = diff.any(axis=1).to_numpy()
        value_cols = [c for c in cols if not c.startswith("_")]
        value_change = diff[value_cols].any(axis=1).to_numpy() if value_cols else any_change
        nonzero = (ba[value_cols].apply(pd.to_numeric, errors="coerce").fillna(0).abs().sum(axis=1) > 0).to_numpy() if value_cols else any_change
        # most informative first: rows whose values changed and are non-zero, then flag-only changes
        changed = list(common[any_change & value_change & nonzero]) + list(common[any_change & ~(value_change & nonzero)])
        for i in changed[:limit]:
            before_rows.append({"file": name, "row": int(i), **b.loc[i, [c for c in _public(bdf) if c in b.columns]].to_dict()})
            after_rows.append({"file": name, "row": int(i), **a.loc[i, [c for c in _public(adf) if c in a.columns]].to_dict()})
        for i in list(new_ids)[: max(0, limit - len(changed))]:
            after_rows.append({"file": name, "row": int(i), "new": True, **a.loc[i, [c for c in _public(adf) if c in a.columns]].to_dict()})
    clean = lambda rows: [{k: (None if (isinstance(v, float) and pd.isna(v)) else v) for k, v in r.items()} for r in rows]  # noqa: E731
    return Preview(rows_affected=n, summary=fc.describe(params), before=clean(before_rows), after=clean(after_rows))
