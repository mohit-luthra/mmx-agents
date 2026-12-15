from __future__ import annotations

import pandas as pd

from mmx.contracts.data import ColumnProfile, DatasetProfile, FileProfile, FileRole
from mmx.data.working import WorkingSet

DATE_COLS = ("week_start", "month_start", "date")


def infer_frequency(dates: pd.Series) -> str:
    d = pd.to_datetime(dates, errors="coerce").dropna().drop_duplicates().sort_values()
    if len(d) < 3:
        return "irregular"
    gap = d.diff().dt.days.dropna().median()
    if 6 <= gap <= 8:
        return "W"
    if 27 <= gap <= 32:
        return "M"
    if gap <= 1:
        return "D"
    return "irregular"


def profile_file(name: str, df: pd.DataFrame, role: FileRole) -> FileProfile:
    df = df[[c for c in df.columns if not c.startswith("_") and not c.startswith("orig_")]]
    cols = []
    for c in df.columns:
        s = df[c]
        num = pd.api.types.is_numeric_dtype(s)
        cols.append(ColumnProfile(
            name=c, dtype=str(s.dtype), non_null=int(s.notna().sum()), nulls=int(s.isna().sum()),
            n_unique=int(s.nunique()),
            min=float(s.min()) if num and s.notna().any() else None,
            max=float(s.max()) if num and s.notna().any() else None,
            mean=float(s.mean()) if num and s.notna().any() else None,
        ))
    date_col = next((c for c in DATE_COLS if c in df.columns), None)
    fp = FileProfile(filename=name, role=role, rows=len(df), columns=cols)
    if date_col:
        d = pd.to_datetime(df[date_col], errors="coerce")
        fp.date_min = str(d.min().date()) if d.notna().any() else None
        fp.date_max = str(d.max().date()) if d.notna().any() else None
        fp.inferred_frequency = infer_frequency(df[date_col])
    if "brand" in df.columns:
        fp.brands = sorted(map(str, df["brand"].dropna().unique()))
    return fp


def profile(ws: WorkingSet) -> DatasetProfile:
    files = [profile_file(n, df, ws.roles[n]) for n, df in sorted(ws.files.items())]
    sales = ws.stacked(FileRole.SALES)
    nat = ws.stacked(FileRole.NATIONAL_MEDIA)
    media_col = "media_std" if "media_std" in nat.columns else "media"
    return DatasetProfile(
        files=files,
        weeks=int(sales["week_start"].nunique()) if "week_start" in sales else None,
        brands=sorted(map(str, sales["brand"].unique())) if "brand" in sales else [],
        sales_channels=sorted(map(str, sales["sales_channel"].unique())) if "sales_channel" in sales else [],
        media=sorted(map(str, nat[media_col].dropna().unique())) if media_col in nat else [],
    )
