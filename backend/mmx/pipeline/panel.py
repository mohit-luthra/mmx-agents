"""Model-ready panel: three fact tables at their own grain, never one wide join.

sales_cell_week      week x brand x sales_channel   (+ trade drivers)
national_media_week  week x brand x media
retail_media_week    week x brand x sales_channel x media

Rows are never dropped: `in_model` says whether a row enters the likelihood.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mmx.contracts.data import FileRole, PanelSummary, TableSummary
from mmx.data.taxonomy import CANONICAL_MEDIA, UMBRELLA_BRANDS
from mmx.data.working import WorkingSet

GRAINS = {
    "sales_cell_week": ["week_start", "brand", "sales_channel"],
    "national_media_week": ["week_start", "brand", "media"],
    "retail_media_week": ["week_start", "brand", "sales_channel", "media"],
}


def _all_rows(ws: WorkingSet, role: FileRole) -> pd.DataFrame:
    frames = [df.assign(_file=n) for n, df in ws.by_role(role).items()]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_tables(ws: WorkingSet) -> dict[str, pd.DataFrame]:
    sales = _all_rows(ws, FileRole.SALES)
    trade = ws.stacked(FileRole.TRADE)
    keep = ["week_start", "brand", "sales_channel", "volume_units", "sales_value_inr", "_flags", "_exclude"]
    s = sales[[c for c in keep if c in sales.columns]].copy()
    if not trade.empty:
        drivers = [c for c in ("price_index", "net_price_inr", "tpr_depth", "display_flag", "weighted_distribution", "oos_pct") if c in trade.columns]
        s = s.merge(trade[GRAINS["sales_cell_week"] + drivers], on=GRAINS["sales_cell_week"], how="left")
    s["in_model"] = ~s["_exclude"]
    s = s.rename(columns={"_flags": "flags"}).drop(columns="_exclude")

    nat = _all_rows(ws, FileRole.NATIONAL_MEDIA)
    n = nat[[c for c in ("week_start", "brand", "media", "spend_inr", "exposure", "exposure_unit", "_flags", "_exclude") if c in nat.columns]].copy()
    n["media_type"] = n["media"].map(CANONICAL_MEDIA).fillna("UNKNOWN")
    n["is_halo"] = n["brand"].astype(str).str.upper().isin(UMBRELLA_BRANDS) & n["_flags"].str.contains("halo", na=False)
    n["in_model"] = ~n["_exclude"]
    n = n.rename(columns={"_flags": "flags"}).drop(columns="_exclude")

    ret = _all_rows(ws, FileRole.RETAIL_MEDIA)
    if not ret.empty:
        r = ret[[c for c in ("week_start", "brand", "sales_channel", "media", "spend_inr", "impressions", "_flags", "_exclude") if c in ret.columns]].copy()
        r["in_model"] = ~r["_exclude"]
        r = r.rename(columns={"_flags": "flags"}).drop(columns="_exclude")
    else:
        r = pd.DataFrame(columns=GRAINS["retail_media_week"] + ["spend_inr", "impressions", "flags", "in_model"])
    return {"sales_cell_week": s, "national_media_week": n, "retail_media_week": r}


def summarise(ws: WorkingSet, tables: dict[str, pd.DataFrame], open_blockers: list[str]) -> PanelSummary:
    summaries = []
    for name, df in tables.items():
        inm = df[df["in_model"]] if len(df) else df
        unique = not inm.duplicated(subset=GRAINS[name]).any() if len(inm) else True
        summaries.append(TableSummary(
            name=name, grain=GRAINS[name], rows=len(df), rows_flagged_excluded=int((~df["in_model"]).sum()) if len(df) else 0,
            unique_key_ok=bool(unique), columns=[c for c in df.columns],
        ))
    # Spend reconciliation: national spend in the panel must equal the source total.
    src = ws.stacked(FileRole.NATIONAL_MEDIA)
    source_total = float(src["spend_inr"].sum()) if len(src) else 0.0
    nat = tables["national_media_week"]
    panel_total = float(nat.loc[nat["in_model"], "spend_inr"].sum()) if len(nat) else 0.0
    reconciles = abs(source_total - panel_total) <= 1e-6 * max(1.0, source_total)
    reasons = list(open_blockers)
    if not all(t.unique_key_ok for t in summaries):
        reasons.append("A fact table has duplicate keys among in-model rows.")
    if not reconciles:
        reasons.append("National spend in the panel does not reconcile with the source.")
    if "spend_inr" in tables["sales_cell_week"].columns:
        reasons.append("National spend leaked into the sales table (join error).")
    weeks = tables["sales_cell_week"].loc[tables["sales_cell_week"]["in_model"], "week_start"].nunique()
    if weeks < 52:
        reasons.append(f"Only {weeks} in-model weeks; at least 52 are needed.")
    return PanelSummary(tables=summaries, spend_reconciles=reconciles, spend_source_total=source_total,
                        spend_panel_total=panel_total, model_ready=not reasons, blocking_reasons=reasons)


def write_tables(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
