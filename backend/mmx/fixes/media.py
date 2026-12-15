import pandas as pd

from mmx.contracts.data import FileRole
from mmx.data.taxonomy import CANONICAL_MEDIA, UMBRELLA_BRANDS
from mmx.fixes import FIXES, file_or_fail, require


class AliasMedia:
    key = "ALIAS_MEDIA"
    title = "Map media name to canonical"

    def apply(self, ws, p):
        require(p, "file", "source", "target")
        df = file_or_fail(ws, p["file"])
        if p["target"] not in CANONICAL_MEDIA:
            from mmx.core.errors import AppError, ErrorCode
            raise AppError(ErrorCode.FIX_NOT_APPLICABLE, f"'{p['target']}' is not a canonical media name")
        m = df["media"].astype(str) == p["source"]
        ws.set_values(p["file"], m, "media", p["target"])
        return ws.flag(p["file"], m, f"alias:{p['source']}")

    def describe(self, p):
        return f"Rename media '{p.get('source')}' to {p.get('target')} in {p.get('file')} (original kept in orig_media)."


class RescaleSpend:
    key = "RESCALE_SPEND"
    title = "Rescale spend units"

    def apply(self, ws, p):
        require(p, "file", "brand", "factor")
        df = file_or_fail(ws, p["file"])
        m = df["brand"].astype(str) == str(p["brand"])
        ws.set_values(p["file"], m, "spend_inr", df.loc[m, "spend_inr"] * float(p["factor"]))
        return ws.flag(p["file"], m, f"rescaled_x{float(p['factor']):g}")

    def describe(self, p):
        return f"Multiply spend for brand {p.get('brand')} by {float(p.get('factor', 1)):g} (original kept in orig_spend_inr)."


class FlagChannel:
    key = "FLAG_CHANNEL"
    title = "Flag a channel"

    def apply(self, ws, p):
        require(p, "file", "brand", "media", "action")
        df = file_or_fail(ws, p["file"])
        m = (df["brand"].astype(str) == p["brand"]) & (df["media"].astype(str) == p["media"])
        return ws.flag(p["file"], m, f"channel_{p['action']}", exclude=p["action"] == "exclude")

    def describe(self, p):
        verb = {"exclude": "Exclude", "wide_prior": "Keep with a wide prior:"}.get(p.get("action"), p.get("action"))
        return f"{verb} {p.get('media')} for brand {p.get('brand')} (rows kept and flagged)."


class DisaggregateMonthly:
    key = "DISAGGREGATE_MONTHLY"
    title = "Split monthly totals into weeks"

    def apply(self, ws, p):
        require(p, "file", "brand", "media")
        df = file_or_fail(ws, p["file"])
        m = (df["brand"].astype(str) == p["brand"]) & (df["media"].astype(str) == p["media"]) & ~df["_exclude"]
        src = df[m]
        new = []
        for _, r in src.iterrows():
            month = pd.Timestamp(r["week_start"]).to_period("M")
            m0, m1 = month.start_time.normalize(), month.end_time.normalize()
            ndays = (m1 - m0).days + 1
            # every Monday-start week that overlaps the month gets its share of the month's days
            for d in pd.date_range(m0 - pd.Timedelta(days=6), m1, freq="W-MON"):
                overlap = (min(d + pd.Timedelta(days=6), m1) - max(d, m0)).days + 1
                if overlap <= 0:
                    continue
                row = r.drop(labels=["_row", "_exclude", "_flags"]).to_dict()
                row["week_start"] = d.strftime("%Y-%m-%d")
                for c in ("spend_inr", "exposure"):
                    if c in row and pd.notna(row[c]):
                        row[c] = float(row[c]) * overlap / ndays
                new.append(row)
        if new:  # weeks shared by two months receive two parts: combine them into one row per week
            nd = pd.DataFrame(new)
            num = [c for c in ("spend_inr", "exposure") if c in nd.columns]
            first = nd.drop(columns=num).groupby("week_start", as_index=False).first()
            new = first.merge(nd.groupby("week_start", as_index=False)[num].sum(min_count=1), on="week_start").to_dict("records")
        ws.flag(p["file"], m, "monthly_source", exclude=True)
        return ws.add_rows(p["file"], pd.DataFrame(new), "derived_from_monthly:day_weighted")

    def describe(self, p):
        return f"Split {p.get('media')} monthly totals for brand {p.get('brand')} across weeks in proportion to calendar days (assumption flagged; monthly rows kept)."


class ClassifyUmbrella:
    key = "CLASSIFY_UMBRELLA"
    title = "Treat umbrella spend as cross-brand halo"

    def apply(self, ws, p):
        require(p, "file")
        df = file_or_fail(ws, p["file"])
        m = df["brand"].astype(str).str.upper().isin(UMBRELLA_BRANDS)
        return ws.flag(p["file"], m, "halo")

    def describe(self, p):
        return "Keep umbrella rows as a company-level halo driver in the model (no reallocation)."


class AllocateUmbrella:
    key = "ALLOCATE_UMBRELLA"
    title = "Allocate umbrella spend to brands"

    def apply(self, ws, p):
        require(p, "file")
        df = file_or_fail(ws, p["file"])
        um = df["brand"].astype(str).str.upper().isin(UMBRELLA_BRANDS) & ~df["_exclude"]
        sales = ws.stacked(FileRole.SALES)
        rev = sales.groupby("brand")["sales_value_inr"].sum()
        share = (rev / rev.sum()).to_dict()
        new = []
        for _, r in df[um].iterrows():
            for b, s in share.items():
                row = r.drop(labels=["_row", "_exclude", "_flags"]).to_dict()
                row["brand"] = b
                row["media"] = "TV"
                row["spend_inr"] = float(r["spend_inr"]) * s
                if pd.notna(r.get("exposure")):
                    row["exposure"] = float(r["exposure"]) * s
                new.append(row)
        ws.flag(p["file"], um, "umbrella_allocated", exclude=True)
        add = pd.DataFrame(new)
        # merge into existing brand TV rows to keep one row per key
        key = ["week_start", "brand", "media"]
        cur = ws.files[p["file"]]
        act = ~cur["_exclude"]
        merged = add.groupby(key, as_index=False)[["spend_inr", "exposure"]].sum(min_count=1)
        hit = cur[act].merge(merged, on=key, how="inner", suffixes=("", "_add"))
        for _, r in hit.iterrows():
            mk = (cur["_row"] == r["_row"])
            ws.set_values(p["file"], mk, "spend_inr", r["spend_inr"] + r["spend_inr_add"])
            ws.flag(p["file"], mk, "plus_umbrella")
        rest = merged.merge(cur[act][key], on=key, how="left", indicator=True)
        rest = rest[rest["_merge"] == "left_only"].drop(columns="_merge")
        if len(rest):
            rest["exposure_unit"] = "grp"
            ws.add_rows(p["file"], rest, "allocated_umbrella")
        return int(um.sum())

    def describe(self, p):
        return "Split umbrella spend across brands by revenue share, added to each brand's TV (umbrella rows kept, flagged)."


for _f in (AliasMedia(), RescaleSpend(), FlagChannel(), DisaggregateMonthly(), ClassifyUmbrella(), AllocateUmbrella()):
    FIXES.add(_f.key, _f)
