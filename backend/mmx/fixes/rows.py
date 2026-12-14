import pandas as pd

from mmx.fixes import FIXES, file_or_fail, require


class FlagDuplicates:
    key = "FLAG_DUPLICATES"
    title = "Flag exact duplicates"

    def apply(self, ws, p):
        require(p, "file", "rows")
        df = file_or_fail(ws, p["file"])
        return ws.flag(p["file"], df["_row"].isin(p["rows"]), "duplicate", exclude=True)

    def describe(self, p):
        return f"Flag and exclude {len(p.get('rows', []))} exact duplicate row(s) in {p.get('file')}; originals kept."


class ReconcileKeyDuplicates:
    key = "RECONCILE_KEY_DUPLICATES"
    title = "Reconcile same-key rows"

    def apply(self, ws, p):
        require(p, "file", "key", "strategy")
        df = file_or_fail(ws, p["file"])
        key = list(p["key"])
        act = df[~df["_exclude"]]
        dup = act[act.duplicated(subset=key, keep=False)]
        n = 0
        for _, g in dup.groupby(key):
            first, rest = g.iloc[0], g.iloc[1:]
            if p["strategy"] == "sum":
                for c in ("spend_inr", "exposure", "impressions", "volume_units", "sales_value_inr"):
                    if c in g.columns:
                        ws.set_values(p["file"], df["_row"] == first["_row"], c, g[c].sum(min_count=1))
            n += ws.flag(p["file"], df["_row"].isin(rest["_row"]), f"key_duplicate_{p['strategy']}", exclude=True)
        return n

    def describe(self, p):
        how = "keep the first row per key" if p.get("strategy") == "keep_first" else "sum values into the first row per key"
        return f"In {p.get('file')}, {how}; other rows flagged and excluded."


class MaskWeeks:
    key = "MASK_WEEKS"
    title = "Mask weeks from the model"

    def apply(self, ws, p):
        require(p, "file", "brand", "sales_channel", "weeks")
        df = file_or_fail(ws, p["file"])
        m = (df["brand"].astype(str) == p["brand"]) & (df["sales_channel"].astype(str) == p["sales_channel"]) & df["week_start"].isin(p["weeks"])
        return ws.flag(p["file"], m, f"masked:{p.get('reason', 'manual')}", exclude=True)

    def describe(self, p):
        return f"Mask {len(p.get('weeks', []))} week(s) for {p.get('brand')} / {p.get('sales_channel')} ({p.get('reason', 'manual')}); rows kept and flagged."


class FlagGenuineZero:
    key = "FLAG_GENUINE_ZERO"
    title = "Mark zero as genuine demand"

    def apply(self, ws, p):
        require(p, "file", "brand", "sales_channel", "weeks")
        df = file_or_fail(ws, p["file"])
        m = (df["brand"].astype(str) == p["brand"]) & (df["sales_channel"].astype(str) == p["sales_channel"]) & df["week_start"].isin(p["weeks"])
        ws.notes.setdefault("merge_cells", []).append(f"{p['brand']}:{p['sales_channel']}")
        return ws.flag(p["file"], m, "genuine_zero")

    def describe(self, p):
        return f"Keep the zero(s) as real demand for {p.get('brand')} / {p.get('sales_channel')}; the model will merge this cell with its nearest neighbour."


class MarkPrelaunch:
    key = "MARK_PRELAUNCH"
    title = "Treat pre-launch zeros as missing"

    def apply(self, ws, p):
        require(p, "file", "brand", "until_week")
        df = file_or_fail(ws, p["file"])
        m = (df["brand"].astype(str) == p["brand"]) & (pd.to_datetime(df["week_start"]) <= pd.to_datetime(p["until_week"]))
        return ws.flag(p["file"], m, "pre_launch", exclude=True)

    def describe(self, p):
        return f"Treat brand {p.get('brand')} rows up to {p.get('until_week')} as pre-launch (missing, not zero); rows kept and flagged."


class MarkMissingWeeks:
    key = "MARK_MISSING_WEEKS"
    title = "Record missing weeks"

    def apply(self, ws, p):
        require(p, "file", "brand", "sales_channel", "weeks")
        file_or_fail(ws, p["file"])
        rows = pd.DataFrame({"week_start": p["weeks"], "brand": p["brand"], "sales_channel": p["sales_channel"]})
        n = ws.add_rows(p["file"], rows, "missing_week")
        df = ws.files[p["file"]]
        df.loc[df["_flags"] == "missing_week", "_exclude"] = True
        return n

    def describe(self, p):
        return f"Add {len(p.get('weeks', []))} explicit missing-week placeholder(s) for {p.get('brand')} / {p.get('sales_channel')} (excluded; sales not imputed)."


class HarmoniseGst:
    key = "HARMONISE_GST"
    title = "Express sales ex-GST"

    def apply(self, ws, p):
        require(p, "file", "divisor")
        df = file_or_fail(ws, p["file"])
        m = df["sales_value_inr"].notna()
        ws.set_values(p["file"], m, "sales_value_inr", df.loc[m, "sales_value_inr"] / float(p["divisor"]))
        return ws.flag(p["file"], m, "ex_gst")

    def describe(self, p):
        return f"Divide sales value in {p.get('file')} by {p.get('divisor')} to remove GST (original kept in orig_sales_value_inr)."


class MaskRows:
    key = "MASK_ROWS"
    title = "Exclude specific rows"

    def apply(self, ws, p):
        require(p, "file", "rows")
        df = file_or_fail(ws, p["file"])
        return ws.flag(p["file"], df["_row"].isin(p["rows"]), f"masked:{p.get('reason', 'manual')}", exclude=True)

    def describe(self, p):
        return f"Exclude {len(p.get('rows', []))} row(s) in {p.get('file')} (kept, flagged)."


class Acknowledge:
    key = "ACKNOWLEDGE"
    title = "Acknowledge as a known limitation"

    def apply(self, ws, p):
        require(p, "issue_id")
        ws.notes.setdefault("acknowledged", []).append(p["issue_id"])
        return 0

    def describe(self, p):
        return "Record this as a known limitation in the model card; data unchanged."


for _f in (FlagDuplicates(), ReconcileKeyDuplicates(), MaskWeeks(), FlagGenuineZero(), MarkPrelaunch(), MarkMissingWeeks(), HarmoniseGst(), MaskRows(), Acknowledge()):
    FIXES.add(_f.key, _f)
