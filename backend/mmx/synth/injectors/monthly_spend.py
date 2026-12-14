import pandas as pd

from mmx.synth.injectors import INJECTORS, InjectionContext


class MonthlySpend:
    key = "monthly_spend"
    description = "One brand x media delivered as monthly totals instead of weekly"
    expected_validator = "granularity"

    def apply(self, ctx: InjectionContext) -> dict:
        df = ctx.files["media_national.csv"]
        cands = df[(df["media"] == "SEARCH") & (df["brand"] != "UMBRELLA")]["brand"].unique().tolist()
        b = ctx.pick_brand(sorted(cands), "SEARCH")
        m = (df["brand"] == b) & (df["media"] == "SEARCH")
        sub = df[m].copy()
        sub["month"] = pd.to_datetime(sub["week_start"]).dt.to_period("M").dt.to_timestamp()
        monthly = sub.groupby("month", as_index=False).agg(spend_inr=("spend_inr", "sum"), exposure=("exposure", "sum"))
        monthly["week_start"] = monthly["month"].dt.strftime("%Y-%m-%d")
        monthly["brand"] = b
        monthly["media"] = "SEARCH"
        monthly["exposure_unit"] = sub["exposure_unit"].iloc[0]
        monthly = monthly[df.columns]
        ctx.files["media_national.csv"] = pd.concat([df[~m], monthly], ignore_index=True)
        return {"file": "media_national.csv", "brand": b, "media": "SEARCH", "months": int(len(monthly))}


INJECTORS.add(MonthlySpend.key, MonthlySpend())
