from mmx.synth.injectors import INJECTORS, InjectionContext


class Stockout:
    key = "stockout"
    description = "Two-week stockout in one cell: sales collapse while media stays on"
    expected_validator = "stockout"

    def apply(self, ctx: InjectionContext) -> dict:
        b = ctx.pick_brand(["A", "B", "C", "D"], "stockout")
        cell = str(ctx.rng.choice(["GT", "MT", "ECOM"]))
        name = f"sales_{b}.csv"
        df = ctx.files[name]
        weeks = sorted(df["week_start"].unique())
        k = int(ctx.rng.integers(30, len(weeks) - 30))
        hit = weeks[k : k + 2]
        m = (df["sales_channel"] == cell) & df["week_start"].isin(hit)
        df.loc[m, "volume_units"] = (df.loc[m, "volume_units"] * 0.15).round()
        df.loc[m, "sales_value_inr"] = (df.loc[m, "sales_value_inr"] * 0.15).round(2)
        tr = ctx.files["trade.csv"]
        tm = (tr["brand"] == b) & (tr["sales_channel"] == cell) & tr["week_start"].isin(hit)
        tr.loc[tm, "oos_pct"] = 0.62
        return {"file": name, "brand": b, "sales_channel": cell, "weeks": list(hit)}


INJECTORS.add(Stockout.key, Stockout())
