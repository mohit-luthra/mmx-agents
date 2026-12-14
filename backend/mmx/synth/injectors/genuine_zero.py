from mmx.synth.injectors import INJECTORS, InjectionContext


class GenuineZero:
    key = "genuine_zero"
    description = "A genuine zero-sales week in an active Quick Commerce cell"
    expected_validator = "zero_sales"

    def apply(self, ctx: InjectionContext) -> dict:
        b = ctx.pick_brand(["A", "C", "D"], "zero")
        name = f"sales_{b}.csv"
        df = ctx.files[name]
        rows = df.index[df["sales_channel"] == "QCOM"]
        i = rows[int(ctx.rng.integers(40, len(rows) - 40))]
        df.loc[i, ["volume_units", "sales_value_inr"]] = 0
        return {"file": name, "brand": b, "sales_channel": "QCOM", "week": str(df.loc[i, "week_start"])}


INJECTORS.add(GenuineZero.key, GenuineZero())
