from mmx.synth.injectors import INJECTORS, InjectionContext


class MissingWeeks:
    key = "missing_weeks"
    description = "Two consecutive weeks missing from one sales file"
    expected_validator = "missing_weeks"

    def apply(self, ctx: InjectionContext) -> dict:
        b = ctx.pick_brand(["A", "B", "C", "D"], "missing")
        name = f"sales_{b}.csv"
        df = ctx.files[name]
        weeks = sorted(df["week_start"].unique())
        k = int(ctx.rng.integers(20, len(weeks) - 20))
        drop = weeks[k : k + 2]
        ctx.files[name] = df[~df["week_start"].isin(drop)].reset_index(drop=True)
        return {"file": name, "brand": b, "weeks": list(drop)}


INJECTORS.add(MissingWeeks.key, MissingWeeks())
