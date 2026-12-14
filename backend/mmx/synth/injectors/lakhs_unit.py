from mmx.synth.injectors import INJECTORS, InjectionContext


class LakhsUnit:
    key = "lakhs_unit"
    description = "One brand's national spend reported in INR lakhs, header unchanged"
    expected_validator = "spend_unit_scale"

    def apply(self, ctx: InjectionContext) -> dict:
        df = ctx.files["media_national.csv"]
        brands = sorted(b for b in df["brand"].unique() if b != "UMBRELLA")
        b = ctx.pick_brand(brands, "*")
        mask = df["brand"] == b
        df.loc[mask, "spend_inr"] = (df.loc[mask, "spend_inr"] / 1e5).round(4)
        return {"file": "media_national.csv", "brand": b, "factor": 1e5, "rows": int(mask.sum())}


INJECTORS.add(LakhsUnit.key, LakhsUnit())
