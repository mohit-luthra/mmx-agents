from mmx.synth.injectors import INJECTORS, InjectionContext


class GstInclusive:
    key = "gst_inclusive"
    description = "One brand's sales value reported including 18% GST"
    expected_validator = "gst_basis"

    def apply(self, ctx: InjectionContext) -> dict:
        b = ctx.pick_brand(["A", "B", "C", "D"], "gst")
        name = f"sales_{b}.csv"
        ctx.files[name]["sales_value_inr"] = (ctx.files[name]["sales_value_inr"] * 1.18).round(2)
        return {"file": name, "brand": b, "factor": 1.18}


INJECTORS.add(GstInclusive.key, GstInclusive())
