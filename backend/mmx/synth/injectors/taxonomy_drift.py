from mmx.synth.injectors import INJECTORS, InjectionContext


class TaxonomyDrift:
    key = "taxonomy_drift"
    description = "Meta reported as 'FB' and 'Facebook' for one brand"
    expected_validator = "media_taxonomy"

    def apply(self, ctx: InjectionContext) -> dict:
        df = ctx.files["media_national.csv"]
        brands = sorted(df.loc[df["media"] == "META", "brand"].unique())
        b = ctx.pick_brand(brands, "META")
        idx = df.index[(df["brand"] == b) & (df["media"] == "META")]
        half = len(idx) // 2
        df.loc[idx[:half], "media"] = "FB"
        df.loc[idx[half:], "media"] = "Facebook"
        return {"file": "media_national.csv", "brand": b, "media": "META", "rows": int(len(idx))}


INJECTORS.add(TaxonomyDrift.key, TaxonomyDrift())
