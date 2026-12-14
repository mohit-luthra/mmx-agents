import pandas as pd

from mmx.synth.injectors import INJECTORS, InjectionContext


class DuplicateRows:
    key = "duplicate_rows"
    description = "Three exact duplicate rows and one same-key row with a different value"
    expected_validator = "duplicates"

    def apply(self, ctx: InjectionContext) -> dict:
        df = ctx.files["media_national.csv"]
        pos = ctx.rng.choice(len(df), size=4, replace=False)
        exact = df.iloc[pos[:3]].copy()
        key_dup = df.iloc[[pos[3]]].copy()
        key_dup["spend_inr"] = key_dup["spend_inr"] * 1.1
        ctx.files["media_national.csv"] = pd.concat([df, exact, key_dup], ignore_index=True)
        return {"file": "media_national.csv", "exact": 3, "key_conflicts": 1}


INJECTORS.add(DuplicateRows.key, DuplicateRows())
