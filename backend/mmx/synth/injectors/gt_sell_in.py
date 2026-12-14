import numpy as np
import pandas as pd

from mmx.synth.injectors import INJECTORS, InjectionContext


class GtSellIn:
    key = "gt_sell_in"
    description = "GT sales are distributor sell-in: one-week lag plus quarter-end stuffing"
    expected_validator = "sell_in_pattern"

    def apply(self, ctx: InjectionContext) -> dict:
        b = ctx.pick_brand(["B", "C"], "sellin")
        name = f"sales_{b}.csv"
        df = ctx.files[name]
        m = df["sales_channel"] == "GT"
        sub = df[m].sort_values("week_start")
        vol = sub["volume_units"].to_numpy(dtype=float)
        lagged = np.concatenate([[vol[0]], vol[:-1]])
        dates = pd.to_datetime(sub["week_start"])
        qend = ((dates + pd.Timedelta(days=7)).dt.quarter != dates.dt.quarter).to_numpy()
        after = np.concatenate([[False], qend[:-1]])
        lagged = lagged * np.where(qend, 1.25, 1.0) * np.where(after, 0.8, 1.0)
        ratio = np.divide(lagged, vol, out=np.ones_like(vol), where=vol > 0)
        df.loc[sub.index, "volume_units"] = np.round(lagged)
        df.loc[sub.index, "sales_value_inr"] = (sub["sales_value_inr"].to_numpy() * ratio).round(2)
        return {"file": name, "brand": b, "sales_channel": "GT", "quarter_ends": int(qend.sum())}


INJECTORS.add(GtSellIn.key, GtSellIn())
