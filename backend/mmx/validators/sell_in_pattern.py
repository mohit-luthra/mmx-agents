import numpy as np
import pandas as pd

from mmx.contracts.common import Severity, Tier
from mmx.contracts.data import FileRole
from mmx.validators import VALIDATORS, fix, make_issue


class SellInPattern:
    key = "sell_in_pattern"
    order = 85

    def run(self, ws):
        issues = []
        for name in ws.by_role(FileRole.SALES):
            df = ws.active(name)
            if "volume_units" not in df.columns:
                continue
            for brand, g in df[df["sales_channel"] == "GT"].groupby("brand"):
                g = g.sort_values("week_start")
                d = pd.to_datetime(g["week_start"]).reset_index(drop=True)
                v = g["volume_units"].astype(float).reset_index(drop=True)
                if (v > 0).sum() < 52:
                    continue
                qend = ((d + pd.Timedelta(days=7)).dt.quarter != d.dt.quarter).to_numpy()
                med = v.rolling(9, center=True, min_periods=4).median().to_numpy()
                ratios = (v.to_numpy() / np.where(med > 0, med, np.nan))[qend]
                spike = float(np.nanmean(ratios)) if len(ratios) else 1.0
                if spike > 1.12:
                    issues.append(make_issue(
                        self.key, f"GT looks like distributor sell-in: brand {brand}",
                        f"Quarter-end GT weeks run {spike:.2f}x the local median: a sign of sell-in (distributor stocking), not consumer demand. Timing of media effects in GT is less reliable.",
                        Severity.INFO, {"file": name, "brand": str(brand), "cell": "GT"},
                        [fix("ACKNOWLEDGE", Tier.MECHANICAL, "Record as a known limitation in the model card.", issue_kind="sell_in", brand=str(brand))],
                        {"quarter_end_ratio": round(spike, 3)}, int(qend.sum()),
                    ))
        return issues


VALIDATORS.add(SellInPattern.key, SellInPattern())
