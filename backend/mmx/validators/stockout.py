import pandas as pd

from mmx.contracts.common import Severity, Tier
from mmx.contracts.data import FileRole
from mmx.validators import VALIDATORS, fix, make_issue


class Stockout:
    """Sales collapse while media is on, corroborated by OOS or a 2+ week run."""

    key = "stockout"
    order = 60

    def run(self, ws):
        issues = []
        trade = ws.stacked(FileRole.TRADE)
        for name in ws.by_role(FileRole.SALES):
            df = ws.active(name)
            if "volume_units" not in df.columns:
                continue
            for (brand, cell), g in df.groupby(["brand", "sales_channel"]):
                g = g.sort_values("week_start")
                v = g["volume_units"].astype(float).reset_index(drop=True)
                if (v > 0).sum() < 20:
                    continue
                ref = v.where(v > 0).rolling(9, center=True, min_periods=4).median()
                low = (v < 0.3 * ref) & (v > 0)
                if not low.any():
                    continue
                weeks = g["week_start"].reset_index(drop=True)[low].tolist()
                oos = 0.0
                if not trade.empty and "oos_pct" in trade.columns:
                    t = trade[(trade["brand"] == brand) & (trade["sales_channel"] == cell) & trade["week_start"].isin(weeks)]
                    oos = float(t["oos_pct"].max()) if len(t) else 0.0
                consecutive = any((pd.to_datetime(weeks[i + 1]) - pd.to_datetime(weeks[i])).days == 7 for i in range(len(weeks) - 1))
                if oos < 0.3 and not consecutive:
                    continue
                issues.append(make_issue(
                    self.key, f"Likely stockout: {brand} / {cell}",
                    f"Sales fell over 70% below the local median for {len(weeks)} week(s)"
                    + (f" with out-of-stock at {oos:.0%}" if oos >= 0.3 else "") + ". Media effects can't show while the shelf is empty.",
                    Severity.WARN, {"file": name, "brand": str(brand), "cell": str(cell), "weeks": weeks},
                    [fix("MASK_WEEKS", Tier.MEANING, "Mask these weeks from the model (rows kept, flagged).", file=name, brand=str(brand), sales_channel=str(cell), weeks=weeks, reason="stockout")],
                    {"weeks": weeks, "max_oos": oos}, len(weeks),
                ))
        return issues


VALIDATORS.add(Stockout.key, Stockout())
