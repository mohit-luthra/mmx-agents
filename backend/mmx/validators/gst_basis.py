import numpy as np

from mmx.contracts.common import Severity, Tier
from mmx.contracts.data import FileRole
from mmx.validators import VALIDATORS, fix, make_issue

GST_RATES = (1.05, 1.12, 1.18, 1.28)


class GstBasis:
    key = "gst_basis"
    order = 70

    def run(self, ws):
        issues = []
        trade = ws.stacked(FileRole.TRADE)
        if trade.empty or "net_price_inr" not in trade.columns:
            return issues
        tp = trade.set_index(["week_start", "brand", "sales_channel"])["net_price_inr"]
        for name in ws.by_role(FileRole.SALES):
            df = ws.active(name)
            if not {"volume_units", "sales_value_inr"} <= set(df.columns):
                continue
            d = df[df["volume_units"] > 0].set_index(["week_start", "brand", "sales_channel"])
            implied = (d["sales_value_inr"] / d["volume_units"]).rename("implied")
            j = implied.to_frame().join(tp, how="inner")
            if j.empty:
                continue
            ratio = float(np.median(j["implied"] / j["net_price_inr"]))
            match = next((r for r in GST_RATES if abs(ratio - r) < 0.015), None)
            if match:
                issues.append(make_issue(
                    self.key, f"Sales value in {name} appears to include GST",
                    f"Implied price is {ratio:.3f}x the net price in the trade file, matching {round((match - 1) * 100)}% GST. Price and sales must be on the same basis.",
                    Severity.BLOCKER, {"file": name, "column": "sales_value_inr"},
                    [fix("HARMONISE_GST", Tier.MEANING, f"Divide sales value by {match} to express it ex-GST.", file=name, divisor=match)],
                    {"median_ratio": round(ratio, 4), "gst_factor": match}, int(len(d)),
                ))
        return issues


VALIDATORS.add(GstBasis.key, GstBasis())
