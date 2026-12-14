import pandas as pd

from mmx.contracts.common import Severity, Tier
from mmx.contracts.data import FileRole
from mmx.validators import VALIDATORS, fix, make_issue


class PreLaunch:
    key = "prelaunch"
    order = 50

    def run(self, ws):
        issues = []
        nat = ws.stacked(FileRole.NATIONAL_MEDIA)
        for name in ws.by_role(FileRole.SALES):
            df = ws.active(name)
            if "volume_units" not in df.columns:
                continue
            for brand, g in df.groupby("brand"):
                tot = g.groupby("week_start")["volume_units"].sum().sort_index()
                run = 0
                for v in tot.values:
                    if v == 0:
                        run += 1
                    else:
                        break
                if run >= 4:
                    last = tot.index[run - 1]
                    spend = 0.0
                    if not nat.empty:
                        nb = nat[(nat["brand"] == brand) & (pd.to_datetime(nat["week_start"]) <= pd.to_datetime(last))]
                        spend = float(nb["spend_inr"].sum())
                    proof = spend == 0
                    issues.append(make_issue(
                        self.key, f"Brand {brand}: zeros before launch",
                        f"Brand {brand} has zero sales in every channel for the first {run} weeks"
                        + (" and no media spend, so these weeks are pre-launch: missing, not zero." if proof else ", but media spend exists in that period."),
                        Severity.WARN, {"file": name, "brand": str(brand)},
                        [fix("MARK_PRELAUNCH", Tier.MECHANICAL if proof else Tier.MEANING,
                             "Leading zero run in every cell with zero spend: treat as missing (pre-launch).", file=name, brand=str(brand), until_week=str(last))],
                        {"zero_weeks": run, "launch_after": str(last), "spend_in_period": spend}, run * g["sales_channel"].nunique(),
                    ))
        return issues


VALIDATORS.add(PreLaunch.key, PreLaunch())
