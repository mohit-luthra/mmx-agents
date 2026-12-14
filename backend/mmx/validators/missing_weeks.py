import pandas as pd

from mmx.contracts.common import Severity, Tier
from mmx.contracts.data import FileRole
from mmx.validators import VALIDATORS, fix, make_issue


class MissingWeeks:
    key = "missing_weeks"
    order = 40

    def run(self, ws):
        issues = []
        sales = ws.by_role(FileRole.SALES)
        if not sales:
            return issues
        allw = pd.concat([pd.to_datetime(ws.active(n)["week_start"], errors="coerce") for n in sales]).dropna()
        if allw.empty:
            return issues
        grid = pd.date_range(allw.min(), allw.max(), freq="7D")
        for name in sales:
            df = ws.files[name]  # presence counts excluded placeholder rows too
            for (brand, cell), g in df.groupby(["brand", "sales_channel"]):
                have = set(pd.to_datetime(g["week_start"]))
                gap = [d for d in grid if d not in have]
                if gap:
                    weeks = [d.strftime("%Y-%m-%d") for d in gap]
                    issues.append(make_issue(
                        self.key, f"Missing weeks: {brand} / {cell}",
                        f"{len(weeks)} week(s) absent from {name}. Sales are never imputed; the weeks are recorded as missing.",
                        Severity.WARN, {"file": name, "brand": str(brand), "cell": str(cell)},
                        [fix("MARK_MISSING_WEEKS", Tier.MECHANICAL, "Gap detected against the weekly calendar; add explicit missing-week placeholders (excluded from the model, KPI not imputed).",
                             file=name, brand=str(brand), sales_channel=str(cell), weeks=weeks)],
                        {"weeks": weeks}, len(weeks),
                    ))
        return issues


VALIDATORS.add(MissingWeeks.key, MissingWeeks())
