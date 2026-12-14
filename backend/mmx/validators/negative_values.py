from mmx.contracts.common import Severity, Tier
from mmx.validators import VALIDATORS, fix, make_issue

COLS = ("spend_inr", "volume_units", "sales_value_inr", "exposure", "impressions")


class NegativeValues:
    key = "negative_values"
    order = 90

    def run(self, ws):
        issues = []
        for name, _ in ws.files.items():
            df = ws.active(name)
            for c in COLS:
                if c in df.columns:
                    m = df[c] < 0
                    if m.any():
                        rows = df.loc[m, "_row"].astype(int).tolist()
                        issues.append(make_issue(
                            self.key, f"Negative {c} in {name}", f"{len(rows)} negative value(s) in {c}.", Severity.WARN,
                            {"file": name, "column": c},
                            [fix("MASK_ROWS", Tier.MEANING, "Exclude these rows (kept, flagged).", file=name, rows=rows, reason=f"negative_{c}")],
                            {"rows": rows[:20]}, len(rows),
                        ))
        return issues


VALIDATORS.add(NegativeValues.key, NegativeValues())
