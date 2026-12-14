from mmx.contracts.common import Severity, Tier
from mmx.contracts.data import FileRole
from mmx.data.taxonomy import UMBRELLA_BRANDS
from mmx.validators import VALIDATORS, fix, make_issue


class Umbrella:
    key = "umbrella"
    order = 75

    def run(self, ws):
        issues = []
        for name in ws.by_role(FileRole.NATIONAL_MEDIA):
            df = ws.active(name)
            m = df["brand"].astype(str).str.upper().isin(UMBRELLA_BRANDS) & ~df["_flags"].str.contains("halo", na=False)
            if m.any():
                spend = float(df.loc[m, "spend_inr"].sum())
                issues.append(make_issue(
                    self.key, "Umbrella campaign not assigned to brands",
                    f"{int(m.sum())} rows (INR {spend:,.0f}) are booked to a company-level brand. Decide how the model treats them.",
                    Severity.WARN, {"file": name, "brand": "UMBRELLA"},
                    [
                        fix("CLASSIFY_UMBRELLA", Tier.MEANING, "Model it as a cross-brand halo term (recommended; matches the model design).", file=name, action="model_as_halo"),
                        fix("ALLOCATE_UMBRELLA", Tier.MEANING, "Split spend across brands by revenue share.", file=name, method="revenue_share"),
                    ],
                    {"rows": int(m.sum()), "spend_inr": spend}, int(m.sum()),
                ))
        return issues


VALIDATORS.add(Umbrella.key, Umbrella())
