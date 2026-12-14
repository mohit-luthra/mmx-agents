import pandas as pd

from mmx.contracts.common import Severity
from mmx.contracts.data import FileRole
from mmx.validators import VALIDATORS, make_issue

REQUIRED = {
    FileRole.SALES: [["week_start", "brand", "sales_channel"], ["volume_units", "sales_value_inr"]],
    FileRole.NATIONAL_MEDIA: [["week_start", "brand", "media", "spend_inr"]],
    FileRole.RETAIL_MEDIA: [["week_start", "brand", "sales_channel", "media", "spend_inr"]],
    FileRole.TRADE: [["week_start", "brand", "sales_channel"]],
}


class ContractValidator:
    key = "contract"
    order = 0

    def run(self, ws):
        issues = []
        for role in (FileRole.SALES, FileRole.NATIONAL_MEDIA):
            if not ws.by_role(role):
                issues.append(make_issue(
                    self.key, f"No {role.value.replace('_', ' ')} file",
                    f"The data contract needs at least one {role.value} file.", Severity.BLOCKER, {"role": role.value},
                ))
        for name, df in ws.files.items():
            role = ws.roles[name]
            for group in REQUIRED.get(role, []):
                all_of = len(REQUIRED[role]) == 1 or group is REQUIRED[role][0]
                present = [c for c in group if c in df.columns]
                missing = [c for c in group if c not in df.columns]
                if (all_of and missing) or (not all_of and not present):
                    issues.append(make_issue(
                        self.key, f"Missing mandatory columns in {name}",
                        f"{name} ({role.value}) is missing: {', '.join(missing)}."
                        + (" Sales channel is mandatory for the hierarchical model." if "sales_channel" in missing else ""),
                        Severity.BLOCKER, {"file": name, "missing": missing},
                    ))
            if "week_start" in df.columns:
                bad = pd.to_datetime(df["week_start"], errors="coerce").isna() & df["week_start"].notna()
                if bad.any():
                    issues.append(make_issue(
                        self.key, f"Unreadable dates in {name}", f"{int(bad.sum())} week_start values could not be parsed.",
                        Severity.BLOCKER, {"file": name, "column": "week_start"}, rows_affected=int(bad.sum()),
                    ))
        return issues


VALIDATORS.add(ContractValidator.key, ContractValidator())
