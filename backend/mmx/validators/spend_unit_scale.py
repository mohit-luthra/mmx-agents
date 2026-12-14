import math

import numpy as np

from mmx.contracts.common import Severity, Tier
from mmx.contracts.data import FileRole
from mmx.data.taxonomy import UMBRELLA_BRANDS
from mmx.validators import VALIDATORS, fix, make_issue


class SpendUnitScale:
    """Implied cost per exposure unit vs other brands buying the same media.

    A whole brand off by a clean power of ten is strong evidence of a unit error,
    but evidence is not proof: auto-fix (Tier 1) only if the header names the unit.
    """

    key = "spend_unit_scale"
    order = 30

    def run(self, ws):
        issues = []
        for name in ws.by_role(FileRole.NATIONAL_MEDIA):
            df = ws.active(name)
            if not {"brand", "media", "spend_inr", "exposure"} <= set(df.columns):
                continue
            d = df[~df["brand"].isin(UMBRELLA_BRANDS) & (df["exposure"] > 0) & (df["spend_inr"] > 0)]
            if d.empty:
                continue
            cpm = d.assign(c=d["spend_inr"] / d["exposure"]).groupby(["brand", "media"])["c"].median()
            for brand in cpm.index.get_level_values(0).unique():
                ks = []
                for media in cpm.loc[brand].index:
                    others = cpm.drop(brand, level=0, errors="ignore")
                    others = others[others.index.get_level_values(1) == media]
                    if others.empty:
                        continue
                    ks.append(math.log10(cpm.loc[(brand, media)] / float(np.median(others))))
                if not ks:
                    continue
                k = round(float(np.median(ks)))
                consistent = all(abs(x - k) < 0.35 for x in ks)
                if abs(k) >= 2 and consistent:
                    factor = 10.0 ** (-k)
                    header_names_unit = any(w in name.lower() or w in " ".join(df.columns) for w in ("lakh", "lac", "crore"))
                    tier = Tier.MECHANICAL if header_names_unit else Tier.MEANING
                    unit = "lakhs" if k == -5 else ("crores" if k == -7 else f"1e{-k}")
                    rows = int((df["brand"] == brand).sum())
                    issues.append(make_issue(
                        self.key, f"Spend for brand {brand} looks like it is in {unit}",
                        f"Cost per exposure for brand {brand} is 10^{k} times other brands across {len(ks)} media. "
                        + ("The header confirms the unit." if header_names_unit else "Strong evidence, but nothing in the file confirms the unit, so this needs approval."),
                        Severity.BLOCKER, {"file": name, "brand": str(brand), "column": "spend_inr"},
                        [fix("RESCALE_SPEND", tier, f"Multiply brand {brand} spend by {factor:g} to convert {unit} to INR.", file=name, brand=str(brand), factor=factor)],
                        {"log10_ratio_by_media": [round(x, 2) for x in ks], "factor": factor, "corroborated": header_names_unit},
                        rows,
                    ))
        return issues


VALIDATORS.add(SpendUnitScale.key, SpendUnitScale())
