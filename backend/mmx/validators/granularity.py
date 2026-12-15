from mmx.contracts.common import Severity, Tier
from mmx.contracts.data import FileRole
from mmx.data.profiler import infer_frequency
from mmx.validators import VALIDATORS, fix, make_issue


class Granularity:
    key = "granularity"
    order = 45

    def run(self, ws):
        issues = []
        for role in (FileRole.NATIONAL_MEDIA, FileRole.RETAIL_MEDIA):
            for name in ws.by_role(role):
                df = ws.active(name)
                if not {"week_start", "brand", "media"} <= set(df.columns):
                    continue
                for (brand, media), g in df.groupby(["brand", "media"]):
                    freq = infer_frequency(g["week_start"])
                    if freq == "M":
                        issues.append(make_issue(
                            self.key, f"Monthly data: {brand} / {media}",
                            f"{media} for brand {brand} arrives as {len(g)} monthly totals. Splitting into weeks invents a flighting pattern, so it needs approval.",
                            Severity.WARN, {"file": name, "brand": str(brand), "media": str(media)},
                            [fix("DISAGGREGATE_MONTHLY", Tier.MEANING, "Split each month across its weeks by calendar days (flagged as an assumption).",
                                 file=name, brand=str(brand), media=str(media), method="equal_split")],
                            {"months": int(len(g))}, int(len(g)),
                        ))
        return issues


VALIDATORS.add(Granularity.key, Granularity())
