from mmx.contracts.common import Severity, Tier
from mmx.contracts.data import FileRole
from mmx.validators import VALIDATORS, fix, make_issue


class ZeroSales:
    """A zero in an otherwise active cell. Never masked automatically (design 19.2)."""

    key = "zero_sales"
    order = 65

    def run(self, ws):
        issues = []
        for name in ws.by_role(FileRole.SALES):
            df = ws.active(name)
            if "volume_units" not in df.columns:
                continue
            for (brand, cell), g in df.groupby(["brand", "sales_channel"]):
                g = g.sort_values("week_start")
                v = g["volume_units"].astype(float).to_numpy()
                nz = (v > 0).nonzero()[0]
                if len(nz) < 20:
                    continue
                first = nz[0]
                zero_idx = [i for i in range(first, len(v)) if v[i] == 0 and "genuine_zero" not in str(g["_flags"].iloc[i])]
                if not zero_idx or len(zero_idx) > 3:
                    continue
                weeks = g["week_start"].iloc[zero_idx].tolist()
                issues.append(make_issue(
                    self.key, f"Zero-sales week: {brand} / {cell}",
                    f"{len(weeks)} isolated zero week(s) in an active cell. Log-sales models can't take zeros; decide whether it is real demand or a data gap.",
                    Severity.WARN, {"file": name, "brand": str(brand), "cell": str(cell)},
                    [
                        fix("FLAG_GENUINE_ZERO", Tier.MEANING, "Real zero demand: keep it; the model merges this cell with its nearest neighbour.", file=name, brand=str(brand), sales_channel=str(cell), weeks=weeks),
                        fix("MASK_WEEKS", Tier.MEANING, "Data gap: mask the week(s).", file=name, brand=str(brand), sales_channel=str(cell), weeks=weeks, reason="zero_gap"),
                    ],
                    {"weeks": weeks}, len(weeks),
                ))
        return issues


VALIDATORS.add(ZeroSales.key, ZeroSales())
