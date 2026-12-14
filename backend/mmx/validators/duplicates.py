from mmx.contracts.common import Severity, Tier
from mmx.validators import VALIDATORS, fix, make_issue

KEYS = {
    "sales": ["week_start", "brand", "sales_channel"],
    "national_media": ["week_start", "brand", "media"],
    "retail_media": ["week_start", "brand", "sales_channel", "media"],
    "trade": ["week_start", "brand", "sales_channel"],
}


class Duplicates:
    key = "duplicates"
    order = 20

    def run(self, ws):
        issues = []
        for name, df in ws.files.items():
            act = ws.active(name)
            data_cols = [c for c in act.columns if not c.startswith("_") and not c.startswith("orig_")]
            if act.empty:
                continue
            exact = act.duplicated(subset=data_cols, keep="first")
            if exact.any():
                rows = act.loc[exact, "_row"].astype(int).tolist()
                issues.append(make_issue(
                    self.key, f"Exact duplicate rows in {name}", f"{len(rows)} rows are exact copies of earlier rows.",
                    Severity.WARN, {"file": name, "kind": "exact"},
                    [fix("FLAG_DUPLICATES", Tier.MECHANICAL, "Rows are identical in every column; flag and exclude the copies (originals kept).", file=name, rows=rows)],
                    {"rows": rows[:20]}, len(rows),
                ))
            key = KEYS.get(ws.roles[name].value)
            if key and set(key) <= set(act.columns):
                dedup = act[~exact]
                conflict = dedup.duplicated(subset=key, keep=False)
                if conflict.any():
                    groups = dedup[conflict].groupby(key).size()
                    rows = dedup.loc[conflict, "_row"].astype(int).tolist()
                    issues.append(make_issue(
                        self.key, f"Conflicting rows for the same key in {name}",
                        f"{len(groups)} key(s) have more than one row with different values. They may be legitimate campaign-level rows.",
                        Severity.WARN, {"file": name, "kind": "key"},
                        [
                            fix("RECONCILE_KEY_DUPLICATES", Tier.MEANING, "Keep the first row per key; flag the rest.", file=name, key=key, strategy="keep_first"),
                            fix("RECONCILE_KEY_DUPLICATES", Tier.MEANING, "Sum numeric values per key (if rows are separate line items).", file=name, key=key, strategy="sum"),
                        ],
                        {"keys": [dict(zip(key, k if isinstance(k, tuple) else (k,))) for k in list(groups.index)[:10]], "rows": rows[:20]},
                        len(rows),
                    ))
        return issues


VALIDATORS.add(Duplicates.key, Duplicates())
