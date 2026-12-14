import difflib

from mmx.contracts.common import Severity, Tier
from mmx.contracts.data import FileRole
from mmx.data.taxonomy import CANONICAL_MEDIA, KNOWN_ALIASES
from mmx.validators import VALIDATORS, fix, make_issue


class MediaTaxonomy:
    key = "media_taxonomy"
    order = 10

    def run(self, ws):
        issues = []
        for role in (FileRole.NATIONAL_MEDIA, FileRole.RETAIL_MEDIA):
            for name in ws.by_role(role):
                df = ws.active(name)
                if "media" not in df.columns:
                    continue
                for raw, n in df["media"].astype(str).value_counts().items():
                    if raw in CANONICAL_MEDIA:
                        continue
                    alias = KNOWN_ALIASES.get(raw.strip().lower())
                    if alias:
                        cand = fix("ALIAS_MEDIA", Tier.MECHANICAL, f"'{raw}' is a known alias of {alias}.", file=name, source=raw, target=alias)
                        msg = f"'{raw}' is a known alias of {alias}."
                    else:
                        guess = difflib.get_close_matches(raw.upper(), list(CANONICAL_MEDIA), n=1, cutoff=0.5)
                        target = guess[0] if guess else None
                        cand = fix("ALIAS_MEDIA", Tier.MEANING, f"Closest canonical name is {target}; needs confirmation.", file=name, source=raw, target=target)
                        msg = f"'{raw}' is not a canonical media name" + (f"; closest match {target}." if target else ".")
                    issues.append(make_issue(
                        self.key, f"Non-standard media name '{raw}'", msg, Severity.WARN,
                        {"file": name, "media": raw}, [cand], {"rows": int(n)}, int(n),
                    ))
        return issues


VALIDATORS.add(MediaTaxonomy.key, MediaTaxonomy())
