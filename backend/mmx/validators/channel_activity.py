"""Sparse and all-zero channels (two checks in one file: they share the computation)."""

from mmx.contracts.common import Severity, Tier
from mmx.contracts.data import FileRole
from mmx.data.taxonomy import UMBRELLA_BRANDS
from mmx.validators import VALIDATORS, fix, make_issue

SPARSE_SHARE = 0.10


class ChannelActivity:
    key = "channel_activity"
    order = 80

    def run(self, ws):
        issues = []
        for name in ws.by_role(FileRole.NATIONAL_MEDIA):
            df = ws.active(name)
            df = df[~df["brand"].astype(str).str.upper().isin(UMBRELLA_BRANDS) & ~df["_flags"].str.contains("channel_", na=False)]
            first_live = df[df["spend_inr"] > 0].groupby("brand")["week_start"].min()  # brand's launch in the media data
            for (brand, media), g in df.groupby(["brand", "media"]):
                if brand in first_live.index:
                    g = g[g["week_start"] >= first_live[brand]]
                active = float((g["spend_inr"] > 0).mean()) if len(g) else 0.0
                loc = {"file": name, "brand": str(brand), "media": str(media)}
                if active == 0:
                    issues.append(make_issue(
                        "zero_channel", f"No activity: {brand} / {media}",
                        f"{media} has zero spend in every week for brand {brand}; it cannot be estimated.", Severity.WARN, loc,
                        [fix("FLAG_CHANNEL", Tier.MECHANICAL, "All-zero channel: exclude (proof: zero spend in every week).", file=name, brand=str(brand), media=str(media), action="exclude")],
                        {"active_share": 0.0}, len(g),
                    ))
                elif active < SPARSE_SHARE:
                    issues.append(make_issue(
                        "sparse_channel", f"Sparse channel: {brand} / {media}",
                        f"{media} is active in only {active:.0%} of weeks for brand {brand}. Its effect is likely not measurable from national data.",
                        Severity.WARN, loc,
                        [
                            fix("FLAG_CHANNEL", Tier.MEANING, "Keep it, with a wide prior; report as 'not measurable' if the data doesn't inform it.", file=name, brand=str(brand), media=str(media), action="wide_prior"),
                            fix("FLAG_CHANNEL", Tier.MEANING, "Exclude it from the model and recommend a geo test.", file=name, brand=str(brand), media=str(media), action="exclude"),
                        ],
                        {"active_share": round(active, 3), "active_weeks": int((g["spend_inr"] > 0).sum())}, len(g),
                    ))
        return issues


VALIDATORS.add(ChannelActivity.key, ChannelActivity())
