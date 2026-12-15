"""Canonical media taxonomy and known aliases. Extend here (data, not code)."""

from __future__ import annotations

CANONICAL_MEDIA: dict[str, str] = {
    # media -> type
    "TV": "ATL", "OTHER_ATL": "ATL",
    "YOUTUBE": "DIGITAL", "META": "DIGITAL", "SEARCH": "DIGITAL", "INFLUENCER": "DIGITAL",
    "ACTIVATION": "BTL",
    "AMAZON_ADS": "RETAIL", "BLINKIT_ADS": "RETAIL",
}

# exact, known aliases (case-insensitive) -> canonical. Mapping these is Tier 1.
KNOWN_ALIASES: dict[str, str] = {
    "fb": "META", "facebook": "META", "instagram": "META", "meta ads": "META",
    "yt": "YOUTUBE", "you tube": "YOUTUBE", "google search": "SEARCH", "sem": "SEARCH",
    "television": "TV", "linear tv": "TV", "print": "OTHER_ATL", "ooh": "OTHER_ATL", "radio": "OTHER_ATL",
    "sampling": "ACTIVATION", "in-store": "ACTIVATION", "influencers": "INFLUENCER",
    "amazon": "AMAZON_ADS", "blinkit": "BLINKIT_ADS",
}

SALES_CHANNELS = ["GT", "MT", "ECOM", "QCOM"]
UMBRELLA_BRANDS = {"UMBRELLA", "ALL", "CORPORATE", "MASTERBRAND"}
