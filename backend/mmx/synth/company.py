"""Fictional company specification. Pure data: change numbers here, not code."""

from __future__ import annotations

from dataclasses import dataclass, field

START_DATE = "2023-01-02"  # a Monday
N_WEEKS = 156
SALES_CHANNELS = ["GT", "MT", "ECOM", "QCOM"]

# media key -> (type, exposure unit, default decay lambda, cost per exposure unit in INR)
NATIONAL_MEDIA: dict[str, tuple[str, str, float, float]] = {
    "TV": ("ATL", "grp", 0.70, 8400.0),
    "OTHER_ATL": ("ATL", "spend_proxy", 0.60, 0.2),
    "YOUTUBE": ("DIGITAL", "impressions", 0.40, 0.022),
    "META": ("DIGITAL", "impressions", 0.35, 0.018),
    "SEARCH": ("DIGITAL", "clicks", 0.20, 1.8),
    "INFLUENCER": ("DIGITAL", "reach", 0.30, 0.07),
    "ACTIVATION": ("BTL", "spend_proxy", 0.25, 0.2),
}
RETAIL_MEDIA: dict[str, tuple[str, str, float, float]] = {
    "AMAZON_ADS": ("ECOM", "impressions", 0.20, 0.05),
    "BLINKIT_ADS": ("QCOM", "impressions", 0.15, 0.06),
}
UMBRELLA_COST_PER_GRP = 9000.0

FESTIVALS = {
    "diwali": ["2023-11-12", "2024-11-01", "2025-10-20"],
    "holi": ["2023-03-08", "2024-03-25", "2025-03-14"],
}


@dataclass
class MediaPlan:
    beta: float  # effect on log volume at full saturation
    weekly_exposure: float  # typical exposure units in an active week
    flighting: str  # "burst", "always_on", "sparse", "regional", "none"
    ec50: float = 0.9  # half-saturation on scaled exposure
    slope: float = 1.6
    cell_tilt: dict[str, float] = field(default_factory=dict)  # sales channel -> multiplier before normalisation


@dataclass
class BrandSpec:
    code: str
    name: str
    category: str
    base_units: float  # weekly units, all cells, at launch-mature level
    channel_share: dict[str, float]
    base_price: float  # INR per unit, GT reference
    channel_price_mult: dict[str, float]
    contribution_margin: dict[str, float]
    season_amp: float
    summer_peak: bool
    promo_rate: float
    price_elasticity: float
    wd_elasticity: float
    launch_week: int = 0
    media: dict[str, MediaPlan] = field(default_factory=dict)
    retail: dict[str, MediaPlan] = field(default_factory=dict)


_DIGITAL_TILT = {"GT": 0.6, "MT": 0.9, "ECOM": 1.5, "QCOM": 1.4}
_TV_TILT = {"GT": 1.2, "MT": 1.0, "ECOM": 0.7, "QCOM": 0.7}
_CM_DEFAULT = {"GT": 0.30, "MT": 0.35, "ECOM": 0.42, "QCOM": 0.22}

BRANDS: list[BrandSpec] = [
    BrandSpec(
        "A", "Aurelle Shampoo", "Personal Care", 38000,
        {"GT": 0.35, "MT": 0.25, "ECOM": 0.28, "QCOM": 0.12}, 340.0,
        {"GT": 1.0, "MT": 0.97, "ECOM": 0.93, "QCOM": 1.02},
        {"GT": 0.38, "MT": 0.42, "ECOM": 0.50, "QCOM": 0.30},
        0.05, False, 0.12, -1.4, 0.55,
        media={
            "TV": MediaPlan(0.075, 55, "burst", 0.9, 1.5, _TV_TILT),
            "YOUTUBE": MediaPlan(0.105, 9e6, "burst", 0.8, 1.6, _DIGITAL_TILT),
            "META": MediaPlan(0.09, 1.2e7, "always_on", 1.0, 1.4, _DIGITAL_TILT),
            "SEARCH": MediaPlan(0.06, 6e4, "always_on", 0.9, 1.8, _DIGITAL_TILT),
            "INFLUENCER": MediaPlan(0.045, 2.5e6, "burst", 1.0, 1.5, _DIGITAL_TILT),
        },
        retail={
            "AMAZON_ADS": MediaPlan(0.09, 4e6, "always_on", 0.9, 1.5),
            "BLINKIT_ADS": MediaPlan(0.075, 2e6, "always_on", 0.9, 1.5),
        },
    ),
    BrandSpec(
        "B", "Brightsmile Toothpaste", "Oral Care", 125000,
        {"GT": 0.58, "MT": 0.20, "ECOM": 0.14, "QCOM": 0.08}, 92.0,
        {"GT": 1.0, "MT": 0.96, "ECOM": 0.94, "QCOM": 1.03}, dict(_CM_DEFAULT),
        0.03, False, 0.10, -1.1, 0.75,
        media={
            "TV": MediaPlan(0.09, 90, "always_on", 1.0, 1.7, _TV_TILT),
            "OTHER_ATL": MediaPlan(0.0375, 6e6, "burst", 1.0, 1.3, _TV_TILT),
            "YOUTUBE": MediaPlan(0.045, 8e6, "burst", 0.9, 1.5, _DIGITAL_TILT),
            "META": MediaPlan(0.0375, 9e6, "always_on", 1.0, 1.5, _DIGITAL_TILT),
            "INFLUENCER": MediaPlan(0.03, 1.5e6, "sparse", 1.0, 1.5, _DIGITAL_TILT),
            "ACTIVATION": MediaPlan(0.0225, 3e6, "regional", 1.0, 1.4, {"GT": 1.3, "MT": 1.0, "ECOM": 0.6, "QCOM": 0.6}),
        },
        retail={"AMAZON_ADS": MediaPlan(0.06, 2.5e6, "always_on", 0.9, 1.5)},
    ),
    BrandSpec(
        "C", "Crumbly Biscuits", "Foods", 210000,
        {"GT": 0.55, "MT": 0.22, "ECOM": 0.10, "QCOM": 0.13}, 30.0,
        {"GT": 1.0, "MT": 0.95, "ECOM": 0.97, "QCOM": 1.05},
        {"GT": 0.26, "MT": 0.30, "ECOM": 0.34, "QCOM": 0.18},
        0.04, False, 0.30, -1.8, 0.85,
        media={
            "TV": MediaPlan(0.0675, 70, "burst", 0.9, 1.6, _TV_TILT),
            "OTHER_ATL": MediaPlan(0.0, 0.0, "none", 1.0, 1.3, _TV_TILT),  # planted all-zero channel
            "YOUTUBE": MediaPlan(0.045, 7e6, "burst", 0.9, 1.5, _DIGITAL_TILT),
            "META": MediaPlan(0.03, 8e6, "always_on", 1.0, 1.4, _DIGITAL_TILT),
            "ACTIVATION": MediaPlan(0.03, 4e6, "regional", 1.0, 1.4, {"GT": 1.3, "MT": 1.0, "ECOM": 0.6, "QCOM": 0.6}),
        },
        retail={"BLINKIT_ADS": MediaPlan(0.075, 3e6, "always_on", 0.9, 1.5)},
    ),
    BrandSpec(
        "D", "Dewfresh Juice", "Beverages", 85000,
        {"GT": 0.45, "MT": 0.25, "ECOM": 0.12, "QCOM": 0.18}, 110.0,
        {"GT": 1.0, "MT": 0.97, "ECOM": 0.95, "QCOM": 1.04}, dict(_CM_DEFAULT),
        0.28, True, 0.15, -1.3, 0.70,
        media={
            "TV": MediaPlan(0.105, 80, "burst", 0.9, 1.6, _TV_TILT),
            "YOUTUBE": MediaPlan(0.075, 1e7, "burst", 0.9, 1.5, _DIGITAL_TILT),
            "META": MediaPlan(0.06, 1.1e7, "always_on", 1.0, 1.4, _DIGITAL_TILT),
            "SEARCH": MediaPlan(0.03, 4e4, "always_on", 0.9, 1.8, _DIGITAL_TILT),
        },
        retail={
            "AMAZON_ADS": MediaPlan(0.045, 2e6, "always_on", 0.9, 1.5),
            "BLINKIT_ADS": MediaPlan(0.09, 3.5e6, "always_on", 0.9, 1.5),
        },
    ),
    BrandSpec(
        "E", "Dewfresh Zero", "Beverages", 22000,
        {"GT": 0.30, "MT": 0.28, "ECOM": 0.17, "QCOM": 0.25}, 130.0,
        {"GT": 1.0, "MT": 0.97, "ECOM": 0.95, "QCOM": 1.04}, dict(_CM_DEFAULT),
        0.22, True, 0.20, -1.3, 0.80, launch_week=130,
        media={
            "YOUTUBE": MediaPlan(0.09, 8e6, "burst", 0.9, 1.5, _DIGITAL_TILT),
            "META": MediaPlan(0.075, 9e6, "always_on", 1.0, 1.4, _DIGITAL_TILT),
        },
        retail={"BLINKIT_ADS": MediaPlan(0.075, 2.5e6, "always_on", 0.9, 1.5)},
    ),
]
