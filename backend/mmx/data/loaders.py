"""File intake: parse, normalise headers, detect role. Raw bytes are stored untouched elsewhere."""

from __future__ import annotations

import io
import re

import pandas as pd

from mmx.contracts.data import FileRole
from mmx.core.errors import AppError, ErrorCode

_ROLE_BY_PREFIX = [
    ("sales_", FileRole.SALES),
    ("media_national", FileRole.NATIONAL_MEDIA),
    ("media_retail", FileRole.RETAIL_MEDIA),
    ("trade", FileRole.TRADE),
    ("brand_tracker", FileRole.TRACKER),
    ("lift_studies", FileRole.LIFT_STUDIES),
    ("margins", FileRole.MARGINS),
]

_ROLE_BY_COLUMNS = [
    ({"week_start", "sales_channel", "volume_units"}, FileRole.SALES),
    ({"week_start", "sales_channel", "media", "spend_inr"}, FileRole.RETAIL_MEDIA),
    ({"week_start", "media", "spend_inr"}, FileRole.NATIONAL_MEDIA),
    ({"week_start", "sales_channel", "weighted_distribution"}, FileRole.TRADE),
    ({"study_id", "metric_type", "estimate"}, FileRole.LIFT_STUDIES),
    ({"brand", "sales_channel", "contribution_margin"}, FileRole.MARGINS),
]


def normalise_header(name: str) -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip()).strip("_").lower()
    return s or "col"


def read_table(filename: str, content: bytes) -> pd.DataFrame:
    lower = filename.lower()
    try:
        if lower.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(content))
        elif lower.endswith((".xlsx", ".xls")):
            df = pd.read_excel(io.BytesIO(content))
        else:
            raise AppError(ErrorCode.UNSUPPORTED_FILE, f"'{filename}' is not CSV or Excel", fix="Upload .csv or .xlsx files.")
    except AppError:
        raise
    except Exception as exc:  # parse failure -> structured error, never a crash
        raise AppError(ErrorCode.VALIDATION, f"Could not read '{filename}': {exc}", fix="Check the file is not corrupted or password-protected.") from exc
    df.columns = [normalise_header(c) for c in df.columns]
    return df


def detect_role(filename: str, df: pd.DataFrame) -> FileRole:
    lower = filename.lower()
    for prefix, role in _ROLE_BY_PREFIX:
        if lower.startswith(prefix):
            return role
    cols = set(df.columns)
    for needed, role in _ROLE_BY_COLUMNS:
        if needed <= cols:
            return role
    return FileRole.UNKNOWN
