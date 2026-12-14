from __future__ import annotations

from enum import Enum

from pydantic import Field

from mmx.contracts.base import Contract


class FileRole(str, Enum):
    SALES = "sales"  # week x brand x sales channel
    NATIONAL_MEDIA = "national_media"  # week x brand x media
    RETAIL_MEDIA = "retail_media"  # week x brand x sales channel x media
    TRADE = "trade"  # week x brand x sales channel: price, promo, distribution
    TRACKER = "tracker"  # brand tracker (often monthly)
    LIFT_STUDIES = "lift_studies"
    MARGINS = "margins"
    UNKNOWN = "unknown"


class ColumnProfile(Contract):
    name: str
    dtype: str
    non_null: int
    nulls: int
    n_unique: int
    min: float | None = None
    max: float | None = None
    mean: float | None = None


class FileProfile(Contract):
    filename: str
    role: FileRole
    rows: int
    columns: list[ColumnProfile]
    date_min: str | None = None
    date_max: str | None = None
    inferred_frequency: str | None = None  # "W", "M", "D", "irregular"
    brands: list[str] = Field(default_factory=list)


class DatasetProfile(Contract):
    files: list[FileProfile]
    weeks: int | None = None
    brands: list[str] = Field(default_factory=list)
    sales_channels: list[str] = Field(default_factory=list)
    media: list[str] = Field(default_factory=list)


class TableSummary(Contract):
    name: str
    grain: list[str]
    rows: int
    rows_flagged_excluded: int
    unique_key_ok: bool
    columns: list[str]


class PanelSummary(Contract):
    tables: list[TableSummary]
    spend_reconciles: bool
    spend_source_total: float
    spend_panel_total: float
    model_ready: bool
    blocking_reasons: list[str] = Field(default_factory=list)
