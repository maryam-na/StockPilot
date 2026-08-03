"""Schema constants and shared types for M5 data preparation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

CALENDAR_REQUIRED_COLUMNS: tuple[str, ...] = (
    "date",
    "wm_yr_wk",
    "weekday",
    "wday",
    "month",
    "year",
    "d",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "snap_CA",
    "snap_TX",
    "snap_WI",
)

PRICE_REQUIRED_COLUMNS: tuple[str, ...] = (
    "store_id",
    "item_id",
    "wm_yr_wk",
    "sell_price",
)

SALES_ID_COLUMNS: tuple[str, ...] = (
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
)

CANONICAL_OBSERVATION_COLUMNS: tuple[str, ...] = (
    "unique_id",
    "ds",
    "y",
    "d",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "wm_yr_wk",
    "weekday",
    "wday",
    "month",
    "year",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "snap",
    "sell_price",
    "is_price_available",
)

SERIES_METADATA_COLUMNS: tuple[str, ...] = (
    "unique_id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "number_of_observations",
    "first_date",
    "last_date",
    "total_demand",
    "mean_daily_demand",
    "proportion_zero_demand_days",
    "number_of_price_available_observations",
)

SNAP_COLUMNS_BY_STATE: dict[str, str] = {
    "CA": "snap_CA",
    "TX": "snap_TX",
    "WI": "snap_WI",
}

IMPORTANT_NULL_COUNT_COLUMNS: tuple[str, ...] = (
    "unique_id",
    "ds",
    "y",
    "d",
    "wm_yr_wk",
    "snap",
    "sell_price",
)

INTERMITTENT_NONZERO_SHARE_THRESHOLD = 0.20


class DataPreparationError(RuntimeError):
    """Base exception for M5 data preparation failures."""


class SchemaValidationError(DataPreparationError):
    """Raised when raw inputs do not match expected schemas."""


class DataQualityError(DataPreparationError):
    """Raised when fatal data-quality checks fail."""


class SamplingError(DataPreparationError):
    """Raised when configured series selection cannot be satisfied."""


class OutputPathError(DataPreparationError):
    """Raised when generated output paths violate data rules."""


@dataclass(frozen=True)
class RawInputPaths:
    """Resolved raw input file paths."""

    calendar: Path
    prices: Path
    sales: Path


@dataclass(frozen=True)
class OutputPaths:
    """Generated data-preparation output paths."""

    observations: Path
    series_metadata: Path
    data_quality: Path
    manifest: Path


@dataclass(frozen=True)
class PreparationResult:
    """Summary returned by a successful data-preparation run."""

    observations: pd.DataFrame
    series_metadata: pd.DataFrame
    data_quality: dict[str, Any]
    manifest: dict[str, Any]
    output_paths: OutputPaths
    warnings: tuple[str, ...]
