"""Raw schema and data-quality validation for M5 preparation."""

import re
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from stockpilot.data.schemas import (
    CALENDAR_REQUIRED_COLUMNS,
    PRICE_REQUIRED_COLUMNS,
    SALES_ID_COLUMNS,
    SNAP_COLUMNS_BY_STATE,
    DataQualityError,
    RawInputPaths,
    SchemaValidationError,
)

D_COLUMN_PATTERN = re.compile(r"^d_(\d+)$")


def validate_required_files(raw_paths: RawInputPaths) -> None:
    """Ensure all required immutable raw files exist."""
    missing_paths = [
        path
        for path in (raw_paths.calendar, raw_paths.prices, raw_paths.sales)
        if not path.exists()
    ]
    if missing_paths:
        missing = ", ".join(str(path) for path in missing_paths)
        raise SchemaValidationError(f"Missing required raw file(s): {missing}")


def read_csv_header(path: Path) -> list[str]:
    """Read a CSV header without loading data rows."""
    return list(pd.read_csv(path, nrows=0).columns)


def validate_required_columns(
    columns: Sequence[str],
    required_columns: Sequence[str],
    file_label: str,
) -> None:
    """Validate required columns are present."""
    missing = [column for column in required_columns if column not in columns]
    if missing:
        raise SchemaValidationError(
            f"{file_label} is missing required column(s): {missing}"
        )


def detect_daily_columns(columns: Sequence[str]) -> list[str]:
    """Detect strict d_<integer> sales columns and verify contiguity."""
    malformed = [
        column
        for column in columns
        if column.startswith("d_") and D_COLUMN_PATTERN.fullmatch(column) is None
    ]
    if malformed:
        raise SchemaValidationError(
            f"Malformed daily sales column(s); expected d_<integer>: {malformed}"
        )

    daily_pairs: list[tuple[int, str]] = []
    for column in columns:
        match = D_COLUMN_PATTERN.fullmatch(column)
        if match is not None:
            daily_pairs.append((int(match.group(1)), column))

    if not daily_pairs:
        raise SchemaValidationError("sales file contains no d_<integer> columns")

    sorted_pairs = sorted(daily_pairs, key=lambda pair: pair[0])
    numbers = [number for number, _ in sorted_pairs]
    expected_numbers = list(range(numbers[0], numbers[-1] + 1))
    if numbers != expected_numbers:
        missing_numbers = sorted(set(expected_numbers) - set(numbers))
        raise SchemaValidationError(
            "Daily sales columns must be contiguous; "
            f"missing d number(s): {missing_numbers}"
        )

    if len(numbers) != len(set(numbers)):
        raise SchemaValidationError("Daily sales columns contain duplicate d numbers")

    return [column for _, column in sorted_pairs]


def validate_sales_header(columns: Sequence[str]) -> list[str]:
    """Validate sales file identifier columns and daily-column sequence."""
    validate_required_columns(columns, SALES_ID_COLUMNS, "sales_train_evaluation.csv")
    return detect_daily_columns(columns)


def validate_calendar(calendar: pd.DataFrame) -> pd.DataFrame:
    """Validate calendar schema, duplicate keys, and parseable dates."""
    validate_required_columns(
        calendar.columns, CALENDAR_REQUIRED_COLUMNS, "calendar.csv"
    )
    duplicate_d_count = int(calendar.duplicated(subset=["d"]).sum())
    if duplicate_d_count:
        raise DataQualityError(
            f"calendar.csv contains {duplicate_d_count} duplicate d value(s)"
        )
    parsed_dates = pd.to_datetime(calendar["date"], errors="coerce")
    invalid_date_count = int(parsed_dates.isna().sum())
    if invalid_date_count:
        raise DataQualityError(
            f"calendar.csv contains {invalid_date_count} invalid date value(s)"
        )

    validated = calendar.copy()
    validated["ds"] = parsed_dates
    return validated


def validate_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Validate price schema, duplicate keys, and nonnegative prices."""
    validate_required_columns(prices.columns, PRICE_REQUIRED_COLUMNS, "sell_prices.csv")
    duplicate_key_count = int(
        prices.duplicated(subset=["store_id", "item_id", "wm_yr_wk"]).sum()
    )
    if duplicate_key_count:
        raise DataQualityError(
            f"sell_prices.csv contains {duplicate_key_count} duplicate price key(s)"
        )

    validated = prices.copy()
    validated["sell_price"] = pd.to_numeric(
        validated["sell_price"],
        errors="coerce",
    )
    invalid_price_count = int(validated["sell_price"].isna().sum())
    if invalid_price_count:
        raise DataQualityError(
            "sell_prices.csv contains "
            f"{invalid_price_count} invalid sell_price value(s)"
        )
    negative_price_count = int((validated["sell_price"] < 0).sum())
    if negative_price_count:
        raise DataQualityError(
            f"sell_prices.csv contains {negative_price_count} negative price value(s)"
        )
    return validated


def validate_sales_identifiers(metadata: pd.DataFrame) -> None:
    """Validate identifier rows read from the wide sales file."""
    validate_required_columns(
        metadata.columns,
        (*SALES_ID_COLUMNS, "source_row_number"),
        "sales_train_evaluation.csv identifiers",
    )
    duplicate_id_count = int(metadata.duplicated(subset=["id"]).sum())
    if duplicate_id_count:
        raise DataQualityError(
            "sales_train_evaluation.csv contains "
            f"{duplicate_id_count} duplicate id value(s)"
        )
    duplicate_series_count = int(
        metadata.duplicated(subset=["item_id", "store_id"]).sum()
    )
    if duplicate_series_count:
        raise DataQualityError(
            "sales_train_evaluation.csv contains "
            f"{duplicate_series_count} duplicate item-store series"
        )


def validate_state_ids(data: pd.DataFrame) -> None:
    """Validate state IDs are supported for SNAP mapping."""
    invalid_states = sorted(set(data["state_id"]) - set(SNAP_COLUMNS_BY_STATE))
    if invalid_states:
        raise DataQualityError(
            "Unsupported state_id value(s) for SNAP mapping: "
            f"{invalid_states}. Expected one of {sorted(SNAP_COLUMNS_BY_STATE)}"
        )


def validate_nonnegative_demand(data: pd.DataFrame) -> None:
    """Reject negative demand values."""
    negative_count = int((data["y"] < 0).sum())
    if negative_count:
        raise DataQualityError(
            f"Prepared observations contain {negative_count} negative y"
        )


def validate_no_duplicate_observations(data: pd.DataFrame) -> None:
    """Reject duplicate item-store-date rows."""
    duplicate_count = int(data.duplicated(subset=["unique_id", "ds"]).sum())
    if duplicate_count:
        raise DataQualityError(
            "Prepared observations contain "
            f"{duplicate_count} duplicate unique_id and ds rows"
        )


def validate_expected_row_count(
    data: pd.DataFrame,
    selected_series_count: int,
    daily_column_count: int,
) -> None:
    """Validate output row count equals series count times daily columns."""
    expected_rows = selected_series_count * daily_column_count
    actual_rows = len(data)
    if actual_rows != expected_rows:
        raise DataQualityError(
            "Prepared observation row count mismatch: "
            f"expected {expected_rows}, found {actual_rows}"
        )
