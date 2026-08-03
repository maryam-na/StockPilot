"""Calendar and price joins for M5 data preparation."""

import pandas as pd

from stockpilot.data.schemas import (
    CANONICAL_OBSERVATION_COLUMNS,
    PRICE_REQUIRED_COLUMNS,
    SNAP_COLUMNS_BY_STATE,
    DataQualityError,
)
from stockpilot.data.validation import validate_prices, validate_state_ids


def join_calendar(long_sales: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Join long sales observations to calendar rows by d."""
    joined = long_sales.merge(
        calendar,
        on="d",
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    missing_count = int((joined["_merge"] == "left_only").sum())
    if missing_count:
        raise DataQualityError(
            f"Calendar join failed for {missing_count} sales observation(s)"
        )
    joined = joined.drop(columns=["_merge", "date"])

    validate_state_ids(joined)
    joined["snap"] = joined.apply(_select_state_snap, axis=1).astype("int64")
    return joined


def join_prices(observations: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Join observations to weekly sell prices by store, item, and M5 week."""
    validated_prices = validate_prices(prices)
    joined = observations.merge(
        validated_prices[list(PRICE_REQUIRED_COLUMNS)],
        on=["store_id", "item_id", "wm_yr_wk"],
        how="left",
        validate="many_to_one",
    )
    joined["is_price_available"] = joined["sell_price"].notna()
    return joined[list(CANONICAL_OBSERVATION_COLUMNS)]


def _select_state_snap(row: pd.Series) -> int:
    state_id = str(row["state_id"])
    snap_column = SNAP_COLUMNS_BY_STATE.get(state_id)
    if snap_column is None:
        raise DataQualityError(f"Unsupported state_id for SNAP mapping: {state_id}")
    return int(row[snap_column])
