"""Wide-to-long reshaping for selected M5 sales series."""

import pandas as pd

from stockpilot.data.sampling import create_unique_id
from stockpilot.data.schemas import SALES_ID_COLUMNS, DataQualityError


def reshape_sales_long(
    selected_sales: pd.DataFrame,
    daily_columns: list[str],
) -> pd.DataFrame:
    """Convert selected wide sales rows to one item-store-day row per observation."""
    selected_sales = selected_sales.copy()
    selected_sales["unique_id"] = create_unique_id(selected_sales)
    if selected_sales["unique_id"].duplicated().any():
        raise DataQualityError("Selected sales rows contain duplicate unique_id values")

    long_sales = selected_sales.melt(
        id_vars=["unique_id", *SALES_ID_COLUMNS],
        value_vars=daily_columns,
        var_name="d",
        value_name="y",
    )
    long_sales["y"] = pd.to_numeric(long_sales["y"], errors="raise")
    negative_count = int((long_sales["y"] < 0).sum())
    if negative_count:
        raise DataQualityError(
            f"sales data contains {negative_count} negative value(s)"
        )

    return long_sales
