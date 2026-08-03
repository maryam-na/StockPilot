"""Forecast accuracy metrics for baseline backtests."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import pandas as pd

METRIC_COLUMNS: tuple[str, ...] = (
    "aggregation_level",
    "model",
    "validation_window",
    "cutoff",
    "horizon_step",
    "unique_id",
    "store_id",
    "dept_id",
    "cat_id",
    "demand_volume_segment",
    "is_intermittent",
    "observation_count",
    "mae",
    "rmse",
    "wape",
    "forecast_bias",
    "revenue_weighted_wape",
    "wape_numerator",
    "wape_denominator",
    "bias_numerator",
    "bias_denominator",
    "revenue_weighted_wape_numerator",
    "revenue_weighted_wape_denominator",
    "revenue_weighted_wape_included_count",
    "revenue_weighted_wape_excluded_count",
    "undefined_wape",
    "undefined_bias",
    "undefined_revenue_weighted_wape",
)

METRIC_DEFINITIONS: dict[str, str] = {
    "mae": "mean(abs(y - prediction))",
    "rmse": "sqrt(mean((y - prediction)^2))",
    "wape": (
        "sum(abs(y - prediction)) / sum(abs(y)); undefined when denominator is zero"
    ),
    "forecast_bias": (
        "sum(prediction - y) / sum(abs(y)); positive values mean "
        "over-forecasting; undefined when denominator is zero"
    ),
    "revenue_weighted_wape": (
        "sum(sell_price * abs(y - prediction)) / sum(sell_price * abs(y)) "
        "using only non-null nonnegative sell prices; undefined when "
        "denominator is zero"
    ),
}


class MetricComputationError(ValueError):
    """Raised when metrics cannot be computed from forecast rows."""


def compute_all_metrics(backtest_rows: pd.DataFrame) -> pd.DataFrame:
    """Compute every required metric aggregation from forecast-level rows."""
    frames = [
        compute_group_metrics(backtest_rows, "overall", ("model",)),
        compute_group_metrics(
            backtest_rows,
            "validation_window",
            ("model", "validation_window", "cutoff"),
        ),
        compute_group_metrics(backtest_rows, "horizon_step", ("model", "horizon_step")),
        compute_group_metrics(backtest_rows, "series", ("model", "unique_id")),
        compute_group_metrics(backtest_rows, "store", ("model", "store_id")),
        compute_group_metrics(backtest_rows, "department", ("model", "dept_id")),
        compute_group_metrics(backtest_rows, "category", ("model", "cat_id")),
        compute_group_metrics(
            backtest_rows,
            "demand_volume_segment",
            ("model", "demand_volume_segment"),
        ),
        compute_group_metrics(
            backtest_rows,
            "intermittent_status",
            ("model", "is_intermittent"),
        ),
    ]
    metrics = pd.concat(frames, ignore_index=True)
    return metrics[list(METRIC_COLUMNS)]


def compute_group_metrics(
    rows: pd.DataFrame,
    aggregation_level: str,
    group_columns: Sequence[str],
) -> pd.DataFrame:
    """Compute accuracy metrics for each requested aggregation group."""
    _validate_metric_input(rows, group_columns)
    records: list[dict[str, object]] = []
    grouped = rows.groupby(list(group_columns), dropna=False, sort=True)
    for group_key, group in grouped:
        record = _empty_record(aggregation_level)
        for column, value in zip(
            group_columns,
            _normalize_group_key(group_key, len(group_columns)),
            strict=True,
        ):
            record[column] = _json_safe_dimension_value(value)
        record.update(_metric_record(group))
        records.append(record)
    return pd.DataFrame(records, columns=METRIC_COLUMNS)


def metric_definitions() -> dict[str, str]:
    """Return metric formulas used in artifacts and Streamlit labels."""
    return dict(METRIC_DEFINITIONS)


def metrics_summary(metrics: pd.DataFrame) -> dict[str, Any]:
    """Build a concise deterministic JSON summary for Streamlit."""
    return {
        "metric_definitions": metric_definitions(),
        "undefined_metric_policy": (
            "WAPE, bias, and revenue-weighted WAPE are stored as null when "
            "their denominators are zero; they must not be displayed as zero."
        ),
        "overall": _records_for_level(metrics, "overall"),
        "by_validation_window": _records_for_level(metrics, "validation_window"),
        "by_horizon_step": _records_for_level(metrics, "horizon_step"),
        "by_demand_volume_segment": _records_for_level(
            metrics,
            "demand_volume_segment",
        ),
        "by_intermittent_status": _records_for_level(
            metrics,
            "intermittent_status",
        ),
    }


def format_ratio(value: object) -> str:
    """Format a ratio metric for human display."""
    if value is None:
        return "undefined"
    if isinstance(value, float) and math.isnan(value):
        return "undefined"
    if not isinstance(value, int | float):
        return "undefined"
    return f"{float(value):.2%}"


def format_number(value: object) -> str:
    """Format a non-ratio metric for human display."""
    if value is None:
        return "undefined"
    if isinstance(value, float) and math.isnan(value):
        return "undefined"
    if not isinstance(value, int | float):
        return "undefined"
    return f"{float(value):.4f}"


def _validate_metric_input(
    rows: pd.DataFrame,
    group_columns: Sequence[str],
) -> None:
    required_columns = {
        "model",
        "y",
        "prediction",
        "sell_price",
        *group_columns,
    }
    missing = sorted(required_columns - set(rows.columns))
    if missing:
        raise MetricComputationError(f"forecast rows missing columns: {missing}")
    if rows.empty:
        raise MetricComputationError("cannot compute metrics for empty forecast rows")


def _empty_record(aggregation_level: str) -> dict[str, object]:
    record: dict[str, object] = {column: None for column in METRIC_COLUMNS}
    record["aggregation_level"] = aggregation_level
    return record


def _metric_record(group: pd.DataFrame) -> dict[str, object]:
    actual = pd.to_numeric(group["y"], errors="raise").astype(float)
    prediction = pd.to_numeric(group["prediction"], errors="raise").astype(float)
    error = prediction - actual
    abs_error = error.abs()
    squared_error = error.pow(2)
    absolute_actual = actual.abs()

    wape_numerator = float(abs_error.sum())
    wape_denominator = float(absolute_actual.sum())
    bias_numerator = float(error.sum())
    bias_denominator = wape_denominator

    price = pd.to_numeric(group["sell_price"], errors="coerce")
    valid_price = price.notna() & (price >= 0)
    revenue_weighted_abs_error = float(
        (price[valid_price] * abs_error[valid_price]).sum()
    )
    revenue_weighted_abs_actual = float(
        (price[valid_price] * absolute_actual[valid_price]).sum()
    )

    return {
        "observation_count": int(len(group)),
        "mae": float(abs_error.mean()),
        "rmse": float(math.sqrt(float(squared_error.mean()))),
        "wape": _safe_ratio(wape_numerator, wape_denominator),
        "forecast_bias": _safe_ratio(bias_numerator, bias_denominator),
        "revenue_weighted_wape": _safe_ratio(
            revenue_weighted_abs_error,
            revenue_weighted_abs_actual,
        ),
        "wape_numerator": wape_numerator,
        "wape_denominator": wape_denominator,
        "bias_numerator": bias_numerator,
        "bias_denominator": bias_denominator,
        "revenue_weighted_wape_numerator": revenue_weighted_abs_error,
        "revenue_weighted_wape_denominator": revenue_weighted_abs_actual,
        "revenue_weighted_wape_included_count": int(valid_price.sum()),
        "revenue_weighted_wape_excluded_count": int((~valid_price).sum()),
        "undefined_wape": wape_denominator == 0,
        "undefined_bias": bias_denominator == 0,
        "undefined_revenue_weighted_wape": revenue_weighted_abs_actual == 0,
    }


def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return math.nan
    return float(numerator / denominator)


def _normalize_group_key(group_key: object, group_count: int) -> tuple[object, ...]:
    if group_count == 1:
        if isinstance(group_key, tuple):
            return group_key
        return (group_key,)
    if isinstance(group_key, tuple):
        return group_key
    return (group_key,)


def _json_safe_dimension_value(value: object) -> object:
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    return value


def _records_for_level(
    metrics: pd.DataFrame, aggregation_level: str
) -> list[dict[str, Any]]:
    level = metrics.loc[metrics["aggregation_level"] == aggregation_level]
    return [
        _json_safe_record(record)
        for record in level.sort_values(_sort_columns_for_level(level)).to_dict(
            orient="records"
        )
    ]


def _sort_columns_for_level(level: pd.DataFrame) -> list[str]:
    candidate_columns = [
        "model",
        "validation_window",
        "cutoff",
        "horizon_step",
        "demand_volume_segment",
        "is_intermittent",
    ]
    return [
        column
        for column in candidate_columns
        if column in level.columns and level[column].notna().any()
    ]


def _json_safe_record(record: dict[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in record.items():
        if isinstance(value, pd.Timestamp):
            safe[key] = value.date().isoformat()
        elif (isinstance(value, float) and math.isnan(value)) or pd.isna(value):
            safe[key] = None
        else:
            safe[key] = value
    return safe
