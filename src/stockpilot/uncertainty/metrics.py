"""Prediction-interval evaluation metrics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from stockpilot.uncertainty.conformal import level_label

INTERVAL_METRIC_COLUMNS: tuple[str, ...] = (
    "aggregation_level",
    "model",
    "nominal_level",
    "alpha",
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
    "empirical_coverage",
    "coverage_gap",
    "mean_interval_width",
    "median_interval_width",
    "interval_score",
    "lower_miss_rate",
    "upper_miss_rate",
    "lower_bound_clipping_rate",
)

INTERVAL_METRIC_DEFINITIONS: dict[str, str] = {
    "empirical_coverage": "mean(lower <= y <= upper)",
    "coverage_gap": "empirical_coverage - nominal_level",
    "mean_interval_width": "mean(upper - lower)",
    "median_interval_width": "median(upper - lower)",
    "interval_score": (
        "(upper - lower) + (2 / alpha) * (lower - y) when y < lower "
        "+ (2 / alpha) * (y - upper) when y > upper"
    ),
    "lower_miss_rate": "mean(y < lower)",
    "upper_miss_rate": "mean(y > upper)",
    "lower_bound_clipping_rate": "mean(raw_lower < configured lower_bound)",
}


class IntervalMetricError(ValueError):
    """Raised when prediction-interval metrics cannot be computed."""


def compute_all_interval_metrics(
    probabilistic_forecasts: pd.DataFrame,
    nominal_levels: tuple[float, ...],
) -> pd.DataFrame:
    """Compute all interval metrics from probabilistic forecast rows."""
    frames: list[pd.DataFrame] = []
    for nominal_level in nominal_levels:
        frames.extend(
            [
                compute_interval_group_metrics(
                    probabilistic_forecasts,
                    nominal_level,
                    "overall",
                    ("model",),
                ),
                compute_interval_group_metrics(
                    probabilistic_forecasts,
                    nominal_level,
                    "validation_window",
                    ("model", "validation_window", "cutoff"),
                ),
                compute_interval_group_metrics(
                    probabilistic_forecasts,
                    nominal_level,
                    "horizon_step",
                    ("model", "horizon_step"),
                ),
                compute_interval_group_metrics(
                    probabilistic_forecasts,
                    nominal_level,
                    "series",
                    ("model", "unique_id"),
                ),
                compute_interval_group_metrics(
                    probabilistic_forecasts,
                    nominal_level,
                    "store",
                    ("model", "store_id"),
                ),
                compute_interval_group_metrics(
                    probabilistic_forecasts,
                    nominal_level,
                    "department",
                    ("model", "dept_id"),
                ),
                compute_interval_group_metrics(
                    probabilistic_forecasts,
                    nominal_level,
                    "category",
                    ("model", "cat_id"),
                ),
                compute_interval_group_metrics(
                    probabilistic_forecasts,
                    nominal_level,
                    "demand_volume_segment",
                    ("model", "demand_volume_segment"),
                ),
                compute_interval_group_metrics(
                    probabilistic_forecasts,
                    nominal_level,
                    "intermittent_status",
                    ("model", "is_intermittent"),
                ),
            ]
        )
    metrics = pd.concat(frames, ignore_index=True)
    return metrics[list(INTERVAL_METRIC_COLUMNS)]


def compute_interval_group_metrics(
    rows: pd.DataFrame,
    nominal_level: float,
    aggregation_level: str,
    group_columns: Sequence[str],
) -> pd.DataFrame:
    """Compute interval metrics for one nominal level and aggregation."""
    _validate_metric_input(rows, nominal_level, group_columns)
    records: list[dict[str, object]] = []
    grouped = rows.groupby(list(group_columns), dropna=False, sort=True)
    for group_key, group in grouped:
        record = _empty_record(aggregation_level, nominal_level)
        for column, value in zip(
            group_columns,
            _normalize_group_key(group_key, len(group_columns)),
            strict=True,
        ):
            record[column] = _json_safe_dimension_value(value)
        record.update(_interval_metric_record(group, nominal_level))
        records.append(record)
    return pd.DataFrame(records, columns=INTERVAL_METRIC_COLUMNS)


def interval_metric_definitions() -> dict[str, str]:
    """Return interval metric formulas used in artifacts and Streamlit labels."""
    return dict(INTERVAL_METRIC_DEFINITIONS)


def interval_metrics_summary(metrics: pd.DataFrame) -> dict[str, Any]:
    """Build a compact deterministic JSON summary for interval metrics."""
    return {
        "metric_definitions": interval_metric_definitions(),
        "prediction_interval_statement": (
            "Intervals describe uncertainty in future demand outcomes; they are "
            "not confidence intervals for a mean forecast."
        ),
        "coverage_gap_interpretation": (
            "Positive coverage gap means overcoverage; negative coverage gap "
            "means undercoverage."
        ),
        "overall": _records_for_level(metrics, "overall"),
        "by_validation_window": _records_for_level(metrics, "validation_window"),
        "by_horizon_step": _records_for_level(metrics, "horizon_step"),
        "by_demand_volume_segment": _records_for_level(
            metrics,
            "demand_volume_segment",
        ),
        "by_intermittent_status": _records_for_level(metrics, "intermittent_status"),
    }


def _validate_metric_input(
    rows: pd.DataFrame,
    nominal_level: float,
    group_columns: Sequence[str],
) -> None:
    label = level_label(nominal_level)
    required = {
        "model",
        "y",
        f"raw_lower_{label}",
        f"lower_{label}",
        f"upper_{label}",
        f"interval_width_{label}",
        f"lower_bound_was_clipped_{label}",
        *group_columns,
    }
    missing = sorted(required - set(rows.columns))
    if missing:
        raise IntervalMetricError(
            f"probabilistic forecast rows missing columns: {missing}"
        )
    if rows.empty:
        raise IntervalMetricError("cannot compute interval metrics for empty rows")


def _empty_record(
    aggregation_level: str,
    nominal_level: float,
) -> dict[str, object]:
    record: dict[str, object] = {column: None for column in INTERVAL_METRIC_COLUMNS}
    record["aggregation_level"] = aggregation_level
    record["nominal_level"] = float(nominal_level)
    record["alpha"] = float(1.0 - nominal_level)
    return record


def _interval_metric_record(
    group: pd.DataFrame,
    nominal_level: float,
) -> dict[str, object]:
    label = level_label(nominal_level)
    actual = pd.to_numeric(group["y"], errors="raise").astype(float)
    lower = pd.to_numeric(group[f"lower_{label}"], errors="raise").astype(float)
    upper = pd.to_numeric(group[f"upper_{label}"], errors="raise").astype(float)
    raw_lower = pd.to_numeric(
        group[f"raw_lower_{label}"],
        errors="raise",
    ).astype(float)
    width = pd.to_numeric(
        group[f"interval_width_{label}"],
        errors="raise",
    ).astype(float)
    clipped = group[f"lower_bound_was_clipped_{label}"].astype(bool)
    if (upper < lower).any():
        raise IntervalMetricError("upper interval bound is below lower bound")
    alpha = float(1.0 - nominal_level)
    lower_miss = actual < lower
    upper_miss = actual > upper
    coverage = (~(lower_miss | upper_miss)).astype(float)
    score = width.copy()
    score = score + lower_miss.astype(float) * ((2.0 / alpha) * (lower - actual))
    score = score + upper_miss.astype(float) * ((2.0 / alpha) * (actual - upper))
    return {
        "observation_count": int(len(group)),
        "empirical_coverage": float(coverage.mean()),
        "coverage_gap": float(coverage.mean() - nominal_level),
        "mean_interval_width": float(width.mean()),
        "median_interval_width": float(width.median()),
        "interval_score": float(score.mean()),
        "lower_miss_rate": float(lower_miss.mean()),
        "upper_miss_rate": float(upper_miss.mean()),
        "lower_bound_clipping_rate": float((raw_lower < 0).mean())
        if clipped.any()
        else float((raw_lower < 0).mean()),
    }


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
    metrics: pd.DataFrame,
    aggregation_level: str,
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
        "nominal_level",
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
        elif pd.isna(value):
            safe[key] = None
        else:
            safe[key] = value
    return safe
