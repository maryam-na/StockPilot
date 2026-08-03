"""Rolling-origin backtesting for precomputed prepared panels."""

from __future__ import annotations

import math
import time
from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

from stockpilot.config import StockPilotConfig
from stockpilot.data.schemas import CANONICAL_OBSERVATION_COLUMNS
from stockpilot.evaluation.metrics import compute_all_metrics
from stockpilot.evaluation.segmentation import classify_training_segments
from stockpilot.evaluation.windows import ValidationWindow, calculate_rolling_windows
from stockpilot.forecasting.base import FORECAST_COLUMNS, ForecastModel
from stockpilot.forecasting.diagnostics import (
    DIAGNOSTIC_COLUMNS,
    empty_diagnostics_frame,
    model_diagnostic_record,
)

BACKTEST_FORECAST_COLUMNS: tuple[str, ...] = (
    "unique_id",
    "ds",
    "cutoff",
    "validation_window",
    "horizon_step",
    "model",
    "prediction",
    "y",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "sell_price",
    "is_price_available",
    "demand_volume_segment",
    "is_intermittent",
    "raw_prediction",
    "prediction_was_clipped",
    "forecast_sell_price",
    "price_was_available_at_cutoff",
    "forecast_sell_price_missing",
    "days_since_last_known_price",
)


class BacktestValidationError(ValueError):
    """Raised when a backtest would violate data or validation constraints."""


@dataclass(frozen=True)
class BacktestResult:
    """Outputs from a rolling-origin backtest."""

    forecasts: pd.DataFrame
    metrics: pd.DataFrame
    series_segments: pd.DataFrame
    windows: tuple[ValidationWindow, ...]
    expected_forecast_row_count: int
    final_holdout_start: pd.Timestamp
    final_holdout_end: pd.Timestamp
    model_diagnostics: pd.DataFrame


@dataclass(frozen=True)
class SingleWindowBacktestResult:
    """Forecasts, segments, and diagnostics for one origin."""

    forecasts: pd.DataFrame
    series_segments: pd.DataFrame
    model_diagnostics: pd.DataFrame


def run_backtest(
    observations: pd.DataFrame,
    config: StockPilotConfig,
    models: Iterable[ForecastModel],
) -> BacktestResult:
    """Run leakage-safe rolling-origin validation for a set of forecast models."""
    panel = validate_prepared_panel(observations)
    model_tuple = tuple(models)
    if not model_tuple:
        raise BacktestValidationError("at least one model is required")

    max_required_history = max(model.required_history_length for model in model_tuple)
    windows = calculate_rolling_windows(
        panel["ds"].drop_duplicates(),
        config.forecasting,
        config.validation,
        max_required_history=max_required_history,
    )

    series_count = int(panel["unique_id"].nunique())
    expected_rows = (
        series_count * len(windows) * config.forecasting.horizon * len(model_tuple)
    )

    forecast_frames: list[pd.DataFrame] = []
    segment_frames: list[pd.DataFrame] = []
    diagnostic_frames: list[pd.DataFrame] = []
    for window in windows:
        window_result = run_single_origin_backtest(
            panel=panel,
            window=window,
            models=model_tuple,
            horizon=config.forecasting.horizon,
        )
        forecast_frames.append(window_result.forecasts)
        segment_frames.append(window_result.series_segments)
        diagnostic_frames.append(window_result.model_diagnostics)

    backtest_forecasts = pd.concat(forecast_frames, ignore_index=True)
    if len(backtest_forecasts) != expected_rows:
        raise BacktestValidationError(
            "forecast row count mismatch: "
            f"expected {expected_rows}, found {len(backtest_forecasts)}"
        )
    final_holdout_start = windows[0].final_holdout_start
    final_holdout_end = windows[0].final_holdout_end
    if (backtest_forecasts["ds"] >= final_holdout_start).any():
        raise BacktestValidationError(
            "validation forecasts include final holdout dates"
        )

    metrics = compute_all_metrics(backtest_forecasts)
    all_segments = pd.concat(segment_frames, ignore_index=True)
    diagnostics = (
        pd.concat(diagnostic_frames, ignore_index=True)
        if diagnostic_frames
        else empty_diagnostics_frame()
    )
    return BacktestResult(
        forecasts=backtest_forecasts,
        metrics=metrics,
        series_segments=all_segments,
        windows=windows,
        expected_forecast_row_count=expected_rows,
        final_holdout_start=final_holdout_start,
        final_holdout_end=final_holdout_end,
        model_diagnostics=diagnostics,
    )


def run_single_origin_backtest(
    panel: pd.DataFrame,
    window: ValidationWindow,
    models: Iterable[ForecastModel],
    horizon: int,
    frequency: str = "D",
) -> SingleWindowBacktestResult:
    """Run all models for one origin using the standard backtest row contract."""
    model_tuple = tuple(models)
    if not model_tuple:
        raise BacktestValidationError("at least one model is required")
    if horizon <= 0:
        raise BacktestValidationError("forecast horizon must be positive")

    series_ids = tuple(panel["unique_id"].drop_duplicates().astype(str))
    series_count = len(series_ids)
    history = panel.loc[panel["ds"] <= window.cutoff].copy()
    actuals = panel.loc[
        (panel["ds"] >= window.validation_start)
        & (panel["ds"] <= window.validation_end)
    ].copy()
    expected_actual_rows = series_count * horizon
    if len(actuals) != expected_actual_rows:
        raise BacktestValidationError(
            "validation actual row count mismatch: "
            f"expected {expected_actual_rows}, found {len(actuals)}"
        )

    segments = classify_training_segments(history, window.cutoff)
    segments["validation_window"] = window.validation_window
    segments["validation_start"] = window.validation_start
    segments["validation_end"] = window.validation_end

    forecast_frames: list[pd.DataFrame] = []
    diagnostic_records: list[dict[str, object]] = []
    for model in model_tuple:
        started_at = time.perf_counter()
        forecasts = model.predict(
            history=history,
            cutoff=window.cutoff,
            horizon=horizon,
            frequency=frequency,
        )
        runtime_seconds = time.perf_counter() - started_at
        forecasts = _validate_forecast_frame(
            forecasts,
            model_name=model.name,
            series_ids=series_ids,
            window=window,
            horizon=horizon,
        )
        forecast_frames.append(
            _attach_actuals_and_metadata(forecasts, actuals, segments, window)
        )
        diagnostic_records.append(
            model_diagnostic_record(
                model_name=model.name,
                validation_window=window.validation_window,
                cutoff=window.cutoff,
                runtime_seconds=runtime_seconds,
                forecast_row_count=len(forecasts),
                model_diagnostics=_model_diagnostics_or_default(
                    model,
                    series_count=series_count,
                ),
            )
        )

    return SingleWindowBacktestResult(
        forecasts=pd.concat(forecast_frames, ignore_index=True),
        series_segments=segments.copy(),
        model_diagnostics=pd.DataFrame(
            diagnostic_records,
            columns=DIAGNOSTIC_COLUMNS,
        ),
    )


def validate_prepared_panel(observations: pd.DataFrame) -> pd.DataFrame:
    """Validate the prepared panel before it is used for backtesting."""
    required_columns = set(CANONICAL_OBSERVATION_COLUMNS)
    missing = sorted(required_columns - set(observations.columns))
    if missing:
        raise BacktestValidationError(
            f"prepared observations missing columns: {missing}"
        )
    if observations.empty:
        raise BacktestValidationError("prepared observations are empty")

    panel = observations.copy()
    panel["ds"] = pd.to_datetime(panel["ds"], errors="coerce")
    if panel["ds"].isna().any():
        raise BacktestValidationError("prepared observations contain invalid ds values")
    if panel["y"].isna().any():
        raise BacktestValidationError("prepared observations contain missing y values")
    panel["y"] = pd.to_numeric(panel["y"], errors="raise")
    if (panel["y"] < 0).any():
        raise BacktestValidationError("prepared observations contain negative y values")
    if panel.duplicated(subset=["unique_id", "ds"]).any():
        raise BacktestValidationError(
            "prepared observations contain duplicate unique_id and ds rows"
        )
    if not _is_sorted_within_series(panel):
        raise BacktestValidationError(
            "prepared observations must be sorted by series date"
        )
    _validate_balanced_daily_panel(panel)
    return panel


def _validate_forecast_frame(
    forecasts: pd.DataFrame,
    model_name: str,
    series_ids: tuple[str, ...],
    window: ValidationWindow,
    horizon: int,
) -> pd.DataFrame:
    missing = sorted(set(FORECAST_COLUMNS) - set(forecasts.columns))
    if missing:
        raise BacktestValidationError(
            f"{model_name} forecast missing columns: {missing}"
        )
    forecast_frame = forecasts.copy()
    forecast_frame["ds"] = pd.to_datetime(forecast_frame["ds"], errors="coerce")
    forecast_frame["cutoff"] = pd.to_datetime(
        forecast_frame["cutoff"],
        errors="coerce",
    )
    if forecast_frame["ds"].isna().any() or forecast_frame["cutoff"].isna().any():
        raise BacktestValidationError(f"{model_name} forecast contains invalid dates")
    if (forecast_frame["ds"] <= window.cutoff).any():
        raise BacktestValidationError(f"{model_name} forecast dates must exceed cutoff")
    if set(forecast_frame["unique_id"].astype(str)) != set(series_ids):
        raise BacktestValidationError(f"{model_name} forecast series IDs mismatch")
    if forecast_frame.duplicated(subset=["unique_id", "ds"]).any():
        raise BacktestValidationError(f"{model_name} forecast has duplicate dates")
    if set(forecast_frame["horizon_step"].astype(int)) != set(range(1, horizon + 1)):
        raise BacktestValidationError(f"{model_name} forecast horizon steps mismatch")
    if set(forecast_frame["model"].astype(str)) != {model_name}:
        raise BacktestValidationError(f"{model_name} forecast model name mismatch")
    if set(forecast_frame["cutoff"]) != {window.cutoff}:
        raise BacktestValidationError(f"{model_name} forecast cutoff mismatch")

    expected_dates = pd.date_range(
        window.validation_start,
        window.validation_end,
        freq="D",
    )
    if set(forecast_frame["ds"]) != set(expected_dates):
        raise BacktestValidationError(f"{model_name} forecast target dates mismatch")
    expected_rows = len(series_ids) * horizon
    if len(forecast_frame) != expected_rows:
        raise BacktestValidationError(
            f"{model_name} forecast row count mismatch: "
            f"expected {expected_rows}, found {len(forecast_frame)}"
        )

    predictions = pd.to_numeric(forecast_frame["prediction"], errors="coerce")
    if predictions.isna().any() or not predictions.map(math.isfinite).all():
        raise BacktestValidationError(f"{model_name} forecast has non-finite values")
    if (predictions < 0).any():
        raise BacktestValidationError(f"{model_name} forecast has negative values")
    forecast_frame["prediction"] = predictions.astype(float)
    forecast_frame["horizon_step"] = forecast_frame["horizon_step"].astype("int64")
    preserved_columns = [
        column
        for column in (
            "raw_prediction",
            "prediction_was_clipped",
            "forecast_sell_price",
            "price_was_available_at_cutoff",
            "forecast_sell_price_missing",
            "days_since_last_known_price",
        )
        if column in forecast_frame.columns
    ]
    return forecast_frame[list((*FORECAST_COLUMNS, *preserved_columns))]


def _attach_actuals_and_metadata(
    forecasts: pd.DataFrame,
    actuals: pd.DataFrame,
    segments: pd.DataFrame,
    window: ValidationWindow,
) -> pd.DataFrame:
    metadata_columns = [
        "unique_id",
        "ds",
        "y",
        "item_id",
        "dept_id",
        "cat_id",
        "store_id",
        "state_id",
        "sell_price",
        "is_price_available",
    ]
    merged = forecasts.merge(
        actuals[metadata_columns],
        on=["unique_id", "ds"],
        how="left",
        validate="one_to_one",
    )
    if merged["y"].isna().any():
        raise BacktestValidationError("forecast rows are missing validation actuals")
    merged = merged.merge(
        segments[
            [
                "unique_id",
                "cutoff",
                "demand_volume_segment",
                "is_intermittent",
            ]
        ],
        on=["unique_id", "cutoff"],
        how="left",
        validate="many_to_one",
    )
    if merged["demand_volume_segment"].isna().any():
        raise BacktestValidationError("forecast rows are missing demand segments")
    merged["validation_window"] = window.validation_window
    merged = _ensure_optional_diagnostic_columns(merged)
    return merged[list(BACKTEST_FORECAST_COLUMNS)].sort_values(
        ["model", "unique_id", "ds"],
        ignore_index=True,
    )


def _ensure_optional_diagnostic_columns(forecasts: pd.DataFrame) -> pd.DataFrame:
    with_diagnostics = forecasts.copy()
    if "raw_prediction" not in with_diagnostics.columns:
        with_diagnostics["raw_prediction"] = with_diagnostics["prediction"]
    if "prediction_was_clipped" not in with_diagnostics.columns:
        with_diagnostics["prediction_was_clipped"] = False
    for column in (
        "forecast_sell_price",
        "price_was_available_at_cutoff",
        "forecast_sell_price_missing",
        "days_since_last_known_price",
    ):
        if column not in with_diagnostics.columns:
            with_diagnostics[column] = float("nan")
    with_diagnostics["raw_prediction"] = pd.to_numeric(
        with_diagnostics["raw_prediction"],
        errors="coerce",
    ).astype("float64")
    with_diagnostics["prediction_was_clipped"] = (
        with_diagnostics["prediction_was_clipped"].fillna(False).astype(bool)
    )
    with_diagnostics["forecast_sell_price"] = pd.to_numeric(
        with_diagnostics["forecast_sell_price"],
        errors="coerce",
    ).astype("float64")
    with_diagnostics["forecast_sell_price_missing"] = pd.to_numeric(
        with_diagnostics["forecast_sell_price_missing"],
        errors="coerce",
    ).astype("float64")
    with_diagnostics["days_since_last_known_price"] = pd.to_numeric(
        with_diagnostics["days_since_last_known_price"],
        errors="coerce",
    ).astype("float64")
    with_diagnostics["price_was_available_at_cutoff"] = with_diagnostics[
        "price_was_available_at_cutoff"
    ].astype("boolean")
    return with_diagnostics


def _model_diagnostics_or_default(
    model: ForecastModel,
    series_count: int,
) -> dict[str, object]:
    diagnostics = getattr(model, "last_diagnostics", None)
    if isinstance(diagnostics, dict):
        return diagnostics
    return {
        "fitted_series_count": series_count,
        "failed_series_count": 0,
        "clipped_prediction_count": 0,
        "negative_raw_prediction_count": 0,
        "failure_details": [],
    }


def _validate_balanced_daily_panel(panel: pd.DataFrame) -> None:
    all_dates = pd.DatetimeIndex(panel["ds"].drop_duplicates()).sort_values()
    expected_dates = pd.date_range(all_dates.min(), all_dates.max(), freq="D")
    if len(expected_dates) != len(all_dates) or not (expected_dates == all_dates).all():
        raise BacktestValidationError(
            "prepared observations must contain contiguous daily dates"
        )

    expected_count = len(all_dates)
    grouped = panel.groupby("unique_id", sort=True)["ds"]
    summary = grouped.agg(["count", "min", "max"])
    unbalanced = summary[
        (summary["count"] != expected_count)
        | (summary["min"] != all_dates.min())
        | (summary["max"] != all_dates.max())
    ]
    if not unbalanced.empty:
        raise BacktestValidationError("prepared observations panel is unbalanced")


def _is_sorted_within_series(panel: pd.DataFrame) -> bool:
    for _, group in panel.groupby("unique_id", sort=False):
        if not group["ds"].is_monotonic_increasing:
            return False
    return True
