"""Historical residual calibration for probabilistic backtests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from stockpilot.config import StockPilotConfig
from stockpilot.evaluation.backtesting import (
    BacktestValidationError,
    run_single_origin_backtest,
    validate_prepared_panel,
)
from stockpilot.evaluation.candidate_backtesting import configured_candidate_models
from stockpilot.evaluation.windows import ValidationWindow, calculate_rolling_windows
from stockpilot.forecasting.base import ForecastModel
from stockpilot.uncertainty.conformal import (
    ConformalCalibrationError,
    add_symmetric_interval_columns,
    finite_sample_conformal_quantile,
)
from stockpilot.uncertainty.validation import (
    CalibrationWindow,
    UncertaintyValidationError,
    calibration_windows_by_evaluation_cutoff,
    validate_calibration_temporal_separation,
)

REQUIRED_CANDIDATE_COLUMNS: tuple[str, ...] = (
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
)

CALIBRATION_SUMMARY_COLUMNS: tuple[str, ...] = (
    "evaluation_cutoff",
    "first_evaluation_target_date",
    "earliest_calibration_target_date",
    "latest_calibration_target_date",
    "model",
    "horizon_step",
    "nominal_level",
    "alpha",
    "residual_count",
    "available_residual_count",
    "minimum_residual_count",
    "residual_scope",
    "conformal_quantile",
    "fallback_used",
    "calibration_window_count",
    "calibration_cutoffs",
    "fallback_hierarchy",
    "quantile_rank",
    "quantile_probability",
    "quantile_method",
)


class CalibrationError(ValueError):
    """Raised when historical residual calibration cannot be completed."""


@dataclass(frozen=True)
class CalibrationResult:
    """Historical calibration residuals and metadata."""

    residuals: pd.DataFrame
    calibration_windows: dict[pd.Timestamp, tuple[CalibrationWindow, ...]]
    model_diagnostics: pd.DataFrame


def validation_windows_for_probabilistic_backtest(
    observations: pd.DataFrame,
    config: StockPilotConfig,
) -> tuple[ValidationWindow, ...]:
    """Return evaluation windows using the configured candidate model history needs."""
    models = configured_candidate_models(observations, config)
    return calculate_rolling_windows(
        observations["ds"].drop_duplicates(),
        config.forecasting,
        config.validation,
        max_required_history=_max_required_history(models),
    )


def generate_calibration_residuals(
    observations: pd.DataFrame,
    config: StockPilotConfig,
    evaluation_windows: tuple[ValidationWindow, ...],
) -> CalibrationResult:
    """Generate out-of-sample residuals strictly before each evaluation cutoff."""
    panel = validate_prepared_panel(observations)
    probe_models = configured_candidate_models(panel, config)
    max_required_history = _max_required_history(probe_models)
    windows_by_cutoff = calibration_windows_by_evaluation_cutoff(
        dates=panel["ds"].drop_duplicates(),
        evaluation_windows=evaluation_windows,
        uncertainty=config.uncertainty,
        max_required_history=max_required_history,
    )

    forecast_cache: dict[pd.Timestamp, pd.DataFrame] = {}
    diagnostic_frames: list[pd.DataFrame] = []
    residual_frames: list[pd.DataFrame] = []
    for evaluation_window in evaluation_windows:
        for calibration_window in windows_by_cutoff[evaluation_window.cutoff]:
            cached = forecast_cache.get(calibration_window.cutoff)
            if cached is None:
                models = configured_candidate_models(panel, config)
                window_forecasts = run_single_origin_backtest(
                    panel=panel,
                    window=calibration_window.to_validation_window(
                        evaluation_window.final_holdout_start,
                        evaluation_window.final_holdout_end,
                    ),
                    models=models,
                    horizon=config.uncertainty.calibration_horizon,
                )
                cached = window_forecasts.forecasts.copy()
                forecast_cache[calibration_window.cutoff] = cached
                diagnostic_frames.append(window_forecasts.model_diagnostics)

            residual_frame = cached.copy()
            residual_frame["validation_window"] = calibration_window.calibration_window
            residual_frame["evaluation_cutoff"] = evaluation_window.cutoff
            residual_frame["first_evaluation_target_date"] = (
                evaluation_window.validation_start
            )
            residual_frame["calibration_window"] = calibration_window.calibration_window
            residual_frame["calibration_cutoff"] = calibration_window.cutoff
            residual_frame["calibration_start"] = calibration_window.calibration_start
            residual_frame["calibration_end"] = calibration_window.calibration_end
            residual_frame["absolute_residual"] = (
                pd.to_numeric(residual_frame["y"], errors="raise").astype(float)
                - pd.to_numeric(
                    residual_frame["prediction"],
                    errors="raise",
                ).astype(float)
            ).abs()
            residual_frames.append(residual_frame)

    if not residual_frames:
        raise CalibrationError("no calibration residuals were generated")
    residuals = pd.concat(residual_frames, ignore_index=True).sort_values(
        ["evaluation_cutoff", "calibration_cutoff", "model", "unique_id", "ds"],
        ignore_index=True,
    )
    _validate_residual_temporal_separation(residuals, evaluation_windows)
    diagnostics = (
        pd.concat(diagnostic_frames, ignore_index=True)
        if diagnostic_frames
        else pd.DataFrame()
    )
    return CalibrationResult(
        residuals=residuals,
        calibration_windows=windows_by_cutoff,
        model_diagnostics=diagnostics,
    )


def build_calibration_summary(
    candidate_forecasts: pd.DataFrame,
    residuals: pd.DataFrame,
    config: StockPilotConfig,
) -> pd.DataFrame:
    """Build conformal quantiles by evaluation cutoff, model, horizon, and level."""
    candidates = validate_candidate_forecasts(candidate_forecasts, config)
    _validate_residual_input(residuals)
    records: list[dict[str, Any]] = []
    for cutoff in sorted(candidates["cutoff"].drop_duplicates()):
        cutoff_ts = pd.Timestamp(cutoff)
        cutoff_candidates = candidates.loc[candidates["cutoff"] == cutoff_ts]
        cutoff_residuals = residuals.loc[
            residuals["evaluation_cutoff"] == cutoff_ts
        ].copy()
        if cutoff_residuals.empty:
            raise CalibrationError(
                f"no calibration residuals available for cutoff {cutoff_ts.date()}"
            )
        for model in sorted(cutoff_candidates["model"].astype(str).unique()):
            model_residuals = cutoff_residuals.loc[
                cutoff_residuals["model"].astype(str) == model
            ]
            _validate_model_pool(model, model_residuals, config)
            for horizon_step in sorted(
                cutoff_candidates.loc[
                    cutoff_candidates["model"].astype(str) == model,
                    "horizon_step",
                ]
                .astype(int)
                .unique()
            ):
                horizon_residuals = model_residuals.loc[
                    model_residuals["horizon_step"].astype(int) == int(horizon_step)
                ]
                selected_residuals, fallback_used, residual_scope = (
                    _residuals_with_fallback(
                        model=model,
                        horizon_step=int(horizon_step),
                        horizon_residuals=horizon_residuals,
                        model_residuals=model_residuals,
                        config=config,
                    )
                )
                available_count = int(len(horizon_residuals))
                for nominal_level in config.uncertainty.nominal_levels:
                    quantile = finite_sample_conformal_quantile(
                        selected_residuals["absolute_residual"],
                        nominal_level=nominal_level,
                        quantile_method=config.uncertainty.quantile_method,
                    )
                    records.append(
                        _summary_record(
                            cutoff_candidates=cutoff_candidates,
                            selected_residuals=selected_residuals,
                            model=model,
                            horizon_step=int(horizon_step),
                            nominal_level=float(nominal_level),
                            available_count=available_count,
                            residual_scope=residual_scope,
                            fallback_used=fallback_used,
                            minimum_residual_count=(
                                config.uncertainty.minimum_residual_count
                            ),
                            quantile=quantile,
                        )
                    )

    summary = pd.DataFrame(records, columns=CALIBRATION_SUMMARY_COLUMNS)
    validate_calibration_temporal_separation(summary)
    return summary


def build_probabilistic_forecasts(
    candidate_forecasts: pd.DataFrame,
    calibration_summary: pd.DataFrame,
    config: StockPilotConfig,
) -> pd.DataFrame:
    """Attach 80% and 95% calibrated prediction intervals to candidate rows."""
    candidates = validate_candidate_forecasts(candidate_forecasts, config)
    probabilistic = add_symmetric_interval_columns(
        forecasts=candidates,
        calibration_summary=calibration_summary,
        nominal_levels=config.uncertainty.nominal_levels,
        lower_bound=config.uncertainty.lower_bound,
    )
    _validate_point_forecasts_unchanged(candidates, probabilistic)
    return probabilistic


def validate_candidate_forecasts(
    candidate_forecasts: pd.DataFrame,
    config: StockPilotConfig,
) -> pd.DataFrame:
    """Validate and normalize candidate forecast rows before interval calibration."""
    missing = sorted(set(REQUIRED_CANDIDATE_COLUMNS) - set(candidate_forecasts.columns))
    if missing:
        raise CalibrationError(f"candidate forecasts missing columns: {missing}")
    if candidate_forecasts.empty:
        raise CalibrationError("candidate forecast artifact is empty")
    candidates = candidate_forecasts.copy()
    candidates["ds"] = pd.to_datetime(candidates["ds"], errors="coerce")
    candidates["cutoff"] = pd.to_datetime(candidates["cutoff"], errors="coerce")
    if candidates["ds"].isna().any() or candidates["cutoff"].isna().any():
        raise CalibrationError("candidate forecasts contain invalid dates")
    candidates["horizon_step"] = pd.to_numeric(
        candidates["horizon_step"],
        errors="raise",
    ).astype("int64")
    candidates["prediction"] = pd.to_numeric(
        candidates["prediction"],
        errors="raise",
    ).astype(float)
    if candidates["prediction"].isna().any() or (candidates["prediction"] < 0).any():
        raise CalibrationError("candidate forecasts must be nonnegative and complete")
    if set(candidates["horizon_step"].unique()) != set(
        range(1, config.forecasting.horizon + 1)
    ):
        raise CalibrationError("candidate forecasts have unexpected horizon steps")
    if candidates.duplicated(
        subset=["unique_id", "ds", "cutoff", "horizon_step", "model"]
    ).any():
        raise CalibrationError("candidate forecasts contain duplicate model rows")
    if config.dataset.output_filename_prefix == "m5_demo" and len(candidates) != 5600:
        raise CalibrationError(
            "m5_demo probabilistic backtest must start from exactly 5,600 "
            "candidate forecast rows"
        )
    return candidates


def validate_candidate_matches_windows(
    candidate_forecasts: pd.DataFrame,
    evaluation_windows: tuple[ValidationWindow, ...],
) -> None:
    """Confirm candidate rows use the expected evaluation windows and no holdout."""
    candidates = candidate_forecasts.copy()
    candidates["ds"] = pd.to_datetime(candidates["ds"], errors="coerce")
    candidates["cutoff"] = pd.to_datetime(candidates["cutoff"], errors="coerce")
    expected_cutoffs = {window.cutoff for window in evaluation_windows}
    actual_cutoffs = set(candidates["cutoff"].drop_duplicates())
    if actual_cutoffs != expected_cutoffs:
        raise CalibrationError(
            f"candidate cutoffs {sorted(actual_cutoffs)} do not match expected "
            f"cutoffs {sorted(expected_cutoffs)}"
        )
    final_holdout_start = evaluation_windows[0].final_holdout_start
    if (candidates["ds"] >= final_holdout_start).any():
        raise CalibrationError("candidate forecasts include final holdout dates")


def _residuals_with_fallback(
    *,
    model: str,
    horizon_step: int,
    horizon_residuals: pd.DataFrame,
    model_residuals: pd.DataFrame,
    config: StockPilotConfig,
) -> tuple[pd.DataFrame, bool, str]:
    minimum = config.uncertainty.minimum_residual_count
    if len(horizon_residuals) >= minimum:
        return horizon_residuals, False, "model_horizon_step"
    if config.uncertainty.insufficient_residual_policy != "model_pooled_fallback":
        raise CalibrationError(
            "unsupported insufficient residual policy: "
            f"{config.uncertainty.insufficient_residual_policy}"
        )
    if len(model_residuals) >= minimum:
        return model_residuals, True, "model_all_horizon_steps"
    raise CalibrationError(
        "insufficient calibration residuals for "
        f"model={model}, horizon_step={horizon_step}; "
        f"horizon_count={len(horizon_residuals)}, model_pooled_count="
        f"{len(model_residuals)}, minimum={minimum}"
    )


def _validate_model_pool(
    model: str,
    model_residuals: pd.DataFrame,
    config: StockPilotConfig,
) -> None:
    if len(model_residuals) < config.uncertainty.minimum_residual_count:
        raise CalibrationError(
            f"model {model} has insufficient pooled residuals: "
            f"{len(model_residuals)} < {config.uncertainty.minimum_residual_count}"
        )


def _summary_record(
    *,
    cutoff_candidates: pd.DataFrame,
    selected_residuals: pd.DataFrame,
    model: str,
    horizon_step: int,
    nominal_level: float,
    available_count: int,
    residual_scope: str,
    fallback_used: bool,
    minimum_residual_count: int,
    quantile: Any,
) -> dict[str, Any]:
    cutoff = pd.Timestamp(cutoff_candidates["cutoff"].iloc[0])
    first_evaluation_target = pd.Timestamp(cutoff_candidates["ds"].min())
    earliest_target = pd.Timestamp(selected_residuals["ds"].min())
    latest_target = pd.Timestamp(selected_residuals["ds"].max())
    calibration_cutoffs = [
        pd.Timestamp(value).date().isoformat()
        for value in sorted(selected_residuals["calibration_cutoff"].unique())
    ]
    return {
        "evaluation_cutoff": cutoff,
        "first_evaluation_target_date": first_evaluation_target,
        "earliest_calibration_target_date": earliest_target,
        "latest_calibration_target_date": latest_target,
        "model": model,
        "horizon_step": horizon_step,
        "nominal_level": float(nominal_level),
        "alpha": float(1.0 - nominal_level),
        "residual_count": int(quantile.residual_count),
        "available_residual_count": available_count,
        "minimum_residual_count": minimum_residual_count,
        "residual_scope": residual_scope,
        "conformal_quantile": float(quantile.value),
        "fallback_used": bool(fallback_used),
        "calibration_window_count": int(
            selected_residuals["calibration_cutoff"].nunique()
        ),
        "calibration_cutoffs": calibration_cutoffs,
        "fallback_hierarchy": [
            "model_horizon_step",
            "model_all_horizon_steps",
            "fail_if_model_pool_insufficient",
        ],
        "quantile_rank": int(quantile.rank),
        "quantile_probability": float(quantile.quantile_probability),
        "quantile_method": str(quantile.quantile_method),
    }


def _validate_residual_input(residuals: pd.DataFrame) -> None:
    required = {
        "evaluation_cutoff",
        "calibration_cutoff",
        "ds",
        "model",
        "horizon_step",
        "absolute_residual",
    }
    missing = sorted(required - set(residuals.columns))
    if missing:
        raise CalibrationError(f"calibration residuals missing columns: {missing}")
    if residuals.empty:
        raise CalibrationError("calibration residuals are empty")
    residual_values = pd.to_numeric(
        residuals["absolute_residual"],
        errors="raise",
    ).astype(float)
    if residual_values.isna().any() or (residual_values < 0).any():
        raise CalibrationError("calibration residuals must be nonnegative")


def _validate_residual_temporal_separation(
    residuals: pd.DataFrame,
    evaluation_windows: tuple[ValidationWindow, ...],
) -> None:
    first_target_by_cutoff = {
        window.cutoff: window.validation_start for window in evaluation_windows
    }
    final_holdout_start = evaluation_windows[0].final_holdout_start
    residual_dates = pd.to_datetime(residuals["ds"], errors="coerce")
    if residual_dates.isna().any():
        raise CalibrationError("calibration residuals contain invalid target dates")
    if (residual_dates >= final_holdout_start).any():
        raise CalibrationError("calibration residuals include final holdout dates")
    for cutoff, group in residuals.groupby("evaluation_cutoff", sort=True):
        evaluation_cutoff = pd.Timestamp(cutoff)
        first_target = first_target_by_cutoff.get(evaluation_cutoff)
        if first_target is None:
            raise CalibrationError(
                f"residuals reference unknown evaluation cutoff {evaluation_cutoff}"
            )
        if (pd.to_datetime(group["ds"], errors="raise") >= first_target).any():
            raise CalibrationError(
                "calibration residuals overlap evaluation target dates"
            )
        if (pd.to_datetime(group["ds"], errors="raise") >= evaluation_cutoff).any():
            raise CalibrationError(
                "calibration residuals must end before evaluation cutoff"
            )


def _validate_point_forecasts_unchanged(
    candidate_forecasts: pd.DataFrame,
    probabilistic_forecasts: pd.DataFrame,
) -> None:
    key_columns = ["unique_id", "ds", "cutoff", "horizon_step", "model"]
    before = candidate_forecasts.sort_values(key_columns).reset_index(drop=True)
    after = probabilistic_forecasts.sort_values(key_columns).reset_index(drop=True)
    try:
        pd.testing.assert_series_equal(
            before["prediction"],
            after["prediction"],
            check_names=False,
        )
    except AssertionError as exc:
        raise CalibrationError(
            "probabilistic interval construction changed point forecasts"
        ) from exc


def _max_required_history(models: tuple[ForecastModel, ...]) -> int:
    if not models:
        raise CalibrationError("at least one candidate model is required")
    return max(model.required_history_length for model in models)


def wrap_validation_error(exc: Exception) -> CalibrationError:
    """Convert shared validation errors into calibration-domain errors."""
    if isinstance(
        exc,
        (
            BacktestValidationError,
            ConformalCalibrationError,
            UncertaintyValidationError,
        ),
    ):
        return CalibrationError(str(exc))
    return CalibrationError(f"calibration failed: {exc}")
