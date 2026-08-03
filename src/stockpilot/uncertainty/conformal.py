"""Symmetric split-conformal interval construction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import pandas as pd


class ConformalCalibrationError(ValueError):
    """Raised when conformal intervals cannot be calibrated safely."""


@dataclass(frozen=True)
class ConformalQuantile:
    """Finite-sample conformal quantile metadata."""

    value: float
    residual_count: int
    nominal_level: float
    rank: int
    quantile_probability: float
    quantile_method: str


def finite_sample_conformal_quantile(
    residuals: pd.Series,
    nominal_level: float,
    quantile_method: str = "higher",
) -> ConformalQuantile:
    """Return the finite-sample split-conformal absolute-residual quantile."""
    if quantile_method != "higher":
        raise ConformalCalibrationError("only quantile_method='higher' is supported")
    if nominal_level <= 0 or nominal_level >= 1:
        raise ConformalCalibrationError("nominal_level must be in (0, 1)")

    numeric = pd.to_numeric(residuals, errors="coerce").dropna().astype(float)
    if numeric.empty:
        raise ConformalCalibrationError("at least one residual is required")
    if (numeric < 0).any() or not numeric.map(math.isfinite).all():
        raise ConformalCalibrationError("residuals must be finite and nonnegative")

    ordered = numeric.sort_values(kind="mergesort").reset_index(drop=True)
    residual_count = int(len(ordered))
    rank = min(
        residual_count,
        max(1, int(math.ceil((residual_count + 1) * nominal_level))),
    )
    return ConformalQuantile(
        value=float(ordered.iloc[rank - 1]),
        residual_count=residual_count,
        nominal_level=float(nominal_level),
        rank=rank,
        quantile_probability=float(rank / residual_count),
        quantile_method=quantile_method,
    )


def level_label(nominal_level: float) -> str:
    """Return the integer percentage suffix used in interval column names."""
    label = round(float(nominal_level) * 100)
    return str(int(label))


def add_symmetric_interval_columns(
    forecasts: pd.DataFrame,
    calibration_summary: pd.DataFrame,
    nominal_levels: tuple[float, ...],
    lower_bound: float,
) -> pd.DataFrame:
    """Apply calibrated symmetric conformal bounds to candidate forecast rows."""
    _validate_forecast_rows(forecasts)
    _validate_summary_rows(calibration_summary)
    output = forecasts.copy()
    output["cutoff"] = pd.to_datetime(output["cutoff"], errors="coerce")
    output["ds"] = pd.to_datetime(output["ds"], errors="coerce")
    output["prediction"] = pd.to_numeric(output["prediction"], errors="raise").astype(
        float
    )

    for nominal_level in nominal_levels:
        label = level_label(nominal_level)
        level_summary = calibration_summary.loc[
            calibration_summary["nominal_level"].astype(float) == float(nominal_level)
        ].copy()
        if level_summary.empty:
            raise ConformalCalibrationError(
                f"missing calibration summary for level {nominal_level}"
            )
        level_summary["evaluation_cutoff"] = pd.to_datetime(
            level_summary["evaluation_cutoff"],
            errors="coerce",
        )
        merge_columns = [
            "evaluation_cutoff",
            "model",
            "horizon_step",
            "conformal_quantile",
            "residual_count",
            "residual_scope",
        ]
        merged = output.merge(
            level_summary[merge_columns],
            left_on=["cutoff", "model", "horizon_step"],
            right_on=["evaluation_cutoff", "model", "horizon_step"],
            how="left",
            validate="many_to_one",
        )
        if merged["conformal_quantile"].isna().any():
            raise ConformalCalibrationError(
                f"missing conformal quantile for level {nominal_level}"
            )

        quantile = pd.to_numeric(
            merged["conformal_quantile"],
            errors="raise",
        ).astype(float)
        raw_lower = output["prediction"] - quantile
        raw_upper = output["prediction"] + quantile
        lower = raw_lower.clip(lower=lower_bound)
        upper = pd.concat([lower, raw_upper], axis=1).max(axis=1)

        output[f"raw_lower_{label}"] = raw_lower.astype(float)
        output[f"lower_{label}"] = lower.astype(float)
        output[f"upper_{label}"] = upper.astype(float)
        output[f"interval_width_{label}"] = (upper - lower).astype(float)
        output[f"calibration_sample_count_{label}"] = pd.to_numeric(
            merged["residual_count"],
            errors="raise",
        ).astype("int64")
        output[f"calibration_scope_{label}"] = merged["residual_scope"].astype(str)
        output[f"lower_bound_was_clipped_{label}"] = (raw_lower < lower_bound).astype(
            bool
        )

    _validate_interval_ordering(output, nominal_levels)
    return output


def _validate_forecast_rows(forecasts: pd.DataFrame) -> None:
    required = {
        "unique_id",
        "ds",
        "cutoff",
        "horizon_step",
        "model",
        "prediction",
    }
    missing = sorted(required - set(forecasts.columns))
    if missing:
        raise ConformalCalibrationError(f"forecast rows missing columns: {missing}")
    if forecasts.empty:
        raise ConformalCalibrationError("forecast rows are empty")


def _validate_summary_rows(calibration_summary: pd.DataFrame) -> None:
    required = {
        "evaluation_cutoff",
        "model",
        "horizon_step",
        "nominal_level",
        "conformal_quantile",
        "residual_count",
        "residual_scope",
    }
    missing = sorted(required - set(calibration_summary.columns))
    if missing:
        raise ConformalCalibrationError(
            f"calibration summary missing columns: {missing}"
        )
    if calibration_summary.empty:
        raise ConformalCalibrationError("calibration summary is empty")


def _validate_interval_ordering(
    forecasts: pd.DataFrame,
    nominal_levels: tuple[float, ...],
) -> None:
    for nominal_level in nominal_levels:
        label = level_label(nominal_level)
        if (forecasts[f"lower_{label}"] > forecasts["prediction"]).any():
            raise ConformalCalibrationError(
                f"lower_{label} exceeds point forecast for at least one row"
            )
        if (forecasts[f"upper_{label}"] < forecasts["prediction"]).any():
            raise ConformalCalibrationError(
                f"upper_{label} is below point forecast for at least one row"
            )
        if (forecasts[f"upper_{label}"] < forecasts[f"lower_{label}"]).any():
            raise ConformalCalibrationError(
                f"upper_{label} is below lower_{label} for at least one row"
            )
    if len(nominal_levels) >= 2:
        lower_label = level_label(nominal_levels[0])
        upper_label = level_label(nominal_levels[-1])
        if (
            forecasts[f"interval_width_{upper_label}"]
            < forecasts[f"interval_width_{lower_label}"]
        ).any():
            raise ConformalCalibrationError(
                f"{upper_label}% interval is narrower than {lower_label}% interval"
            )


def json_safe_level(nominal_level: float) -> float:
    """Return a stable float representation for JSON artifacts."""
    return cast(float, round(float(nominal_level), 6))
