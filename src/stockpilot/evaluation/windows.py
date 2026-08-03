"""Rolling-origin validation window construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import pandas as pd

from stockpilot.config import ForecastingConfig, ValidationConfig


class ValidationWindowError(ValueError):
    """Raised when rolling-origin windows cannot be constructed safely."""


@dataclass(frozen=True)
class ValidationWindow:
    """One expanding-window validation origin and target range."""

    validation_window: int
    cutoff: pd.Timestamp
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp
    final_holdout_start: pd.Timestamp
    final_holdout_end: pd.Timestamp
    horizon: int

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "validation_window": self.validation_window,
            "cutoff": _date_string(self.cutoff),
            "validation_start": _date_string(self.validation_start),
            "validation_end": _date_string(self.validation_end),
            "horizon": self.horizon,
        }


def calculate_rolling_windows(
    dates: pd.Series | pd.DatetimeIndex,
    forecasting: ForecastingConfig,
    validation: ValidationConfig,
    max_required_history: int,
) -> tuple[ValidationWindow, ...]:
    """Calculate expanding rolling-origin windows from the available dates."""
    date_index = _daily_date_index(dates)
    horizon = forecasting.horizon
    window_count = validation.rolling_windows
    step_size = validation.rolling_step_size
    final_holdout_days = validation.final_holdout_days

    _validate_positive_design(
        horizon=horizon,
        window_count=window_count,
        step_size=step_size,
        final_holdout_days=final_holdout_days,
        max_required_history=max_required_history,
    )

    final_holdout_start_pos = len(date_index) - final_holdout_days
    final_holdout_end_pos = len(date_index) - 1
    if final_holdout_start_pos <= 0:
        raise ValidationWindowError(
            "insufficient history: final holdout consumes all available dates"
        )

    last_validation_end_pos = final_holdout_start_pos - 1
    last_cutoff_pos = last_validation_end_pos - horizon
    earliest_cutoff_pos = last_cutoff_pos - ((window_count - 1) * step_size)
    min_cutoff_pos = max_required_history - 1
    if earliest_cutoff_pos < min_cutoff_pos:
        raise ValidationWindowError(
            "insufficient history for requested rolling windows, final holdout, "
            f"horizon, and required history of {max_required_history} day(s)"
        )

    windows: list[ValidationWindow] = []
    for index in range(window_count):
        cutoff_pos = earliest_cutoff_pos + (index * step_size)
        validation_start_pos = cutoff_pos + 1
        validation_end_pos = cutoff_pos + horizon
        if validation_end_pos >= final_holdout_start_pos:
            raise ValidationWindowError("validation window overlaps final holdout")
        windows.append(
            ValidationWindow(
                validation_window=index + 1,
                cutoff=pd.Timestamp(date_index[cutoff_pos]),
                validation_start=pd.Timestamp(date_index[validation_start_pos]),
                validation_end=pd.Timestamp(date_index[validation_end_pos]),
                final_holdout_start=pd.Timestamp(date_index[final_holdout_start_pos]),
                final_holdout_end=pd.Timestamp(date_index[final_holdout_end_pos]),
                horizon=horizon,
            )
        )
    return tuple(windows)


def _daily_date_index(dates: pd.Series | pd.DatetimeIndex) -> pd.DatetimeIndex:
    raw_index = pd.DatetimeIndex(pd.to_datetime(dates, errors="coerce"))
    if raw_index.isna().any():
        raise ValidationWindowError("date index contains invalid dates")
    date_index = pd.DatetimeIndex(raw_index.unique()).sort_values()
    if date_index.empty:
        raise ValidationWindowError("date index is empty")

    expected = pd.date_range(date_index.min(), date_index.max(), freq="D")
    if len(expected) != len(date_index) or not (expected == date_index).all():
        raise ValidationWindowError(
            "prepared panel dates must be contiguous daily dates"
        )
    return date_index


def _validate_positive_design(
    horizon: int,
    window_count: int,
    step_size: int,
    final_holdout_days: int,
    max_required_history: int,
) -> None:
    if horizon <= 0:
        raise ValidationWindowError("forecast horizon must be positive")
    if window_count <= 0:
        raise ValidationWindowError("rolling window count must be positive")
    if step_size <= 0:
        raise ValidationWindowError("rolling step size must be positive")
    if final_holdout_days <= 0:
        raise ValidationWindowError("final holdout days must be positive")
    if max_required_history <= 0:
        raise ValidationWindowError("required history must be positive")


def _date_string(value: pd.Timestamp) -> str:
    return cast(str, pd.Timestamp(value).date().isoformat())
