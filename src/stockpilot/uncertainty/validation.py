"""Temporal validation helpers for conformal calibration windows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import pandas as pd

from stockpilot.config import UncertaintyConfig
from stockpilot.evaluation.windows import ValidationWindow


class UncertaintyValidationError(ValueError):
    """Raised when prediction-interval calibration would violate time ordering."""


@dataclass(frozen=True)
class CalibrationWindow:
    """One historical out-of-sample forecast window used for residual calibration."""

    evaluation_cutoff: pd.Timestamp
    calibration_window: int
    cutoff: pd.Timestamp
    calibration_start: pd.Timestamp
    calibration_end: pd.Timestamp
    horizon: int

    def as_dict(self) -> dict[str, object]:
        """Return JSON-safe calibration-window metadata."""
        return {
            "evaluation_cutoff": _date_string(self.evaluation_cutoff),
            "calibration_window": self.calibration_window,
            "cutoff": _date_string(self.cutoff),
            "calibration_start": _date_string(self.calibration_start),
            "calibration_end": _date_string(self.calibration_end),
            "horizon": self.horizon,
        }

    def to_validation_window(
        self,
        final_holdout_start: pd.Timestamp,
        final_holdout_end: pd.Timestamp,
    ) -> ValidationWindow:
        """Represent this calibration window with the shared backtest dataclass."""
        return ValidationWindow(
            validation_window=self.calibration_window,
            cutoff=self.cutoff,
            validation_start=self.calibration_start,
            validation_end=self.calibration_end,
            final_holdout_start=final_holdout_start,
            final_holdout_end=final_holdout_end,
            horizon=self.horizon,
        )


def calibration_windows_by_evaluation_cutoff(
    dates: pd.Series | pd.DatetimeIndex,
    evaluation_windows: tuple[ValidationWindow, ...],
    uncertainty: UncertaintyConfig,
    max_required_history: int,
) -> dict[pd.Timestamp, tuple[CalibrationWindow, ...]]:
    """Build historical calibration windows for each evaluation cutoff."""
    date_index = _daily_date_index(dates)
    windows_by_cutoff: dict[pd.Timestamp, tuple[CalibrationWindow, ...]] = {}
    for evaluation_window in evaluation_windows:
        windows_by_cutoff[evaluation_window.cutoff] = calibration_windows_for_cutoff(
            date_index=date_index,
            evaluation_window=evaluation_window,
            uncertainty=uncertainty,
            max_required_history=max_required_history,
        )
    return windows_by_cutoff


def calibration_windows_for_cutoff(
    date_index: pd.DatetimeIndex,
    evaluation_window: ValidationWindow,
    uncertainty: UncertaintyConfig,
    max_required_history: int,
) -> tuple[CalibrationWindow, ...]:
    """Derive calibration cutoffs relative to one evaluation cutoff."""
    if max_required_history <= 0:
        raise UncertaintyValidationError("max_required_history must be positive")
    evaluation_cutoff_pos = _position_of(date_index, evaluation_window.cutoff)
    latest_calibration_end_pos = evaluation_cutoff_pos - 1
    latest_calibration_cutoff_pos = (
        latest_calibration_end_pos - uncertainty.calibration_horizon
    )
    min_cutoff_pos = max_required_history - 1

    latest_to_earliest: list[CalibrationWindow] = []
    for offset in range(uncertainty.calibration_windows):
        cutoff_pos = latest_calibration_cutoff_pos - (
            offset * uncertainty.calibration_step_size
        )
        calibration_start_pos = cutoff_pos + 1
        calibration_end_pos = cutoff_pos + uncertainty.calibration_horizon
        if cutoff_pos < min_cutoff_pos:
            raise UncertaintyValidationError(
                "insufficient history for requested calibration windows, "
                "calibration horizon, step size, and model history requirement"
            )
        calibration_window = CalibrationWindow(
            evaluation_cutoff=pd.Timestamp(evaluation_window.cutoff),
            calibration_window=uncertainty.calibration_windows - offset,
            cutoff=pd.Timestamp(date_index[cutoff_pos]),
            calibration_start=pd.Timestamp(date_index[calibration_start_pos]),
            calibration_end=pd.Timestamp(date_index[calibration_end_pos]),
            horizon=uncertainty.calibration_horizon,
        )
        _validate_calibration_window(calibration_window, evaluation_window)
        latest_to_earliest.append(calibration_window)

    return tuple(sorted(latest_to_earliest, key=lambda window: window.cutoff))


def validate_calibration_temporal_separation(
    calibration_summary: pd.DataFrame,
) -> None:
    """Validate that calibration targets are earlier than evaluation targets."""
    required = {
        "evaluation_cutoff",
        "first_evaluation_target_date",
        "latest_calibration_target_date",
    }
    missing = sorted(required - set(calibration_summary.columns))
    if missing:
        raise UncertaintyValidationError(
            f"calibration summary missing columns: {missing}"
        )
    if calibration_summary.empty:
        raise UncertaintyValidationError("calibration summary is empty")

    latest_calibration = pd.to_datetime(
        calibration_summary["latest_calibration_target_date"],
        errors="coerce",
    )
    first_evaluation = pd.to_datetime(
        calibration_summary["first_evaluation_target_date"],
        errors="coerce",
    )
    if latest_calibration.isna().any() or first_evaluation.isna().any():
        raise UncertaintyValidationError("calibration summary contains invalid dates")
    if (latest_calibration >= first_evaluation).any():
        raise UncertaintyValidationError(
            "latest calibration target date must be earlier than first evaluation "
            "target date"
        )


def _validate_calibration_window(
    calibration_window: CalibrationWindow,
    evaluation_window: ValidationWindow,
) -> None:
    if calibration_window.cutoff >= evaluation_window.cutoff:
        raise UncertaintyValidationError(
            "calibration cutoff must be earlier than evaluation cutoff"
        )
    if calibration_window.calibration_end >= evaluation_window.cutoff:
        raise UncertaintyValidationError(
            "calibration target dates must end before evaluation cutoff"
        )
    if calibration_window.calibration_end >= evaluation_window.validation_start:
        raise UncertaintyValidationError(
            "calibration target dates must be earlier than evaluation target dates"
        )
    if calibration_window.calibration_end >= evaluation_window.final_holdout_start:
        raise UncertaintyValidationError(
            "calibration target dates must not enter the final holdout"
        )


def _daily_date_index(dates: pd.Series | pd.DatetimeIndex) -> pd.DatetimeIndex:
    raw_index = pd.DatetimeIndex(pd.to_datetime(dates, errors="coerce"))
    if raw_index.isna().any():
        raise UncertaintyValidationError("date index contains invalid dates")
    date_index = pd.DatetimeIndex(raw_index.unique()).sort_values()
    if date_index.empty:
        raise UncertaintyValidationError("date index is empty")
    expected = pd.date_range(date_index.min(), date_index.max(), freq="D")
    if len(expected) != len(date_index) or not (expected == date_index).all():
        raise UncertaintyValidationError("date index must be contiguous daily dates")
    return date_index


def _position_of(date_index: pd.DatetimeIndex, value: pd.Timestamp) -> int:
    matches = date_index.get_indexer([pd.Timestamp(value)])
    if len(matches) != 1 or int(matches[0]) < 0:
        raise UncertaintyValidationError(f"date is not present in index: {value}")
    return int(matches[0])


def _date_string(value: pd.Timestamp) -> str:
    return cast(str, pd.Timestamp(value).date().isoformat())
