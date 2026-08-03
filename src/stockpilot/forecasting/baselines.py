"""Leakage-safe naive baseline forecast models."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

from stockpilot.forecasting.base import FORECAST_COLUMNS, ForecastModel


class BaselineForecastError(ValueError):
    """Raised when a baseline cannot produce a valid forecast."""


@dataclass(frozen=True)
class LastValueBaseline:
    """Forecast every future horizon step with the last observed demand."""

    name: str = "last_value"
    required_history_length: int = 1

    def predict(
        self,
        history: pd.DataFrame,
        cutoff: pd.Timestamp,
        horizon: int,
        frequency: str = "D",
    ) -> pd.DataFrame:
        """Forecast from the last observation at or before the cutoff."""
        _validate_horizon(horizon)
        training = _training_history(history, cutoff)
        last_values = (
            training.sort_values(["unique_id", "ds"])
            .groupby("unique_id", sort=True)
            .tail(1)[["unique_id", "y"]]
        )
        if last_values.empty:
            raise BaselineForecastError("last_value requires at least one history row")

        rows: list[dict[str, object]] = []
        future_dates = _future_dates(cutoff, horizon, frequency)
        for row in last_values.itertuples(index=False):
            prediction = max(0.0, float(row.y))
            rows.extend(
                _forecast_rows(
                    unique_id=str(row.unique_id),
                    cutoff=cutoff,
                    future_dates=future_dates,
                    model_name=self.name,
                    predictions=(prediction for _ in range(horizon)),
                )
            )
        return pd.DataFrame(rows, columns=FORECAST_COLUMNS)


@dataclass(frozen=True)
class SeasonalNaiveBaseline:
    """Forecast by repeating the latest observed seasonal pattern."""

    period: int

    @property
    def name(self) -> str:
        """Return the artifact-safe model name."""
        return f"seasonal_naive_{self.period}"

    @property
    def required_history_length(self) -> int:
        """Return the number of pre-origin observations required per series."""
        return self.period

    def predict(
        self,
        history: pd.DataFrame,
        cutoff: pd.Timestamp,
        horizon: int,
        frequency: str = "D",
    ) -> pd.DataFrame:
        """Forecast by repeating values observed one seasonal period earlier."""
        _validate_horizon(horizon)
        if self.period <= 0:
            raise BaselineForecastError("seasonal naive period must be positive")

        training = _training_history(history, cutoff).sort_values(["unique_id", "ds"])
        counts = training.groupby("unique_id", sort=True).size()
        too_short = counts[counts < self.period]
        if not too_short.empty:
            raise BaselineForecastError(
                "seasonal naive forecast has insufficient history for "
                f"period {self.period}: {too_short.index.astype(str).tolist()}"
            )

        latest_pattern = training.groupby("unique_id", sort=True).tail(self.period)
        future_dates = _future_dates(cutoff, horizon, frequency)
        rows: list[dict[str, object]] = []
        for unique_id, group in latest_pattern.groupby("unique_id", sort=True):
            pattern = [max(0.0, float(value)) for value in group["y"].tolist()]
            predictions = (
                pattern[(step - 1) % self.period] for step in range(1, horizon + 1)
            )
            rows.extend(
                _forecast_rows(
                    unique_id=str(unique_id),
                    cutoff=cutoff,
                    future_dates=future_dates,
                    model_name=self.name,
                    predictions=predictions,
                )
            )
        return pd.DataFrame(rows, columns=FORECAST_COLUMNS)


def baseline_models(periods: Iterable[int]) -> tuple[ForecastModel, ...]:
    """Return the approved baseline model set for a configuration."""
    seasonal_models = tuple(
        SeasonalNaiveBaseline(period=int(period)) for period in periods
    )
    return (LastValueBaseline(), *seasonal_models)


def _training_history(history: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    required = {"unique_id", "ds", "y"}
    missing = sorted(required - set(history.columns))
    if missing:
        raise BaselineForecastError(f"history is missing required columns: {missing}")
    training = history.copy()
    training["ds"] = pd.to_datetime(training["ds"], errors="coerce")
    training = training.loc[training["ds"] <= cutoff]
    if training.empty:
        raise BaselineForecastError("history contains no rows at or before cutoff")
    return training


def _future_dates(
    cutoff: pd.Timestamp,
    horizon: int,
    frequency: str,
) -> pd.DatetimeIndex:
    return pd.date_range(
        start=pd.Timestamp(cutoff) + pd.tseries.frequencies.to_offset(frequency),
        periods=horizon,
        freq=frequency,
    )


def _forecast_rows(
    unique_id: str,
    cutoff: pd.Timestamp,
    future_dates: pd.DatetimeIndex,
    model_name: str,
    predictions: Iterable[float],
) -> list[dict[str, object]]:
    return [
        {
            "unique_id": unique_id,
            "ds": ds,
            "cutoff": pd.Timestamp(cutoff),
            "horizon_step": horizon_step,
            "model": model_name,
            "prediction": float(prediction),
        }
        for horizon_step, (ds, prediction) in enumerate(
            zip(future_dates, predictions, strict=True),
            start=1,
        )
    ]


def _validate_horizon(horizon: int) -> None:
    if horizon <= 0:
        raise BaselineForecastError("forecast horizon must be positive")
