"""StatsForecast statistical candidate models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoETS

from stockpilot.forecasting.base import FORECAST_COLUMNS


class AutoETSForecastError(ValueError):
    """Raised when AutoETS cannot produce a complete candidate forecast."""


@dataclass
class AutoETSModel:
    """StatsForecast AutoETS model with weekly seasonality."""

    season_length: int = 7
    nonnegative_clipping: bool = True
    n_jobs: int = 1
    fail_on_error: bool = True
    _last_diagnostics: dict[str, Any] = field(default_factory=dict, init=False)

    @property
    def name(self) -> str:
        """Return the artifact-safe model name."""
        return f"autoets_{self.season_length}"

    @property
    def required_history_length(self) -> int:
        """Return minimum history for stable weekly ETS fitting."""
        return max(self.season_length * 2, self.season_length + 1)

    @property
    def last_diagnostics(self) -> dict[str, Any]:
        """Return diagnostics from the most recent forecast call."""
        return dict(self._last_diagnostics)

    def predict(
        self,
        history: pd.DataFrame,
        cutoff: pd.Timestamp,
        horizon: int,
        frequency: str = "D",
    ) -> pd.DataFrame:
        """Fit one AutoETS model per series using rows at or before cutoff."""
        if self.season_length <= 0:
            raise AutoETSForecastError("AutoETS season_length must be positive")
        if horizon <= 0:
            raise AutoETSForecastError("forecast horizon must be positive")

        training = _training_history(history, cutoff)
        future_dates = _future_dates(cutoff, horizon, frequency)
        forecast_frames: list[pd.DataFrame] = []
        failures: list[dict[str, str]] = []
        negative_raw_count = 0
        fitted_series_count = 0

        for unique_id, group in training.groupby("unique_id", sort=True):
            try:
                if len(group) < self.required_history_length:
                    raise AutoETSForecastError(
                        "insufficient history for AutoETS season length "
                        f"{self.season_length}"
                    )
                raw_forecast = _forecast_one_series(
                    group[["unique_id", "ds", "y"]],
                    horizon=horizon,
                    frequency=frequency,
                    model_name=self.name,
                    season_length=self.season_length,
                    n_jobs=self.n_jobs,
                )
                frame = finalize_autoets_forecast(
                    raw_forecast=raw_forecast,
                    unique_id=str(unique_id),
                    cutoff=pd.Timestamp(cutoff),
                    future_dates=future_dates,
                    model_name=self.name,
                    nonnegative_clipping=self.nonnegative_clipping,
                )
                negative_raw_count += int(frame["prediction_was_clipped"].sum())
                fitted_series_count += 1
                forecast_frames.append(frame)
            except Exception as exc:
                failures.append(
                    {
                        "unique_id": str(unique_id),
                        "cutoff": pd.Timestamp(cutoff).date().isoformat(),
                        "exception_type": type(exc).__name__,
                        "message": str(exc)[:300],
                    }
                )

        self._last_diagnostics = {
            "fitted_series_count": fitted_series_count,
            "failed_series_count": len(failures),
            "negative_raw_prediction_count": negative_raw_count,
            "clipped_prediction_count": negative_raw_count,
            "failure_details": failures,
        }
        if failures and self.fail_on_error:
            raise AutoETSForecastError(
                f"AutoETS failed for series/cutoff combinations: {failures}"
            )
        if not forecast_frames:
            raise AutoETSForecastError("AutoETS produced no forecasts")

        return pd.concat(forecast_frames, ignore_index=True).sort_values(
            ["unique_id", "ds"],
            ignore_index=True,
        )


def finalize_autoets_forecast(
    raw_forecast: pd.DataFrame,
    unique_id: str,
    cutoff: pd.Timestamp,
    future_dates: pd.DatetimeIndex,
    model_name: str,
    nonnegative_clipping: bool,
) -> pd.DataFrame:
    """Convert a raw StatsForecast frame into the common forecast schema."""
    if model_name not in raw_forecast.columns:
        raise AutoETSForecastError(
            f"StatsForecast output is missing expected column {model_name}"
        )
    raw = raw_forecast.copy()
    raw["ds"] = pd.to_datetime(raw["ds"], errors="coerce")
    raw_dates = pd.DatetimeIndex(raw["ds"])
    if len(raw_dates) != len(future_dates) or not (raw_dates == future_dates).all():
        raise AutoETSForecastError("StatsForecast output dates do not match horizon")
    raw_prediction = pd.to_numeric(raw[model_name], errors="coerce").astype(float)
    if raw_prediction.isna().any():
        raise AutoETSForecastError("StatsForecast produced nonnumeric predictions")

    clipped = raw_prediction < 0
    prediction = (
        raw_prediction.clip(lower=0.0) if nonnegative_clipping else raw_prediction
    )
    rows = pd.DataFrame(
        {
            "unique_id": unique_id,
            "ds": future_dates,
            "cutoff": pd.Timestamp(cutoff),
            "horizon_step": range(1, len(future_dates) + 1),
            "model": model_name,
            "prediction": prediction.astype(float),
            "raw_prediction": raw_prediction.astype(float),
            "prediction_was_clipped": clipped.astype(bool),
        }
    )
    return rows[list((*FORECAST_COLUMNS, "raw_prediction", "prediction_was_clipped"))]


def _forecast_one_series(
    training: pd.DataFrame,
    horizon: int,
    frequency: str,
    model_name: str,
    season_length: int,
    n_jobs: int,
) -> pd.DataFrame:
    forecaster = StatsForecast(
        models=[
            AutoETS(
                season_length=season_length,
                model="ZZZ",
                alias=model_name,
            )
        ],
        freq=frequency,
        n_jobs=n_jobs,
    )
    return forecaster.forecast(df=training, h=horizon)


def _training_history(history: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    required = {"unique_id", "ds", "y"}
    missing = sorted(required - set(history.columns))
    if missing:
        raise AutoETSForecastError(f"history is missing required columns: {missing}")
    training = history.copy()
    training["ds"] = pd.to_datetime(training["ds"], errors="coerce")
    if training["ds"].isna().any():
        raise AutoETSForecastError("history contains invalid ds values")
    training = training.loc[training["ds"] <= pd.Timestamp(cutoff)]
    if training.empty:
        raise AutoETSForecastError("history contains no rows at or before cutoff")
    return training.sort_values(["unique_id", "ds"], ignore_index=True)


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
