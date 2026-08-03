"""Shared interfaces for origin-safe forecasting models."""

from __future__ import annotations

from typing import Protocol

import pandas as pd

FORECAST_COLUMNS: tuple[str, ...] = (
    "unique_id",
    "ds",
    "cutoff",
    "horizon_step",
    "model",
    "prediction",
)


class ForecastModel(Protocol):
    """Protocol implemented by forecast models used in validation."""

    @property
    def name(self) -> str:
        """Return the artifact-safe model name."""
        ...

    @property
    def required_history_length(self) -> int:
        """Return the number of observations required per series."""
        ...

    def predict(
        self,
        history: pd.DataFrame,
        cutoff: pd.Timestamp,
        horizon: int,
        frequency: str = "D",
    ) -> pd.DataFrame:
        """Forecast future demand from observations available through cutoff."""
        ...
