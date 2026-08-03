"""Diagnostics helpers for candidate model backtests."""

from __future__ import annotations

import importlib.metadata
from typing import Any

import pandas as pd

DIAGNOSTIC_COLUMNS: tuple[str, ...] = (
    "model",
    "validation_window",
    "cutoff",
    "model_runtime_seconds",
    "fitted_series_count",
    "failed_series_count",
    "clipped_prediction_count",
    "negative_raw_prediction_count",
    "price_missing_series_count_at_cutoff",
    "price_missing_forecast_row_count",
    "feature_count",
    "forecast_row_count",
    "failure_details",
)


def forecasting_package_versions() -> dict[str, str]:
    """Return installed versions for candidate forecasting packages."""
    packages = ("statsforecast", "mlforecast", "lightgbm")
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not_installed"
    return versions


def model_diagnostic_record(
    *,
    model_name: str,
    validation_window: int,
    cutoff: pd.Timestamp,
    runtime_seconds: float,
    forecast_row_count: int,
    model_diagnostics: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build one standardized model/window diagnostic record."""
    diagnostics = {} if model_diagnostics is None else dict(model_diagnostics)
    return {
        "model": model_name,
        "validation_window": validation_window,
        "cutoff": pd.Timestamp(cutoff).date().isoformat(),
        "model_runtime_seconds": float(runtime_seconds),
        "fitted_series_count": int(diagnostics.get("fitted_series_count", 0)),
        "failed_series_count": int(diagnostics.get("failed_series_count", 0)),
        "clipped_prediction_count": int(diagnostics.get("clipped_prediction_count", 0)),
        "negative_raw_prediction_count": int(
            diagnostics.get("negative_raw_prediction_count", 0)
        ),
        "price_missing_series_count_at_cutoff": int(
            diagnostics.get("price_missing_series_count_at_cutoff", 0)
        ),
        "price_missing_forecast_row_count": int(
            diagnostics.get("price_missing_forecast_row_count", 0)
        ),
        "feature_count": int(diagnostics.get("feature_count", 0)),
        "forecast_row_count": int(forecast_row_count),
        "failure_details": diagnostics.get("failure_details", []),
    }


def empty_diagnostics_frame() -> pd.DataFrame:
    """Return an empty diagnostics frame with the canonical schema."""
    return pd.DataFrame(columns=DIAGNOSTIC_COLUMNS)


def diagnostics_summary(diagnostics: pd.DataFrame) -> dict[str, Any]:
    """Return compact model-level diagnostics for manifests and CLI output."""
    if diagnostics.empty:
        return {}
    grouped = diagnostics.groupby("model", sort=True)
    records: dict[str, Any] = {}
    for model, group in grouped:
        records[str(model)] = {
            "runtime_seconds": float(group["model_runtime_seconds"].sum()),
            "failed_series_count": int(group["failed_series_count"].sum()),
            "clipped_prediction_count": int(group["clipped_prediction_count"].sum()),
            "negative_raw_prediction_count": int(
                group["negative_raw_prediction_count"].sum()
            ),
            "price_missing_series_count_at_cutoff": int(
                group["price_missing_series_count_at_cutoff"].sum()
            ),
            "price_missing_forecast_row_count": int(
                group["price_missing_forecast_row_count"].sum()
            ),
        }
    return records
