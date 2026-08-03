"""Schema and leakage validation for inventory source artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from stockpilot.config import StockPilotConfig
from stockpilot.inventory.models import FORECAST_MODELS


class InventoryInputError(ValueError):
    """Raised when inventory source artifacts are absent, stale, or incomplete."""


@dataclass(frozen=True)
class InventoryInputBundle:
    """Validated inventory source artifacts with normalized date columns."""

    observations: pd.DataFrame
    series_metadata: pd.DataFrame
    candidate_forecasts: pd.DataFrame
    probabilistic_forecasts: pd.DataFrame
    candidate_metrics: pd.DataFrame
    interval_metrics: pd.DataFrame
    interval_manifest: dict[str, Any]


def validate_inventory_source_artifacts(
    *,
    observations: pd.DataFrame,
    series_metadata: pd.DataFrame,
    candidate_forecasts: pd.DataFrame,
    probabilistic_forecasts: pd.DataFrame,
    candidate_metrics: pd.DataFrame,
    interval_metrics: pd.DataFrame,
    interval_manifest: dict[str, Any],
    config: StockPilotConfig,
) -> InventoryInputBundle:
    """Validate source artifact schemas and final-holdout protection."""
    normalized_observations = _normalize_dates(
        observations,
        "prepared observations",
        ("ds",),
    )
    normalized_candidates = _normalize_dates(
        candidate_forecasts,
        "candidate forecasts",
        ("ds", "cutoff"),
    )
    normalized_probabilistic = _normalize_dates(
        probabilistic_forecasts,
        "probabilistic forecasts",
        ("ds", "cutoff"),
    )

    _require_columns(
        normalized_observations,
        "prepared observations",
        {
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
        },
    )
    _require_columns(
        series_metadata,
        "series metadata",
        {
            "unique_id",
            "item_id",
            "dept_id",
            "cat_id",
            "store_id",
            "state_id",
            "mean_daily_demand",
        },
    )
    forecast_required = {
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
    }
    _require_columns(normalized_candidates, "candidate forecasts", forecast_required)
    _require_columns(
        normalized_probabilistic,
        "probabilistic forecasts",
        forecast_required
        | {
            _interval_upper_column(
                config.inventory_simulation.probabilistic_interval_level
            )
        },
    )
    _require_columns(
        candidate_metrics,
        "candidate metrics",
        {"aggregation_level", "model", "wape", "observation_count"},
    )
    _require_columns(
        interval_metrics,
        "interval metrics",
        {"aggregation_level", "model", "nominal_level", "empirical_coverage"},
    )
    _validate_models(normalized_candidates, "candidate forecasts")
    _validate_models(normalized_probabilistic, "probabilistic forecasts")
    _validate_probabilistic_matches_candidate(
        normalized_candidates,
        normalized_probabilistic,
    )
    _validate_actuals_identical_across_models(normalized_probabilistic)
    _validate_final_holdout_untouched(
        normalized_candidates,
        normalized_probabilistic,
        interval_manifest,
    )
    _validate_interval_level(
        normalized_probabilistic,
        config.inventory_simulation.probabilistic_interval_level,
    )
    return InventoryInputBundle(
        observations=normalized_observations,
        series_metadata=series_metadata.copy(),
        candidate_forecasts=normalized_candidates,
        probabilistic_forecasts=normalized_probabilistic,
        candidate_metrics=candidate_metrics.copy(),
        interval_metrics=interval_metrics.copy(),
        interval_manifest=dict(interval_manifest),
    )


def _require_columns(
    frame: pd.DataFrame,
    artifact_name: str,
    required_columns: set[str],
) -> None:
    missing = sorted(required_columns - set(frame.columns))
    if missing:
        raise InventoryInputError(f"{artifact_name} missing columns: {missing}")
    if frame.empty:
        raise InventoryInputError(f"{artifact_name} must not be empty")


def _normalize_dates(
    frame: pd.DataFrame,
    artifact_name: str,
    date_columns: tuple[str, ...],
) -> pd.DataFrame:
    normalized = frame.copy()
    for column in date_columns:
        if column not in normalized.columns:
            continue
        normalized[column] = pd.to_datetime(normalized[column], errors="coerce")
        if normalized[column].isna().any():
            raise InventoryInputError(f"{artifact_name} has invalid {column} dates")
    return normalized


def _interval_upper_column(level: float) -> str:
    return f"upper_{int(round(level * 100))}"


def _validate_models(frame: pd.DataFrame, artifact_name: str) -> None:
    expected = set(FORECAST_MODELS)
    actual = set(frame["model"].astype(str).unique())
    if actual != expected:
        raise InventoryInputError(
            f"{artifact_name} must contain models {sorted(expected)}, "
            f"found {sorted(actual)}"
        )


def _validate_probabilistic_matches_candidate(
    candidate_forecasts: pd.DataFrame,
    probabilistic_forecasts: pd.DataFrame,
) -> None:
    key_columns = ["unique_id", "ds", "cutoff", "validation_window", "model"]
    candidate_keys = set(
        candidate_forecasts[key_columns].itertuples(index=False, name=None)
    )
    probabilistic_keys = set(
        probabilistic_forecasts[key_columns].itertuples(index=False, name=None)
    )
    if candidate_keys != probabilistic_keys:
        raise InventoryInputError(
            "probabilistic forecast rows do not match candidate forecast rows"
        )
    merged = candidate_forecasts[key_columns + ["prediction"]].merge(
        probabilistic_forecasts[key_columns + ["prediction"]],
        on=key_columns,
        how="inner",
        suffixes=("_candidate", "_probabilistic"),
    )
    if (
        merged["prediction_candidate"].astype(float)
        != merged["prediction_probabilistic"].astype(float)
    ).any():
        raise InventoryInputError(
            "probabilistic point predictions changed from candidate forecasts"
        )


def _validate_actuals_identical_across_models(forecasts: pd.DataFrame) -> None:
    grouped = forecasts.groupby(["unique_id", "cutoff", "ds"], sort=True)
    inconsistent = grouped["y"].nunique(dropna=False)
    if (inconsistent > 1).any():
        raise InventoryInputError(
            "validation-period actual demand differs across model rows"
        )


def _validate_final_holdout_untouched(
    candidate_forecasts: pd.DataFrame,
    probabilistic_forecasts: pd.DataFrame,
    interval_manifest: dict[str, Any],
) -> None:
    if not interval_manifest.get("final_holdout_untouched", False):
        raise InventoryInputError("interval manifest does not confirm holdout safety")
    final_holdout_start_raw = interval_manifest.get("final_holdout_start")
    final_holdout_end_raw = interval_manifest.get("final_holdout_end")
    if not isinstance(final_holdout_start_raw, str) or not isinstance(
        final_holdout_end_raw,
        str,
    ):
        raise InventoryInputError("interval manifest missing final holdout dates")
    final_holdout_start = pd.Timestamp(final_holdout_start_raw)
    if (candidate_forecasts["ds"] >= final_holdout_start).any():
        raise InventoryInputError("candidate forecasts include final holdout dates")
    if (probabilistic_forecasts["ds"] >= final_holdout_start).any():
        raise InventoryInputError("probabilistic forecasts include holdout dates")


def _validate_interval_level(forecasts: pd.DataFrame, level: float) -> None:
    upper_column = _interval_upper_column(level)
    if upper_column not in forecasts.columns:
        raise InventoryInputError(
            f"configured prediction interval level {level:.2f} is missing "
            f"column {upper_column}"
        )
    if forecasts[upper_column].isna().any():
        raise InventoryInputError(f"{upper_column} contains missing values")
