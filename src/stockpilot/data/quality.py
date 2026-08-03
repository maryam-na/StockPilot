"""Data-quality summaries, metadata, and manifest generation."""

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pandas as pd

from stockpilot import __version__
from stockpilot.config import StockPilotConfig
from stockpilot.data.schemas import (
    IMPORTANT_NULL_COUNT_COLUMNS,
    INTERMITTENT_NONZERO_SHARE_THRESHOLD,
    DataQualityError,
    RawInputPaths,
)
from stockpilot.paths import project_root


def build_series_metadata(observations: pd.DataFrame) -> pd.DataFrame:
    """Build one metadata row per selected item-store series."""
    _validate_series_metadata_consistency(observations)
    grouped = observations.groupby("unique_id", sort=False)

    metadata = grouped.agg(
        item_id=("item_id", "first"),
        dept_id=("dept_id", "first"),
        cat_id=("cat_id", "first"),
        store_id=("store_id", "first"),
        state_id=("state_id", "first"),
        number_of_observations=("y", "size"),
        first_date=("ds", "min"),
        last_date=("ds", "max"),
        total_demand=("y", "sum"),
        mean_daily_demand=("y", "mean"),
        proportion_zero_demand_days=("y", lambda values: float((values == 0).mean())),
        number_of_price_available_observations=("is_price_available", "sum"),
    ).reset_index()
    metadata["number_of_price_available_observations"] = metadata[
        "number_of_price_available_observations"
    ].astype("int64")
    return metadata


def build_data_quality_summary(
    observations: pd.DataFrame,
    series_metadata: pd.DataFrame,
    raw_paths: RawInputPaths,
    daily_columns: list[str],
    output_paths: dict[str, str],
    config_name: str,
    random_seed: int,
    sampling_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable data-quality summary."""
    missing_price_count = int(observations["sell_price"].isna().sum())
    observation_count = int(len(observations))
    missing_price_rate = (
        float(missing_price_count / observation_count) if observation_count else 0.0
    )
    missing_price_percentage = rate_to_percentage(missing_price_rate)
    nonzero_share = observations.groupby("unique_id")["y"].apply(
        lambda values: float((values > 0).mean())
    )
    intermittent_series = sorted(
        str(unique_id)
        for unique_id, share in nonzero_share.items()
        if 0 < share <= INTERMITTENT_NONZERO_SHARE_THRESHOLD
    )

    return {
        "input_filenames": {
            "calendar": raw_paths.calendar.name,
            "prices": raw_paths.prices.name,
            "sales": raw_paths.sales.name,
        },
        "selected_series_count": int(series_metadata["unique_id"].nunique()),
        "observation_count": observation_count,
        "first_date": _date_to_string(observations["ds"].min()),
        "last_date": _date_to_string(observations["ds"].max()),
        "detected_daily_column_count": len(daily_columns),
        "duplicate_count_by_unique_id_and_ds": int(
            observations.duplicated(subset=["unique_id", "ds"]).sum()
        ),
        "negative_demand_count": int((observations["y"] < 0).sum()),
        "missing_calendar_match_count": 0,
        "missing_price_count": missing_price_count,
        "missing_price_rate": missing_price_rate,
        "missing_price_percentage": missing_price_percentage,
        "missing_price_rate_by_series": _missing_price_rate_by(
            observations,
            "unique_id",
        ),
        "missing_price_percentage_by_series": _missing_price_percentage_by(
            observations,
            "unique_id",
        ),
        "missing_price_rate_by_store": _missing_price_rate_by(
            observations,
            "store_id",
        ),
        "missing_price_percentage_by_store": _missing_price_percentage_by(
            observations,
            "store_id",
        ),
        "null_counts": {
            column: int(observations[column].isna().sum())
            for column in IMPORTANT_NULL_COUNT_COLUMNS
        },
        "series_with_entirely_zero_demand": sorted(
            series_metadata.loc[
                series_metadata["total_demand"] == 0,
                "unique_id",
            ].astype(str)
        ),
        "series_with_intermittent_demand": intermittent_series,
        "intermittent_demand_rule": (
            "descriptive only: 0 < nonzero-demand share <= "
            f"{INTERMITTENT_NONZERO_SHARE_THRESHOLD:.2f}"
        ),
        "output_filenames": output_paths,
        "configuration_name": config_name,
        "random_seed": random_seed,
        "sampling_report": sampling_report or {},
        "warnings": _build_warnings(missing_price_count, intermittent_series),
    }


def build_manifest(
    config: StockPilotConfig,
    raw_paths: RawInputPaths,
    output_paths: dict[str, str],
    observations: pd.DataFrame,
    series_metadata: pd.DataFrame,
    data_quality: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable output manifest."""
    raw_input_integrity = compute_raw_file_integrity(raw_paths)
    raw_input_paths = {
        label: metadata["relative_path"]
        for label, metadata in raw_input_integrity.items()
    }
    raw_input_file_sizes = {
        label: metadata["byte_size"] for label, metadata in raw_input_integrity.items()
    }
    return {
        "generated_timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "project_version": __version__,
        "configuration_values": config.model_dump(mode="json"),
        "raw_input_paths": raw_input_paths,
        "raw_input_file_sizes": raw_input_file_sizes,
        "raw_input_integrity": raw_input_integrity,
        "output_paths": output_paths,
        "output_row_counts": {
            "observations": int(len(observations)),
            "series_metadata": int(len(series_metadata)),
        },
        "output_schemas": {
            "observations": _schema_dict(observations),
            "series_metadata": _schema_dict(series_metadata),
        },
        "data_quality_metrics": _manifest_quality_metrics(data_quality),
        "sampling_report": _manifest_sampling_report(data_quality),
        "deterministic_seed": config.random_seed,
        "raw_input_statement": "Raw files are original M5 inputs.",
        "synthetic_logistics_statement": (
            "No synthetic logistics variables exist in prepared data artifacts yet."
        ),
    }


def warnings_from_quality(data_quality: dict[str, Any]) -> tuple[str, ...]:
    """Return warnings stored in the data-quality summary."""
    warnings = data_quality.get("warnings", [])
    return tuple(str(warning) for warning in warnings)


def compute_raw_file_integrity(raw_paths: RawInputPaths) -> dict[str, dict[str, Any]]:
    """Return relative path, byte size, and SHA-256 checksum for each raw file."""
    paths_by_label = {
        "calendar": raw_paths.calendar,
        "prices": raw_paths.prices,
        "sales": raw_paths.sales,
    }
    return {
        label: {
            "relative_path": _relative_to_project(path),
            "byte_size": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for label, path in paths_by_label.items()
    }


def verify_raw_file_integrity_unchanged(
    before: dict[str, dict[str, Any]],
    after: dict[str, dict[str, Any]],
) -> None:
    """Raise when raw file size or checksum changes during preparation."""
    if before != after:
        raise DataQualityError(
            "Raw file integrity changed during preparation; refusing to continue"
        )


def rate_to_percentage(rate: float) -> float:
    """Convert a 0-1 rate to a 0-100 percentage-point value."""
    return float(rate * 100.0)


def format_percentage(rate: float) -> str:
    """Format a 0-1 rate as a human-readable percentage."""
    return f"{rate:.2%}"


def _validate_series_metadata_consistency(observations: pd.DataFrame) -> None:
    group_columns = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
    inconsistent: list[str] = []
    for column in group_columns:
        counts = observations.groupby("unique_id")[column].nunique(dropna=False)
        inconsistent.extend(counts[counts > 1].index.astype(str).tolist())
    if inconsistent:
        unique_ids = sorted(set(inconsistent))
        raise DataQualityError(f"Series with inconsistent metadata: {unique_ids}")


def _missing_price_rate_by(observations: pd.DataFrame, column: str) -> dict[str, float]:
    rates = observations.groupby(column)["sell_price"].apply(
        lambda values: float(values.isna().mean())
    )
    return {str(index): rate for index, rate in rates.items()}


def _missing_price_percentage_by(
    observations: pd.DataFrame,
    column: str,
) -> dict[str, float]:
    rates = _missing_price_rate_by(observations, column)
    return {index: rate_to_percentage(rate) for index, rate in rates.items()}


def _build_warnings(
    missing_price_count: int,
    intermittent_series: list[str],
) -> list[str]:
    warnings: list[str] = []
    if missing_price_count:
        warnings.append(
            "Missing sell prices were preserved as null; early periods may precede "
            "product availability."
        )
    if intermittent_series:
        warnings.append(
            "Intermittent-demand classifications are descriptive only and did not "
            "alter selected series."
        )
    return warnings


def _date_to_string(value: pd.Timestamp) -> str:
    return cast(str, pd.Timestamp(value).date().isoformat())


def _schema_dict(data: pd.DataFrame) -> dict[str, str]:
    return {column: str(dtype) for column, dtype in data.dtypes.items()}


def _manifest_quality_metrics(data_quality: dict[str, Any] | None) -> dict[str, Any]:
    if data_quality is None:
        return {}
    metric_names = (
        "missing_price_count",
        "missing_price_rate",
        "missing_price_percentage",
        "selected_series_count",
        "observation_count",
        "first_date",
        "last_date",
    )
    return {name: data_quality[name] for name in metric_names if name in data_quality}


def _manifest_sampling_report(data_quality: dict[str, Any] | None) -> dict[str, Any]:
    if data_quality is None:
        return {}
    report = data_quality.get("sampling_report", {})
    if isinstance(report, dict):
        return report
    return {}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_to_project(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(project_root().resolve()))
    except ValueError:
        return path.name
