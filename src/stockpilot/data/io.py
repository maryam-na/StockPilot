"""I/O helpers for memory-aware M5 data preparation."""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from stockpilot.config import DatasetConfig
from stockpilot.data.schemas import (
    PRICE_REQUIRED_COLUMNS,
    SALES_ID_COLUMNS,
    OutputPathError,
    OutputPaths,
    RawInputPaths,
)
from stockpilot.data.validation import read_csv_header, validate_sales_header
from stockpilot.paths import project_root


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve a relative project path or absolute path."""
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path
    return project_root() / path


def resolve_raw_input_paths(config: DatasetConfig) -> RawInputPaths:
    """Resolve configured raw input paths."""
    return RawInputPaths(
        calendar=resolve_project_path(config.raw_calendar_path),
        prices=resolve_project_path(config.raw_price_path),
        sales=resolve_project_path(config.raw_sales_path),
    )


def resolve_processed_output_dir(config: DatasetConfig) -> Path:
    """Resolve and validate the generated processed output directory."""
    output_dir = resolve_project_path(config.processed_output_dir)
    _validate_data_processed_segment(output_dir)
    return output_dir


def output_paths(config: DatasetConfig) -> OutputPaths:
    """Return deterministic output paths for a dataset config."""
    output_dir = resolve_processed_output_dir(config)
    prefix = config.output_filename_prefix
    return OutputPaths(
        observations=output_dir / f"{prefix}_observations.parquet",
        series_metadata=output_dir / f"{prefix}_series_metadata.parquet",
        data_quality=output_dir / f"{prefix}_data_quality.json",
        manifest=output_dir / f"{prefix}_manifest.json",
    )


def read_sales_daily_columns(sales_path: Path) -> list[str]:
    """Read only sales header and return validated daily columns."""
    return validate_sales_header(read_csv_header(sales_path))


def read_sales_identifiers(sales_path: Path) -> pd.DataFrame:
    """Read only identifier columns from the wide sales file."""
    identifiers = pd.read_csv(sales_path, usecols=list(SALES_ID_COLUMNS))
    identifiers["source_row_number"] = range(len(identifiers))
    return identifiers


def read_selected_sales_rows(
    sales_path: Path,
    selected_source_rows: set[int],
    daily_columns: list[str],
) -> pd.DataFrame:
    """Read only selected wide sales rows and required columns."""
    usecols = [*SALES_ID_COLUMNS, *daily_columns]

    def skip_row(line_number: int) -> bool:
        if line_number == 0:
            return False
        return (line_number - 1) not in selected_source_rows

    return pd.read_csv(sales_path, usecols=usecols, skiprows=skip_row)


def read_calendar(calendar_path: Path) -> pd.DataFrame:
    """Read calendar input."""
    return pd.read_csv(calendar_path)


def read_prices_for_selected_series(
    prices_path: Path,
    selected_item_ids: set[str],
    selected_store_ids: set[str],
    chunksize: int = 500_000,
) -> pd.DataFrame:
    """Read only price rows for selected items and stores using chunks."""
    chunks: list[pd.DataFrame] = []
    reader = pd.read_csv(
        prices_path,
        usecols=list(PRICE_REQUIRED_COLUMNS),
        chunksize=chunksize,
    )
    for chunk in reader:
        filtered = chunk[
            chunk["item_id"].isin(selected_item_ids)
            & chunk["store_id"].isin(selected_store_ids)
        ]
        if not filtered.empty:
            chunks.append(filtered.copy())
    if not chunks:
        return pd.DataFrame(columns=list(PRICE_REQUIRED_COLUMNS))
    return pd.concat(chunks, ignore_index=True)


def output_paths_as_relative_strings(paths: OutputPaths) -> dict[str, str]:
    """Return output paths relative to the project root."""
    return {
        "observations": _relative_to_project(paths.observations),
        "series_metadata": _relative_to_project(paths.series_metadata),
        "data_quality": _relative_to_project(paths.data_quality),
        "manifest": _relative_to_project(paths.manifest),
    }


def write_outputs(
    observations: pd.DataFrame,
    series_metadata: pd.DataFrame,
    data_quality: dict[str, Any],
    manifest: dict[str, Any],
    paths: OutputPaths,
) -> None:
    """Write generated Parquet and JSON outputs under data/processed."""
    for path in (
        paths.observations,
        paths.series_metadata,
        paths.data_quality,
        paths.manifest,
    ):
        _validate_generated_path(path)
    paths.observations.parent.mkdir(parents=True, exist_ok=True)
    observations.to_parquet(paths.observations, index=False)
    series_metadata.to_parquet(paths.series_metadata, index=False)
    _write_json(paths.data_quality, data_quality)
    _write_json(paths.manifest, manifest)


def _validate_generated_path(path: Path) -> None:
    _validate_data_processed_segment(path)


def _validate_data_processed_segment(path: Path) -> None:
    parts = path.resolve().parts
    if not any(
        parts[index : index + 2] == ("data", "processed")
        for index in range(max(len(parts) - 1, 0))
    ):
        raise OutputPathError(
            f"Generated output path is outside data/processed: {path}"
        )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _relative_to_project(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(project_root().resolve()))
    except ValueError:
        return path.name
