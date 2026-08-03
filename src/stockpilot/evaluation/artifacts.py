"""Artifact writing and manifest helpers for baseline backtests."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from stockpilot import __version__
from stockpilot.config import StockPilotConfig
from stockpilot.data.io import output_paths
from stockpilot.evaluation.backtesting import BacktestResult
from stockpilot.evaluation.metrics import metric_definitions, metrics_summary
from stockpilot.paths import artifacts_dir, project_root


@dataclass(frozen=True)
class BacktestArtifactPaths:
    """Paths written by the baseline backtest pipeline."""

    forecasts: Path
    metrics_parquet: Path
    metrics_json: Path
    manifest: Path
    series_segments: Path

    def as_relative_strings(self) -> dict[str, str]:
        """Return artifact paths without absolute user-specific prefixes."""
        return {
            "forecasts": _relative_to_project(self.forecasts),
            "metrics_parquet": _relative_to_project(self.metrics_parquet),
            "metrics_json": _relative_to_project(self.metrics_json),
            "manifest": _relative_to_project(self.manifest),
            "series_segments": _relative_to_project(self.series_segments),
        }


def backtest_artifact_paths(
    output_filename_prefix: str,
    artifact_root: Path | None = None,
) -> BacktestArtifactPaths:
    """Return deterministic artifact paths for a configured dataset prefix."""
    root = artifacts_dir() if artifact_root is None else artifact_root
    return BacktestArtifactPaths(
        forecasts=root
        / "forecasts"
        / f"{output_filename_prefix}_baseline_backtest.parquet",
        metrics_parquet=root
        / "evaluations"
        / f"{output_filename_prefix}_baseline_metrics.parquet",
        metrics_json=root
        / "evaluations"
        / f"{output_filename_prefix}_baseline_metrics.json",
        manifest=root
        / "evaluations"
        / f"{output_filename_prefix}_backtest_manifest.json",
        series_segments=root
        / "evaluations"
        / f"{output_filename_prefix}_series_segments.parquet",
    )


def write_backtest_artifacts(
    result: BacktestResult,
    config: StockPilotConfig,
    config_path: str | Path,
    artifact_root: Path | None = None,
) -> BacktestArtifactPaths:
    """Write forecast, metric, segment, and manifest artifacts."""
    paths = backtest_artifact_paths(
        config.dataset.output_filename_prefix,
        artifact_root=artifact_root,
    )
    for path in (
        paths.forecasts,
        paths.metrics_parquet,
        paths.metrics_json,
        paths.manifest,
        paths.series_segments,
    ):
        _validate_artifact_path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

    result.forecasts.to_parquet(paths.forecasts, index=False)
    result.metrics.to_parquet(paths.metrics_parquet, index=False)
    result.series_segments.to_parquet(paths.series_segments, index=False)
    paths.metrics_json.write_text(
        json.dumps(metrics_summary(result.metrics), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    manifest = build_backtest_manifest(
        result=result,
        config=config,
        config_path=config_path,
        output_paths=paths,
    )
    paths.manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return paths


def build_backtest_manifest(
    result: BacktestResult,
    config: StockPilotConfig,
    config_path: str | Path,
    output_paths: BacktestArtifactPaths,
) -> dict[str, Any]:
    """Build a JSON-serializable manifest for baseline backtesting."""
    prepared_paths = output_paths_from_config(config)
    prepared_manifest = _read_json_if_present(prepared_paths["manifest"])
    prepared_timestamp = prepared_manifest.get("generated_timestamp")
    selected_series_count = int(result.forecasts["unique_id"].nunique())
    model_names = sorted(result.forecasts["model"].astype(str).unique().tolist())
    warnings = _build_warnings(config, selected_series_count)
    return {
        "generated_timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "project_version": __version__,
        "configuration_name": Path(config_path).name,
        "source_prepared_artifact_paths": {
            key: _relative_to_project(path) for key, path in prepared_paths.items()
        },
        "source_prepared_manifest_timestamp": prepared_timestamp,
        "selected_series_count": selected_series_count,
        "validation_window_count": len(result.windows),
        "validation_cutoffs": [
            window.cutoff.date().isoformat() for window in result.windows
        ],
        "validation_windows": [window.as_dict() for window in result.windows],
        "forecast_horizon": config.forecasting.horizon,
        "rolling_step_size": config.validation.rolling_step_size,
        "final_holdout_start": result.final_holdout_start.date().isoformat(),
        "final_holdout_end": result.final_holdout_end.date().isoformat(),
        "models": model_names,
        "expected_forecast_row_count": result.expected_forecast_row_count,
        "actual_forecast_row_count": int(len(result.forecasts)),
        "output_paths": output_paths.as_relative_strings(),
        "random_seed": config.random_seed,
        "metric_definitions": metric_definitions(),
        "warnings": warnings,
        "final_holdout_untouched": True,
        "synthetic_logistics_variables_used": False,
        "synthetic_logistics_statement": "No synthetic logistics variables were used.",
        "advanced_model_statement": (
            "AutoETS, LightGBM, prediction intervals, inventory simulation, "
            "and optimization are outside this baseline-only artifact."
        ),
        "raw_data_statement": (
            "Baseline backtesting reads prepared observations from data/processed "
            "and writes generated outputs only under artifacts."
        ),
    }


def output_paths_from_config(config: StockPilotConfig) -> dict[str, Path]:
    """Return prepared artifact paths used as source inputs for backtesting."""
    paths = output_paths(config.dataset)
    return {
        "observations": paths.observations,
        "series_metadata": paths.series_metadata,
        "data_quality": paths.data_quality,
        "manifest": paths.manifest,
    }


def _build_warnings(
    config: StockPilotConfig,
    selected_series_count: int,
) -> list[str]:
    warnings = [
        (
            "Final holdout observations were excluded from validation forecasts "
            "and metrics."
        ),
        "No synthetic logistics variables were used.",
        "No AutoETS, LightGBM, inventory simulation, or optimization logic was run.",
    ]
    if (
        config.dataset.output_filename_prefix == "m5_demo"
        or selected_series_count <= 20
    ):
        warnings.append(
            "Results are based on a 20-series demonstration subset and are not "
            "portfolio-wide performance claims."
        )
    return warnings


def _read_json_if_present(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def _validate_artifact_path(path: Path) -> None:
    parts = path.resolve().parts
    if any(
        parts[index : index + 2] in (("data", "raw"), ("data", "processed"))
        for index in range(max(len(parts) - 1, 0))
    ):
        raise ValueError(f"backtest artifacts must not be written under data: {path}")


def _relative_to_project(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(project_root().resolve()))
    except ValueError:
        return path.name
