"""Artifact writing for probabilistic backtests."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pandas as pd

from stockpilot import __version__
from stockpilot.config import StockPilotConfig
from stockpilot.evaluation.artifacts import output_paths_from_config
from stockpilot.evaluation.candidate_backtesting import candidate_artifact_paths
from stockpilot.evaluation.metrics import metric_definitions
from stockpilot.forecasting.diagnostics import forecasting_package_versions
from stockpilot.paths import artifacts_dir, project_root
from stockpilot.uncertainty.metrics import (
    interval_metric_definitions,
    interval_metrics_summary,
)
from stockpilot.uncertainty.validation import CalibrationWindow


class ProbabilisticArtifactError(ValueError):
    """Raised when probabilistic artifacts would violate the output contract."""


@dataclass(frozen=True)
class ProbabilisticArtifactPaths:
    """Paths written by the probabilistic backtest pipeline."""

    forecasts: Path
    interval_metrics_parquet: Path
    interval_metrics_json: Path
    calibration_summary: Path
    manifest: Path
    diagnostics: Path

    def as_relative_strings(self) -> dict[str, str]:
        """Return artifact paths without absolute user-specific prefixes."""
        return {
            "forecasts": _relative_to_project(self.forecasts),
            "interval_metrics_parquet": _relative_to_project(
                self.interval_metrics_parquet
            ),
            "interval_metrics_json": _relative_to_project(self.interval_metrics_json),
            "calibration_summary": _relative_to_project(self.calibration_summary),
            "manifest": _relative_to_project(self.manifest),
            "diagnostics": _relative_to_project(self.diagnostics),
        }


@dataclass(frozen=True)
class ProbabilisticArtifactResult:
    """Written probabilistic artifacts and summary metadata."""

    artifact_paths: ProbabilisticArtifactPaths
    manifest: dict[str, Any]
    diagnostics: dict[str, Any]
    package_versions: dict[str, str]
    warnings: tuple[str, ...]


def probabilistic_artifact_paths(
    output_filename_prefix: str,
    artifact_root: Path | None = None,
) -> ProbabilisticArtifactPaths:
    """Return deterministic probabilistic artifact paths for a configured prefix."""
    root = artifacts_dir() if artifact_root is None else artifact_root
    return ProbabilisticArtifactPaths(
        forecasts=root
        / "forecasts"
        / f"{output_filename_prefix}_probabilistic_backtest.parquet",
        interval_metrics_parquet=root
        / "evaluations"
        / f"{output_filename_prefix}_interval_metrics.parquet",
        interval_metrics_json=root
        / "evaluations"
        / f"{output_filename_prefix}_interval_metrics.json",
        calibration_summary=root
        / "evaluations"
        / f"{output_filename_prefix}_calibration_summary.parquet",
        manifest=root
        / "evaluations"
        / f"{output_filename_prefix}_interval_manifest.json",
        diagnostics=root
        / "evaluations"
        / f"{output_filename_prefix}_interval_diagnostics.json",
    )


def write_probabilistic_artifacts(
    *,
    probabilistic_forecasts: pd.DataFrame,
    interval_metrics: pd.DataFrame,
    calibration_summary: pd.DataFrame,
    calibration_windows: dict[pd.Timestamp, tuple[CalibrationWindow, ...]],
    candidate_metrics: pd.DataFrame,
    config: StockPilotConfig,
    config_path: str | Path,
    artifact_root: Path | None = None,
) -> ProbabilisticArtifactResult:
    """Write probabilistic forecasts, interval metrics, summary, and manifest."""
    paths = probabilistic_artifact_paths(
        config.dataset.output_filename_prefix,
        artifact_root=artifact_root,
    )
    for artifact_path in (
        paths.forecasts,
        paths.interval_metrics_parquet,
        paths.interval_metrics_json,
        paths.calibration_summary,
        paths.manifest,
        paths.diagnostics,
    ):
        _validate_artifact_path(artifact_path)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)

    probabilistic_forecasts.to_parquet(paths.forecasts, index=False)
    interval_metrics.to_parquet(paths.interval_metrics_parquet, index=False)
    paths.interval_metrics_json.write_text(
        json.dumps(
            interval_metrics_summary(interval_metrics),
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    calibration_summary.to_parquet(paths.calibration_summary, index=False)

    package_versions = forecasting_package_versions()
    diagnostics = build_interval_diagnostics(
        probabilistic_forecasts=probabilistic_forecasts,
        interval_metrics=interval_metrics,
        calibration_summary=calibration_summary,
        candidate_metrics=candidate_metrics,
        nominal_levels=config.uncertainty.nominal_levels,
    )
    paths.diagnostics.write_text(
        json.dumps(diagnostics, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    manifest = build_interval_manifest(
        probabilistic_forecasts=probabilistic_forecasts,
        interval_metrics=interval_metrics,
        calibration_summary=calibration_summary,
        calibration_windows=calibration_windows,
        config=config,
        config_path=config_path,
        output_paths=paths,
        package_versions=package_versions,
    )
    paths.manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    warnings = tuple(str(warning) for warning in manifest["warnings"])
    return ProbabilisticArtifactResult(
        artifact_paths=paths,
        manifest=manifest,
        diagnostics=diagnostics,
        package_versions=package_versions,
        warnings=warnings,
    )


def build_interval_manifest(
    *,
    probabilistic_forecasts: pd.DataFrame,
    interval_metrics: pd.DataFrame,
    calibration_summary: pd.DataFrame,
    calibration_windows: dict[pd.Timestamp, tuple[CalibrationWindow, ...]],
    config: StockPilotConfig,
    config_path: str | Path,
    output_paths: ProbabilisticArtifactPaths,
    package_versions: dict[str, str],
) -> dict[str, Any]:
    """Build a JSON-serializable manifest for probabilistic backtesting."""
    prepared_paths = output_paths_from_config(config)
    candidate_paths = candidate_artifact_paths(
        config.dataset.output_filename_prefix,
        artifact_root=output_paths.forecasts.parents[1],
    )
    candidate_manifest = _read_json_if_present(candidate_paths.manifest)
    selected_series_count = int(probabilistic_forecasts["unique_id"].nunique())
    model_names = sorted(probabilistic_forecasts["model"].astype(str).unique())
    validation_cutoffs = [
        pd.Timestamp(cutoff).date().isoformat()
        for cutoff in sorted(probabilistic_forecasts["cutoff"].unique())
    ]
    expected_row_count = int(
        candidate_manifest.get(
            "actual_forecast_row_count", len(probabilistic_forecasts)
        )
    )
    actual_row_count = int(len(probabilistic_forecasts))
    return {
        "generated_timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "project_version": __version__,
        "configuration_name": Path(config_path).name,
        "package_versions": package_versions,
        "input_candidate_artifact": _relative_to_project(candidate_paths.forecasts),
        "input_candidate_manifest": _relative_to_project(candidate_paths.manifest),
        "source_prepared_artifact": _relative_to_project(
            prepared_paths["observations"]
        ),
        "source_prepared_artifact_paths": {
            key: _relative_to_project(path) for key, path in prepared_paths.items()
        },
        "selected_series_count": selected_series_count,
        "models": model_names,
        "validation_cutoffs": validation_cutoffs,
        "validation_windows": candidate_manifest.get("validation_windows", []),
        "final_holdout_start": candidate_manifest.get("final_holdout_start"),
        "final_holdout_end": candidate_manifest.get("final_holdout_end"),
        "nominal_levels": [float(level) for level in config.uncertainty.nominal_levels],
        "calibration_method": config.uncertainty.method,
        "calibration_window_count": config.uncertainty.calibration_windows,
        "calibration_cutoffs_by_evaluation_cutoff": _calibration_cutoffs_by_eval(
            calibration_windows
        ),
        "quantile_method": config.uncertainty.quantile_method,
        "residual_grouping": list(config.uncertainty.residual_grouping),
        "fallback_policy": config.uncertainty.insufficient_residual_policy,
        "fallback_hierarchy": [
            "model_horizon_step",
            "model_all_horizon_steps",
            "fail_if_model_pool_insufficient",
        ],
        "expected_forecast_row_count": expected_row_count,
        "actual_forecast_row_count": actual_row_count,
        "output_paths": output_paths.as_relative_strings(),
        "point_metric_definitions": metric_definitions(),
        "interval_metric_definitions": interval_metric_definitions(),
        "calibration_residual_counts": residual_count_summary(calibration_summary),
        "fallback_counts": fallback_counts(calibration_summary),
        "clipping_counts": clipping_counts(
            probabilistic_forecasts,
            config.uncertainty.nominal_levels,
        ),
        "random_seed": config.random_seed,
        "warnings": _build_warnings(config, selected_series_count),
        "demo_subset_warning": _demo_warning(config, selected_series_count),
        "final_holdout_untouched": True,
        "final_holdout_used_for_calibration": False,
        "final_holdout_used_for_interval_evaluation": False,
        "point_forecasts_unchanged_from_candidate_artifact": True,
        "prediction_intervals_implemented": True,
        "inventory_simulation_implemented": False,
        "optimization_implemented": False,
        "synthetic_logistics_variables_used": False,
        "absolute_paths_stored": False,
        "model_selection_statement": (
            "Probabilistic artifacts report point and interval diagnostics only; "
            "no production model is automatically selected."
        ),
        "narrow_interval_warning": (
            "Narrow intervals are not automatically better when empirical coverage "
            "is poor."
        ),
        "interval_metric_row_count": int(len(interval_metrics)),
    }


def build_interval_diagnostics(
    *,
    probabilistic_forecasts: pd.DataFrame,
    interval_metrics: pd.DataFrame,
    calibration_summary: pd.DataFrame,
    candidate_metrics: pd.DataFrame,
    nominal_levels: tuple[float, ...],
) -> dict[str, Any]:
    """Build concise diagnostics for CLI and Streamlit display."""
    return {
        "calibration_residual_counts": residual_count_summary(calibration_summary),
        "fallback_counts": fallback_counts(calibration_summary),
        "clipping_counts": clipping_counts(probabilistic_forecasts, nominal_levels),
        "model_comparison_report": model_comparison_report(
            candidate_metrics,
            interval_metrics,
        ),
    }


def residual_count_summary(calibration_summary: pd.DataFrame) -> dict[str, Any]:
    """Summarize selected residual counts by model and nominal level."""
    if calibration_summary.empty:
        return {}
    records: dict[str, Any] = {}
    grouped = calibration_summary.groupby(["model", "nominal_level"], sort=True)
    for (model, nominal_level), group in grouped:
        key = f"{model}_{float(nominal_level):.2f}"
        records[key] = {
            "minimum": int(group["residual_count"].min()),
            "median": float(group["residual_count"].median()),
            "maximum": int(group["residual_count"].max()),
            "minimum_horizon_specific_available": int(
                group["available_residual_count"].min()
            ),
        }
    return records


def fallback_counts(calibration_summary: pd.DataFrame) -> dict[str, Any]:
    """Count fallback usage by model and nominal level."""
    if calibration_summary.empty:
        return {}
    records: dict[str, Any] = {}
    grouped = calibration_summary.groupby(["model", "nominal_level"], sort=True)
    for (model, nominal_level), group in grouped:
        key = f"{model}_{float(nominal_level):.2f}"
        records[key] = int(group["fallback_used"].astype(bool).sum())
    return records


def clipping_counts(
    probabilistic_forecasts: pd.DataFrame,
    nominal_levels: tuple[float, ...],
) -> dict[str, Any]:
    """Count nonnegative lower-bound clipping by model and nominal level."""
    records: dict[str, Any] = {}
    for nominal_level in nominal_levels:
        label = str(int(round(float(nominal_level) * 100)))
        column = f"lower_bound_was_clipped_{label}"
        if column not in probabilistic_forecasts.columns:
            continue
        grouped = probabilistic_forecasts.groupby("model", sort=True)[column].sum()
        for model, count in grouped.items():
            records[f"{model}_{float(nominal_level):.2f}"] = int(count)
    return records


def model_comparison_report(
    candidate_metrics: pd.DataFrame,
    interval_metrics: pd.DataFrame,
) -> dict[str, Any]:
    """Report point and interval diagnostics without selecting a production model."""
    overall_point = candidate_metrics.loc[
        candidate_metrics["aggregation_level"] == "overall"
    ].copy()
    overall_intervals = interval_metrics.loc[
        interval_metrics["aggregation_level"] == "overall"
    ].copy()
    return {
        "best_point_forecast_wape": _best_point_wape(overall_point),
        "coverage_closest_to_nominal": _best_by_level(
            overall_intervals,
            value_column="coverage_gap",
            score_function=lambda value: abs(float(value)),
        ),
        "narrowest_intervals": _best_by_level(
            overall_intervals,
            value_column="mean_interval_width",
            score_function=lambda value: float(value),
        ),
        "lowest_interval_score": _best_by_level(
            overall_intervals,
            value_column="interval_score",
            score_function=lambda value: float(value),
        ),
        "selection_statement": (
            "These diagnostics are reported for review only; no model is called "
            "production-ready."
        ),
    }


def _best_point_wape(overall_point: pd.DataFrame) -> dict[str, Any] | None:
    if overall_point.empty or "wape" not in overall_point.columns:
        return None
    defined = overall_point.loc[overall_point["wape"].notna()]
    if defined.empty:
        return None
    row = defined.sort_values(["wape", "model"]).iloc[0]
    return {
        "model": str(row["model"]),
        "wape": float(row["wape"]),
    }


def _best_by_level(
    overall_intervals: pd.DataFrame,
    value_column: str,
    score_function: Any,
) -> dict[str, Any]:
    records: dict[str, Any] = {}
    if overall_intervals.empty or value_column not in overall_intervals.columns:
        return records
    for nominal_level, group in overall_intervals.groupby("nominal_level", sort=True):
        defined = group.loc[group[value_column].notna()].copy()
        if defined.empty:
            continue
        defined["_comparison_score"] = defined[value_column].map(score_function)
        row = defined.sort_values(["_comparison_score", "model"]).iloc[0]
        records[f"{float(nominal_level):.2f}"] = {
            "model": str(row["model"]),
            value_column: float(row[value_column]),
        }
    return records


def _calibration_cutoffs_by_eval(
    calibration_windows: dict[pd.Timestamp, tuple[CalibrationWindow, ...]],
) -> dict[str, list[str]]:
    return {
        pd.Timestamp(evaluation_cutoff).date().isoformat(): [
            window.cutoff.date().isoformat() for window in windows
        ]
        for evaluation_cutoff, windows in sorted(calibration_windows.items())
    }


def _build_warnings(
    config: StockPilotConfig,
    selected_series_count: int,
) -> list[str]:
    return [
        (
            "Prediction intervals are calibrated on historical rolling-origin "
            "residuals only; final holdout observations remain untouched."
        ),
        (
            "Intervals are prediction intervals for future demand outcomes, not "
            "confidence intervals for a mean forecast."
        ),
        (
            "Coverage diagnostics are demo-subset validation results and do not "
            "guarantee coverage under arbitrary temporal or distributional drift."
        ),
        _demo_warning(config, selected_series_count),
        "No inventory simulation, replenishment logic, or optimization logic was run.",
    ]


def _demo_warning(config: StockPilotConfig, selected_series_count: int) -> str:
    if (
        config.dataset.output_filename_prefix == "m5_demo"
        or selected_series_count <= 20
    ):
        return (
            "Results are based on a 20-series demonstration subset and are not "
            "portfolio-wide performance or business-impact claims."
        )
    return (
        "Results are validation diagnostics for the configured subset and are not "
        "business-impact claims."
    )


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
        raise ProbabilisticArtifactError(
            f"probabilistic artifacts must not be written under data: {path}"
        )


def _relative_to_project(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(project_root().resolve()))
    except ValueError:
        return path.name
