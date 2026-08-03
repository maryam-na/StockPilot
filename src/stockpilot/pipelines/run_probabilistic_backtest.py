"""CLI pipeline for conformal probabilistic backtests."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from stockpilot.config import StockPilotConfig, load_config
from stockpilot.evaluation.artifacts import output_paths_from_config
from stockpilot.evaluation.candidate_backtesting import (
    candidate_artifact_paths,
)
from stockpilot.uncertainty.artifacts import (
    ProbabilisticArtifactPaths,
    clipping_counts,
    fallback_counts,
    residual_count_summary,
    write_probabilistic_artifacts,
)
from stockpilot.uncertainty.calibration import (
    CalibrationResult,
    build_calibration_summary,
    build_probabilistic_forecasts,
    generate_calibration_residuals,
    validate_candidate_forecasts,
    validate_candidate_matches_windows,
    validation_windows_for_probabilistic_backtest,
)
from stockpilot.uncertainty.metrics import compute_all_interval_metrics
from stockpilot.uncertainty.validation import CalibrationWindow


@dataclass(frozen=True)
class ProbabilisticBacktestPipelineResult:
    """Result returned by the probabilistic-backtest CLI pipeline."""

    probabilistic_forecasts: pd.DataFrame
    interval_metrics: pd.DataFrame
    calibration_summary: pd.DataFrame
    calibration: CalibrationResult
    calibration_windows: dict[pd.Timestamp, tuple[CalibrationWindow, ...]]
    artifact_paths: ProbabilisticArtifactPaths
    manifest: dict[str, Any]
    diagnostics: dict[str, Any]
    package_versions: dict[str, str]
    warnings: tuple[str, ...]


def run_probabilistic_backtest_pipeline(
    config: StockPilotConfig,
    config_path: str | Path,
    artifact_root: Path | None = None,
) -> ProbabilisticBacktestPipelineResult:
    """Load candidate forecasts, calibrate intervals, and write artifacts."""
    if not config.uncertainty.enabled:
        raise ValueError("uncertainty.enabled must be true for this pipeline")

    prepared_paths = output_paths_from_config(config)
    observations_path = prepared_paths["observations"]
    if not observations_path.exists():
        raise FileNotFoundError(
            "Prepared observations artifact not found. Run data preparation first: "
            f"{observations_path}"
        )

    candidate_paths = candidate_artifact_paths(
        config.dataset.output_filename_prefix,
        artifact_root=artifact_root,
    )
    if not candidate_paths.forecasts.exists():
        raise FileNotFoundError(
            "Candidate forecast artifact not found. Run candidate backtesting first: "
            f"{candidate_paths.forecasts}"
        )
    if not candidate_paths.metrics_parquet.exists():
        raise FileNotFoundError(
            "Candidate metric artifact not found. Run candidate backtesting first: "
            f"{candidate_paths.metrics_parquet}"
        )

    observations = pd.read_parquet(observations_path)
    candidate_forecasts = validate_candidate_forecasts(
        pd.read_parquet(candidate_paths.forecasts),
        config,
    )
    candidate_metrics = pd.read_parquet(candidate_paths.metrics_parquet)
    evaluation_windows = validation_windows_for_probabilistic_backtest(
        observations,
        config,
    )
    validate_candidate_matches_windows(candidate_forecasts, evaluation_windows)

    calibration = generate_calibration_residuals(
        observations,
        config,
        evaluation_windows,
    )
    calibration_summary = build_calibration_summary(
        candidate_forecasts,
        calibration.residuals,
        config,
    )
    probabilistic_forecasts = build_probabilistic_forecasts(
        candidate_forecasts,
        calibration_summary,
        config,
    )
    interval_metrics = compute_all_interval_metrics(
        probabilistic_forecasts,
        config.uncertainty.nominal_levels,
    )

    written = write_probabilistic_artifacts(
        probabilistic_forecasts=probabilistic_forecasts,
        interval_metrics=interval_metrics,
        calibration_summary=calibration_summary,
        calibration_windows=calibration.calibration_windows,
        candidate_metrics=candidate_metrics,
        config=config,
        config_path=config_path,
        artifact_root=artifact_root,
    )
    return ProbabilisticBacktestPipelineResult(
        probabilistic_forecasts=probabilistic_forecasts,
        interval_metrics=interval_metrics,
        calibration_summary=calibration_summary,
        calibration=calibration,
        calibration_windows=calibration.calibration_windows,
        artifact_paths=written.artifact_paths,
        manifest=written.manifest,
        diagnostics=written.diagnostics,
        package_versions=written.package_versions,
        warnings=written.warnings,
    )


def main(argv: list[str] | None = None) -> int:
    """Run the probabilistic backtest CLI."""
    parser = argparse.ArgumentParser(
        description="Run StockPilot conformal probabilistic backtests.",
    )
    parser.add_argument("--config", required=True, help="YAML configuration path.")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        result = run_probabilistic_backtest_pipeline(config, args.config)
    except Exception as exc:
        print(f"Probabilistic backtest failed: {exc}", file=sys.stderr)
        return 1

    _print_summary(result)
    return 0


def _print_summary(result: ProbabilisticBacktestPipelineResult) -> None:
    forecasts = result.probabilistic_forecasts
    print("StockPilot probabilistic backtest complete")
    print(f"Package versions: {result.package_versions}")
    print(f"Models evaluated: {_format_models(forecasts)}")
    print(f"Evaluation cutoffs: {_format_cutoffs(forecasts)}")
    print("Calibration cutoffs:")
    for evaluation_cutoff, windows in sorted(result.calibration_windows.items()):
        calibration_cutoffs = ", ".join(
            window.cutoff.date().isoformat() for window in windows
        )
        print(f"  {evaluation_cutoff.date().isoformat()}: {calibration_cutoffs}")
    print(
        "Final holdout: "
        f"{result.manifest.get('final_holdout_start', 'unknown')} to "
        f"{result.manifest.get('final_holdout_end', 'unknown')}"
    )
    print(
        "Forecast rows: "
        f"{len(forecasts)} "
        f"(expected {result.manifest.get('expected_forecast_row_count', 'unknown')})"
    )
    print(f"Residual counts: {residual_count_summary(result.calibration_summary)}")
    print(f"Fallback counts: {fallback_counts(result.calibration_summary)}")
    print(
        "Lower-bound clipping counts: "
        f"{clipping_counts(forecasts, _nominal_levels(result))}"
    )
    print("Overall interval metrics by model and level:")
    overall = result.interval_metrics.loc[
        result.interval_metrics["aggregation_level"] == "overall"
    ].copy()
    for row in overall.sort_values(["nominal_level", "model"]).to_dict(
        orient="records"
    ):
        print(
            "  "
            f"{row['model']} level {float(row['nominal_level']):.0%}: "
            f"coverage={float(row['empirical_coverage']):.2%}, "
            f"gap={float(row['coverage_gap']):+.2%}, "
            f"mean_width={float(row['mean_interval_width']):.4f}, "
            f"interval_score={float(row['interval_score']):.4f}"
        )
    print("Outputs:")
    for label, path in result.artifact_paths.as_relative_strings().items():
        print(f"  {label}: {path}")
    print("Warnings:")
    for warning in result.warnings:
        print(f"  - {warning}")


def _format_models(forecasts: pd.DataFrame) -> str:
    return ", ".join(sorted(forecasts["model"].astype(str).unique()))


def _format_cutoffs(forecasts: pd.DataFrame) -> str:
    return ", ".join(
        pd.Timestamp(cutoff).date().isoformat()
        for cutoff in sorted(forecasts["cutoff"].unique())
    )


def _nominal_levels(
    result: ProbabilisticBacktestPipelineResult,
) -> tuple[float, ...]:
    return tuple(
        sorted(
            float(level) for level in result.interval_metrics["nominal_level"].unique()
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
