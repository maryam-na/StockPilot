"""CLI pipeline for candidate model rolling-origin backtests."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from stockpilot.config import StockPilotConfig, load_config
from stockpilot.evaluation.artifacts import output_paths_from_config
from stockpilot.evaluation.backtesting import BacktestResult
from stockpilot.evaluation.candidate_backtesting import (
    CandidateArtifactPaths,
    run_candidate_backtest,
    write_candidate_artifacts,
)
from stockpilot.evaluation.metrics import format_number, format_ratio


@dataclass(frozen=True)
class CandidateBacktestPipelineResult:
    """Result returned by the candidate-backtest CLI pipeline."""

    backtest: BacktestResult
    artifact_paths: CandidateArtifactPaths
    feature_importance: pd.DataFrame
    package_versions: dict[str, str]
    warnings: tuple[str, ...]


def run_candidate_backtest_pipeline(
    config: StockPilotConfig,
    config_path: str | Path,
    artifact_root: Path | None = None,
) -> CandidateBacktestPipelineResult:
    """Load prepared observations, run candidate models, and write artifacts."""
    prepared_paths = output_paths_from_config(config)
    observations_path = prepared_paths["observations"]
    if not observations_path.exists():
        raise FileNotFoundError(
            "Prepared observations artifact not found. Run data preparation first: "
            f"{observations_path}"
        )

    observations = pd.read_parquet(observations_path)
    backtest, feature_importance = run_candidate_backtest(observations, config)
    written = write_candidate_artifacts(
        result=backtest,
        feature_importance=feature_importance,
        config=config,
        config_path=config_path,
        artifact_root=artifact_root,
    )
    return CandidateBacktestPipelineResult(
        backtest=backtest,
        artifact_paths=written.artifact_paths,
        feature_importance=written.feature_importance,
        package_versions=written.package_versions,
        warnings=written.warnings,
    )


def main(argv: list[str] | None = None) -> int:
    """Run the candidate backtest CLI."""
    parser = argparse.ArgumentParser(
        description="Run StockPilot candidate model backtests.",
    )
    parser.add_argument("--config", required=True, help="YAML configuration path.")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        result = run_candidate_backtest_pipeline(config, args.config)
    except Exception as exc:
        print(f"Candidate backtest failed: {exc}", file=sys.stderr)
        return 1

    _print_summary(result)
    return 0


def _print_summary(result: CandidateBacktestPipelineResult) -> None:
    backtest = result.backtest
    print("StockPilot candidate model backtest complete")
    print(f"Package versions: {result.package_versions}")
    print(f"Selected series: {backtest.forecasts['unique_id'].nunique()}")
    print(f"Validation cutoffs: {_format_cutoffs(backtest)}")
    print(
        "Final holdout: "
        f"{backtest.final_holdout_start.date().isoformat()} to "
        f"{backtest.final_holdout_end.date().isoformat()}"
    )
    print(f"Models evaluated: {_format_models(backtest.forecasts)}")
    print(
        "Forecast rows: "
        f"{len(backtest.forecasts)} "
        f"(expected {backtest.expected_forecast_row_count})"
    )
    print("Model runtimes and diagnostics:")
    for row in backtest.model_diagnostics.sort_values(
        ["model", "validation_window"]
    ).to_dict(orient="records"):
        print(
            "  "
            f"{row['model']} window {row['validation_window']}: "
            f"runtime={float(row['model_runtime_seconds']):.3f}s, "
            f"failures={row['failed_series_count']}, "
            f"clipped={row['clipped_prediction_count']}, "
            "missing-price rows="
            f"{row['price_missing_forecast_row_count']}"
        )
    print("Overall metrics by model:")
    overall = backtest.metrics.loc[backtest.metrics["aggregation_level"] == "overall"]
    for row in overall.sort_values("model").to_dict(orient="records"):
        print(
            "  "
            f"{row['model']}: "
            f"MAE={format_number(row['mae'])}, "
            f"RMSE={format_number(row['rmse'])}, "
            f"WAPE={format_ratio(row['wape'])}, "
            f"Bias={format_ratio(row['forecast_bias'])}, "
            "Revenue-weighted WAPE="
            f"{format_ratio(row['revenue_weighted_wape'])}"
        )
    print("Outputs:")
    for label, path in result.artifact_paths.as_relative_strings().items():
        print(f"  {label}: {path}")
    print("Warnings:")
    for warning in result.warnings:
        print(f"  - {warning}")


def _format_cutoffs(backtest: BacktestResult) -> str:
    return ", ".join(window.cutoff.date().isoformat() for window in backtest.windows)


def _format_models(forecasts: pd.DataFrame) -> str:
    return ", ".join(sorted(forecasts["model"].astype(str).unique()))


if __name__ == "__main__":
    raise SystemExit(main())
