"""CLI pipeline for baseline rolling-origin backtests."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from stockpilot.config import StockPilotConfig, load_config
from stockpilot.evaluation.artifacts import (
    BacktestArtifactPaths,
    output_paths_from_config,
    write_backtest_artifacts,
)
from stockpilot.evaluation.backtesting import BacktestResult, run_backtest
from stockpilot.evaluation.metrics import format_number, format_ratio
from stockpilot.forecasting.baselines import baseline_models


@dataclass(frozen=True)
class BaselineBacktestPipelineResult:
    """Result returned by the baseline-backtest CLI pipeline."""

    backtest: BacktestResult
    artifact_paths: BacktestArtifactPaths
    warnings: tuple[str, ...]


def run_baseline_backtest_pipeline(
    config: StockPilotConfig,
    config_path: str | Path,
    artifact_root: Path | None = None,
) -> BaselineBacktestPipelineResult:
    """Load prepared observations, run baselines, and write artifacts."""
    prepared_paths = output_paths_from_config(config)
    observations_path = prepared_paths["observations"]
    if not observations_path.exists():
        raise FileNotFoundError(
            "Prepared observations artifact not found. Run data preparation first: "
            f"{observations_path}"
        )

    observations = pd.read_parquet(observations_path)
    models = baseline_models(config.forecasting.seasonal_naive_periods)
    backtest = run_backtest(observations, config, models)
    artifact_paths = write_backtest_artifacts(
        result=backtest,
        config=config,
        config_path=config_path,
        artifact_root=artifact_root,
    )
    warnings = (
        (
            "Final holdout observations were excluded from validation forecasts "
            "and metrics."
        ),
        "Results are demo-subset metrics when using configs/demo.yaml.",
        "No AutoETS, LightGBM, inventory simulation, or optimization logic was run.",
    )
    return BaselineBacktestPipelineResult(
        backtest=backtest,
        artifact_paths=artifact_paths,
        warnings=warnings,
    )


def main(argv: list[str] | None = None) -> int:
    """Run the baseline backtest CLI."""
    parser = argparse.ArgumentParser(
        description="Run StockPilot leakage-safe baseline backtests.",
    )
    parser.add_argument("--config", required=True, help="YAML configuration path.")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        result = run_baseline_backtest_pipeline(config, args.config)
    except Exception as exc:
        print(f"Baseline backtest failed: {exc}", file=sys.stderr)
        return 1

    _print_summary(result)
    return 0


def _print_summary(result: BaselineBacktestPipelineResult) -> None:
    backtest = result.backtest
    print("StockPilot baseline backtest complete")
    print(f"Selected series: {backtest.forecasts['unique_id'].nunique()}")
    print(f"Validation cutoffs: {_format_cutoffs(backtest)}")
    print(
        "Final holdout: "
        f"{backtest.final_holdout_start.date().isoformat()} to "
        f"{backtest.final_holdout_end.date().isoformat()}"
    )
    print(f"Models evaluated: {_format_models(backtest.forecasts['model'].unique())}")
    print(
        "Forecast rows: "
        f"{len(backtest.forecasts)} "
        f"(expected {backtest.expected_forecast_row_count})"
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


def _format_models(models: Iterable[object]) -> str:
    return ", ".join(sorted(str(model) for model in models))


if __name__ == "__main__":
    raise SystemExit(main())
