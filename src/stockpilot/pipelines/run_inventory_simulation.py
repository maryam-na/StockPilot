"""CLI pipeline for synthetic lost-sales inventory simulation."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from stockpilot.config import StockPilotConfig, load_config
from stockpilot.evaluation.artifacts import output_paths_from_config
from stockpilot.evaluation.candidate_backtesting import candidate_artifact_paths
from stockpilot.inventory.artifacts import (
    InventoryArtifactPaths,
    write_inventory_artifacts,
)
from stockpilot.inventory.comparison import build_inventory_comparison
from stockpilot.inventory.metrics import summarize_replication_metrics
from stockpilot.inventory.models import policy_model_combinations
from stockpilot.inventory.simulator import run_lost_sales_simulation
from stockpilot.logistics.scenarios import (
    build_lead_time_draws,
    build_logistics_scenarios,
)
from stockpilot.logistics.validation import (
    InventoryInputBundle,
    validate_inventory_source_artifacts,
)
from stockpilot.uncertainty.artifacts import probabilistic_artifact_paths


@dataclass(frozen=True)
class InventorySimulationPipelineResult:
    """Result returned by the inventory-simulation CLI pipeline."""

    inputs: InventoryInputBundle
    scenarios: pd.DataFrame
    lead_time_draws: pd.DataFrame
    replication_metrics: pd.DataFrame
    summary: pd.DataFrame
    daily_trace: pd.DataFrame
    replenishment_recommendations: pd.DataFrame
    comparison: dict[str, Any]
    artifact_paths: InventoryArtifactPaths
    manifest: dict[str, Any]


def run_inventory_simulation_pipeline(
    config: StockPilotConfig,
    config_path: str | Path,
    artifact_root: Path | None = None,
) -> InventorySimulationPipelineResult:
    """Load forecast artifacts, run inventory simulation, and write outputs."""
    if not config.inventory_simulation.enabled:
        raise ValueError("inventory_simulation.enabled must be true for this pipeline")
    if config.inventory_simulation.service_mode != "lost_sales":
        raise ValueError("only lost_sales inventory simulation is implemented")

    inputs = _load_and_validate_inputs(config, artifact_root=artifact_root)
    scenarios = build_logistics_scenarios(
        inputs.observations,
        inputs.probabilistic_forecasts,
        config,
    )
    lead_time_draws = build_lead_time_draws(scenarios, config)
    simulation = run_lost_sales_simulation(
        scenarios=scenarios,
        lead_time_draws=lead_time_draws,
        probabilistic_forecasts=inputs.probabilistic_forecasts,
        config=config,
    )
    summary = summarize_replication_metrics(simulation.replication_metrics)
    comparison = build_inventory_comparison(summary)
    artifact_paths, manifest = write_inventory_artifacts(
        scenarios=scenarios,
        lead_time_draws=lead_time_draws,
        replication_metrics=simulation.replication_metrics,
        summary=summary,
        daily_trace=simulation.daily_trace,
        replenishment_recommendations=simulation.replenishment_recommendations,
        comparison=comparison,
        interval_manifest=inputs.interval_manifest,
        config=config,
        config_path=config_path,
        artifact_root=artifact_root,
    )
    return InventorySimulationPipelineResult(
        inputs=inputs,
        scenarios=scenarios,
        lead_time_draws=lead_time_draws,
        replication_metrics=simulation.replication_metrics,
        summary=summary,
        daily_trace=simulation.daily_trace,
        replenishment_recommendations=simulation.replenishment_recommendations,
        comparison=comparison,
        artifact_paths=artifact_paths,
        manifest=manifest,
    )


def main(argv: list[str] | None = None) -> int:
    """Run the inventory simulation CLI."""
    parser = argparse.ArgumentParser(
        description="Run StockPilot synthetic inventory simulation.",
    )
    parser.add_argument("--config", required=True, help="YAML configuration path.")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        result = run_inventory_simulation_pipeline(config, args.config)
    except Exception as exc:
        print(f"Inventory simulation failed: {exc}", file=sys.stderr)
        return 1

    _print_summary(result)
    return 0


def _load_and_validate_inputs(
    config: StockPilotConfig,
    artifact_root: Path | None,
) -> InventoryInputBundle:
    prepared_paths = output_paths_from_config(config)
    candidate_paths = candidate_artifact_paths(
        config.dataset.output_filename_prefix,
        artifact_root=artifact_root,
    )
    probabilistic_paths = probabilistic_artifact_paths(
        config.dataset.output_filename_prefix,
        artifact_root=artifact_root,
    )
    required_paths = {
        "prepared observations": prepared_paths["observations"],
        "series metadata": prepared_paths["series_metadata"],
        "candidate forecasts": candidate_paths.forecasts,
        "candidate metrics": candidate_paths.metrics_parquet,
        "probabilistic forecasts": probabilistic_paths.forecasts,
        "interval metrics": probabilistic_paths.interval_metrics_parquet,
        "interval manifest": probabilistic_paths.manifest,
    }
    missing = [
        f"{label}: {path}"
        for label, path in required_paths.items()
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Required inventory input artifacts are missing. "
            "Run data preparation, candidate backtesting, and probabilistic "
            f"backtesting first: {missing}"
        )
    interval_manifest = json.loads(
        probabilistic_paths.manifest.read_text(encoding="utf-8")
    )
    if not isinstance(interval_manifest, dict):
        raise ValueError("interval manifest must be a JSON object")
    return validate_inventory_source_artifacts(
        observations=pd.read_parquet(prepared_paths["observations"]),
        series_metadata=pd.read_parquet(prepared_paths["series_metadata"]),
        candidate_forecasts=pd.read_parquet(candidate_paths.forecasts),
        probabilistic_forecasts=pd.read_parquet(probabilistic_paths.forecasts),
        candidate_metrics=pd.read_parquet(candidate_paths.metrics_parquet),
        interval_metrics=pd.read_parquet(probabilistic_paths.interval_metrics_parquet),
        interval_manifest=interval_manifest,
        config=config,
    )


def _print_summary(result: InventorySimulationPipelineResult) -> None:
    expected_counts = result.manifest.get("expected_row_counts", {})
    actual_counts = result.manifest.get("actual_row_counts", {})
    print("StockPilot inventory simulation complete")
    print(
        "Series: "
        f"{result.manifest['selected_series_count']}; "
        f"cutoffs: {', '.join(result.manifest['validation_cutoffs'])}"
    )
    print(
        "Final holdout: "
        f"{result.manifest.get('final_holdout_start', 'unknown')} to "
        f"{result.manifest.get('final_holdout_end', 'unknown')}"
    )
    print(
        "Policy/model combinations: "
        f"{len(policy_model_combinations())}; "
        f"replications: {result.manifest['simulation_replications']}"
    )
    print(f"Expected row counts: {expected_counts}")
    print(f"Actual row counts: {actual_counts}")
    print("Mean inventory metrics by policy/model:")
    portfolio = (
        result.summary.groupby(["policy", "forecast_model"], sort=True)
        .agg(
            fill_rate=("fill_rate_mean", "mean"),
            lost_units=("lost_units_mean", "mean"),
            total_operating_cost=("total_operating_cost_mean", "mean"),
        )
        .reset_index()
        .sort_values(["policy", "forecast_model"])
    )
    for row in portfolio.to_dict(orient="records"):
        print(
            "  "
            f"{row['policy']} / {row['forecast_model']}: "
            f"fill_rate={float(row['fill_rate']):.2%}, "
            f"lost_units={float(row['lost_units']):.4f}, "
            f"operating_cost={float(row['total_operating_cost']):.4f}"
        )
    print("Outputs:")
    for label, path in result.artifact_paths.as_relative_strings().items():
        print(f"  {label}: {path}")
    print("Warnings:")
    for warning in result.manifest.get("warnings", []):
        print(f"  - {warning}")


if __name__ == "__main__":
    raise SystemExit(main())
