"""CLI pipeline for constrained replenishment optimization."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ortools
import pandas as pd

from stockpilot.config import StockPilotConfig, load_config
from stockpilot.inventory.analysis import inventory_analysis_artifact_paths
from stockpilot.inventory.artifacts import inventory_artifact_paths
from stockpilot.optimization.artifacts import (
    OptimizationArtifactPaths,
    write_optimization_artifacts,
)
from stockpilot.optimization.models import OptimizationFrames
from stockpilot.optimization.portfolio_simulator import (
    run_portfolio_optimization_simulation,
)
from stockpilot.uncertainty.artifacts import probabilistic_artifact_paths


@dataclass(frozen=True)
class OptimizationInputBundle:
    """Existing artifacts used by the optimization pipeline."""

    scenarios: pd.DataFrame
    lead_time_draws: pd.DataFrame
    probabilistic_forecasts: pd.DataFrame
    inventory_manifest: dict[str, Any]
    policy_analysis: dict[str, Any]


@dataclass(frozen=True)
class ReplenishmentOptimizationPipelineResult:
    """Result returned by the replenishment optimization CLI pipeline."""

    inputs: OptimizationInputBundle
    frames: OptimizationFrames
    artifact_paths: OptimizationArtifactPaths
    manifest: dict[str, Any]


def run_replenishment_optimization_pipeline(
    config: StockPilotConfig,
    config_path: str | Path,
    artifact_root: Path | None = None,
) -> ReplenishmentOptimizationPipelineResult:
    """Load existing artifacts, optimize replenishment, and write outputs."""
    if not config.optimization.enabled:
        raise ValueError("optimization.enabled must be true for this pipeline")
    inputs = _load_inputs(config, artifact_root=artifact_root)
    frames = run_portfolio_optimization_simulation(
        scenarios=inputs.scenarios,
        lead_time_draws=inputs.lead_time_draws,
        probabilistic_forecasts=inputs.probabilistic_forecasts,
        inventory_manifest=inputs.inventory_manifest,
        config=config,
        ortools_version=str(getattr(ortools, "__version__", "unknown")),
    )
    artifact_paths, manifest = write_optimization_artifacts(
        frames=frames,
        config=config,
        config_path=config_path,
        artifact_root=artifact_root,
    )
    return ReplenishmentOptimizationPipelineResult(
        inputs=inputs,
        frames=frames,
        artifact_paths=artifact_paths,
        manifest=manifest,
    )


def main(argv: list[str] | None = None) -> int:
    """Run the constrained replenishment optimization CLI."""
    parser = argparse.ArgumentParser(
        description="Run StockPilot constrained replenishment optimization.",
    )
    parser.add_argument("--config", required=True, help="YAML configuration path.")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        result = run_replenishment_optimization_pipeline(config, args.config)
    except Exception as exc:
        print(f"Replenishment optimization failed: {exc}", file=sys.stderr)
        return 1

    _print_summary(result)
    return 0


def _load_inputs(
    config: StockPilotConfig,
    artifact_root: Path | None,
) -> OptimizationInputBundle:
    inventory_paths = inventory_artifact_paths(
        config.dataset.output_filename_prefix,
        artifact_root=artifact_root,
    )
    analysis_paths = inventory_analysis_artifact_paths(
        config.dataset.output_filename_prefix,
        artifact_root=artifact_root,
    )
    probabilistic_paths = probabilistic_artifact_paths(
        config.dataset.output_filename_prefix,
        artifact_root=artifact_root,
    )
    required_paths = {
        "logistics scenarios": inventory_paths.logistics_scenarios,
        "lead-time draws": inventory_paths.lead_time_draws,
        "inventory replication metrics": inventory_paths.replication_metrics,
        "inventory summary": inventory_paths.summary,
        "inventory daily trace": inventory_paths.daily_trace,
        "replenishment recommendations": inventory_paths.replenishment_recommendations,
        "inventory manifest": inventory_paths.manifest,
        "micro/macro policy analysis": analysis_paths.micro_macro_metrics,
        "service-target analysis": analysis_paths.service_target_analysis,
        "inventory Pareto frontier": analysis_paths.pareto_frontier,
        "policy sensitivity": analysis_paths.policy_sensitivity,
        "policy-analysis JSON": analysis_paths.policy_analysis,
        "probabilistic forecasts": probabilistic_paths.forecasts,
    }
    missing = [
        f"{label}: {path}"
        for label, path in required_paths.items()
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Required optimization input artifacts are missing or incompatible. "
            "Run inventory simulation and inventory policy analysis first; do "
            f"not rerun forecasting for this step: {missing}"
        )
    inventory_manifest = _read_json_object(
        inventory_paths.manifest,
        "inventory manifest",
    )
    policy_analysis = _read_json_object(
        analysis_paths.policy_analysis,
        "inventory policy analysis",
    )
    return OptimizationInputBundle(
        scenarios=pd.read_parquet(inventory_paths.logistics_scenarios),
        lead_time_draws=pd.read_parquet(inventory_paths.lead_time_draws),
        probabilistic_forecasts=pd.read_parquet(probabilistic_paths.forecasts),
        inventory_manifest=inventory_manifest,
        policy_analysis=policy_analysis,
    )


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _print_summary(result: ReplenishmentOptimizationPipelineResult) -> None:
    manifest = result.manifest
    run_summary = result.frames.run_summary
    decisions = result.frames.decisions
    print("StockPilot constrained replenishment optimization complete")
    print(f"OR-Tools version: {manifest['ortools_version']}")
    print(f"Solver: {manifest['solver_type']} settings={manifest['solver_settings']}")
    print("Source policy/model combinations:")
    for source in manifest["source_policy_models"]:
        print(f"  {source['policy']} / {source['forecast_model']}")
    print(f"Constraint scenarios: {', '.join(manifest['constraint_scenarios'].keys())}")
    print(
        "Final holdout: "
        f"{manifest.get('final_holdout_start', 'unknown')} to "
        f"{manifest.get('final_holdout_end', 'unknown')}"
    )
    print(f"Solver-run count: {len(run_summary)}")
    print(f"Decision-row count: {len(decisions)}")
    print(f"Solver-status counts: {manifest['solver_status_counts']}")
    print(f"Average solve time: {run_summary['solve_time_seconds'].mean():.4f}s")
    print(
        f"Budget-binding percentage: {float(run_summary['budget_binding'].mean()):.2%}"
    )
    print(
        "Capacity-binding percentage: "
        f"{float(run_summary['capacity_binding'].mean()):.2%}"
    )
    allocation = run_summary.groupby("constraint_scenario", sort=True)[
        "allocation_rate"
    ].mean()
    print("Allocation rate by scenario:")
    for scenario, value in allocation.items():
        print(f"  {scenario}: {float(value):.2%}")
    print("Micro fill rate and operating cost by scenario/source:")
    for row in manifest["scenario_source_metrics"]:
        print(
            "  "
            f"{row['constraint_scenario']} | "
            f"{row['source_policy']} / {row['source_forecast_model']}: "
            f"micro_fill={float(row['micro_fill_rate']):.2%}, "
            f"operating_cost={float(row['total_operating_cost']):.4f}"
        )
    print("Outputs:")
    for label, path in result.artifact_paths.as_relative_strings().items():
        print(f"  {label}: {path}")
    print("Warnings:")
    for warning in manifest.get("warnings", []):
        print(f"  - {warning}")


if __name__ == "__main__":
    raise SystemExit(main())
