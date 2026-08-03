"""CLI pipeline for inventory service-cost trade-off analysis."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from stockpilot.config import StockPilotConfig, load_config
from stockpilot.inventory.analysis import (
    InventoryAnalysisArtifactPaths,
    InventoryAnalysisResult,
    run_inventory_results_analysis,
    write_inventory_analysis_artifacts,
)
from stockpilot.inventory.artifacts import inventory_artifact_paths
from stockpilot.uncertainty.artifacts import probabilistic_artifact_paths


@dataclass(frozen=True)
class InventoryPolicyAnalysisPipelineResult:
    """Result returned by the inventory policy-analysis CLI pipeline."""

    analysis: InventoryAnalysisResult
    artifact_paths: InventoryAnalysisArtifactPaths
    policy_analysis: dict[str, Any]


def run_inventory_policy_analysis_pipeline(
    config: StockPilotConfig,
    config_path: str | Path,
    artifact_root: Path | None = None,
) -> InventoryPolicyAnalysisPipelineResult:
    """Load existing artifacts, compute service-cost analysis, and write outputs."""
    inputs = _load_inputs(config, artifact_root=artifact_root)
    analysis = run_inventory_results_analysis(
        replication_metrics=inputs["replication_metrics"],
        summary=inputs["summary"],
        scenarios=inputs["scenarios"],
        lead_time_draws=inputs["lead_time_draws"],
        probabilistic_forecasts=inputs["probabilistic_forecasts"],
        inventory_manifest=inputs["inventory_manifest"],
        config=config,
    )
    artifact_paths, payload = write_inventory_analysis_artifacts(
        result=analysis,
        config=config,
        config_path=config_path,
        artifact_root=artifact_root,
    )
    return InventoryPolicyAnalysisPipelineResult(
        analysis=analysis,
        artifact_paths=artifact_paths,
        policy_analysis=payload,
    )


def main(argv: list[str] | None = None) -> int:
    """Run the inventory service-cost analysis CLI."""
    parser = argparse.ArgumentParser(
        description="Run StockPilot inventory service-cost trade-off analysis.",
    )
    parser.add_argument("--config", required=True, help="YAML configuration path.")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        result = run_inventory_policy_analysis_pipeline(config, args.config)
    except Exception as exc:
        print(f"Inventory policy analysis failed: {exc}", file=sys.stderr)
        return 1

    _print_summary(result)
    return 0


def _load_inputs(
    config: StockPilotConfig,
    artifact_root: Path | None,
) -> dict[str, Any]:
    inventory_paths = inventory_artifact_paths(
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
        "inventory manifest": inventory_paths.manifest,
        "probabilistic forecasts": probabilistic_paths.forecasts,
    }
    missing = [
        f"{label}: {path}"
        for label, path in required_paths.items()
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Required inventory analysis input artifacts are missing. "
            "Run inventory simulation first; do not rerun forecasting for this "
            f"analysis: {missing}"
        )
    inventory_manifest = json.loads(
        inventory_paths.manifest.read_text(encoding="utf-8")
    )
    if not isinstance(inventory_manifest, dict):
        raise ValueError("inventory manifest must be a JSON object")
    return {
        "scenarios": pd.read_parquet(inventory_paths.logistics_scenarios),
        "lead_time_draws": pd.read_parquet(inventory_paths.lead_time_draws),
        "replication_metrics": pd.read_parquet(inventory_paths.replication_metrics),
        "summary": pd.read_parquet(inventory_paths.summary),
        "inventory_manifest": inventory_manifest,
        "probabilistic_forecasts": pd.read_parquet(probabilistic_paths.forecasts),
    }


def _print_summary(result: InventoryPolicyAnalysisPipelineResult) -> None:
    print("StockPilot inventory service-cost analysis complete")
    policy_model = result.analysis.micro_macro_metrics.loc[
        result.analysis.micro_macro_metrics["aggregation_level"] == "policy_model"
    ].sort_values(["policy", "forecast_model"])
    print("Macro and micro metrics by policy/model:")
    for row in policy_model.to_dict(orient="records"):
        print(
            "  "
            f"{row['policy']} / {row['forecast_model']}: "
            f"macro_fill={float(row['macro_mean_series_fill_rate']):.2%}, "
            f"micro_fill={float(row['micro_fill_rate']):.2%}, "
            f"mean_cost={float(row['macro_mean_series_operating_cost']):.4f}, "
            f"total_cost={float(row['micro_total_operating_cost']):.4f}"
        )

    print("95% service target analysis:")
    for row in result.analysis.service_target_analysis.to_dict(orient="records"):
        print(
            "  "
            f"{row['policy']} / {row['forecast_model']}: "
            f"macro_fill={float(row['macro_fill_rate']):.2%}, "
            f"micro_fill={float(row['micro_fill_rate']):.2%}, "
            "series/cutoff_attainment="
            f"{float(row['series_cutoff_fill_rate_attainment_rate']):.2%}, "
            "replication_attainment="
            f"{float(row['replication_fill_rate_attainment_rate']):.2%}"
        )

    print("Pareto-efficient combinations:")
    pareto = result.analysis.pareto_frontier
    efficient = pareto.loc[pareto["is_pareto_efficient"]].copy()
    for frontier_name, group in efficient.groupby("frontier_name", sort=True):
        labels = [
            f"{row['policy']} / {row['forecast_model']}"
            for row in group.to_dict(orient="records")
        ]
        print(f"  {frontier_name}: {', '.join(labels)}")

    print("Sensitivity summary:")
    sensitivity = result.analysis.policy_sensitivity
    best = sensitivity.sort_values(
        ["total_operating_cost", "forecast_model", "interval_level"],
    ).iloc[0]
    print(
        "  lowest total cost: "
        f"{best['forecast_model']} "
        f"interval={float(best['interval_level']):.0%} "
        f"lambda={float(best['service_multiplier']):.2f} "
        f"micro_fill={float(best['micro_fill_rate']):.2%} "
        f"total_cost={float(best['total_operating_cost']):.4f}"
    )

    costs = result.policy_analysis["cost_distributions"]
    print("Synthetic cost distributions:")
    for label, distribution in costs["distributions"].items():
        print(
            "  "
            f"{label}: min={distribution['min']}, median={distribution['median']}, "
            f"mean={distribution['mean']}, max={distribution['max']}"
        )
    print(f"Cost ratio interpretation: {costs['interpretation']}")

    print("Outputs:")
    for label, path in result.artifact_paths.as_relative_strings().items():
        print(f"  {label}: {path}")
    print("Warnings:")
    for warning in result.policy_analysis.get("warnings", []):
        print(f"  - {warning}")


if __name__ == "__main__":
    raise SystemExit(main())
