"""Artifact paths, writers, and manifests for constrained optimization."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from stockpilot import __version__
from stockpilot.config import StockPilotConfig
from stockpilot.optimization.models import OptimizationError, OptimizationFrames
from stockpilot.optimization.portfolio_simulator import lead_time_review_count
from stockpilot.optimization.validation import validate_artifact_write_path
from stockpilot.paths import artifacts_dir, project_root


@dataclass(frozen=True)
class OptimizationArtifactPaths:
    """Paths written by the replenishment optimization pipeline."""

    portfolio_constraints: Path
    decisions: Path
    run_summary: Path
    optimized_replication_metrics: Path
    optimized_summary: Path
    optimized_daily_trace: Path
    comparison: Path
    manifest: Path

    def as_relative_strings(self) -> dict[str, str]:
        """Return artifact paths without absolute user-specific prefixes."""
        return {
            "portfolio_constraints": _relative_to_project(self.portfolio_constraints),
            "decisions": _relative_to_project(self.decisions),
            "run_summary": _relative_to_project(self.run_summary),
            "optimized_replication_metrics": _relative_to_project(
                self.optimized_replication_metrics
            ),
            "optimized_summary": _relative_to_project(self.optimized_summary),
            "optimized_daily_trace": _relative_to_project(self.optimized_daily_trace),
            "comparison": _relative_to_project(self.comparison),
            "manifest": _relative_to_project(self.manifest),
        }


def optimization_artifact_paths(
    output_filename_prefix: str,
    artifact_root: Path | None = None,
) -> OptimizationArtifactPaths:
    """Return deterministic optimization artifact paths for a configured prefix."""
    root = artifacts_dir() if artifact_root is None else artifact_root
    optimization_root = root / "optimization"
    return OptimizationArtifactPaths(
        portfolio_constraints=optimization_root
        / f"{output_filename_prefix}_portfolio_constraints.parquet",
        decisions=optimization_root
        / f"{output_filename_prefix}_optimization_decisions.parquet",
        run_summary=optimization_root
        / f"{output_filename_prefix}_optimization_run_summary.parquet",
        optimized_replication_metrics=optimization_root
        / f"{output_filename_prefix}_optimized_inventory_replication_metrics.parquet",
        optimized_summary=optimization_root
        / f"{output_filename_prefix}_optimized_inventory_summary.parquet",
        optimized_daily_trace=optimization_root
        / f"{output_filename_prefix}_optimized_inventory_daily_trace.parquet",
        comparison=optimization_root
        / f"{output_filename_prefix}_optimization_comparison.json",
        manifest=optimization_root
        / f"{output_filename_prefix}_optimization_manifest.json",
    )


def write_optimization_artifacts(
    *,
    frames: OptimizationFrames,
    config: StockPilotConfig,
    config_path: str | Path,
    artifact_root: Path | None = None,
) -> tuple[OptimizationArtifactPaths, dict[str, Any]]:
    """Write constrained optimization parquet/JSON artifacts and manifest."""
    paths = optimization_artifact_paths(
        config.dataset.output_filename_prefix,
        artifact_root=artifact_root,
    )
    for artifact_path in (
        paths.portfolio_constraints,
        paths.decisions,
        paths.run_summary,
        paths.optimized_replication_metrics,
        paths.optimized_summary,
        paths.optimized_daily_trace,
        paths.comparison,
        paths.manifest,
    ):
        validate_artifact_write_path(artifact_path)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)

    expected_counts = expected_optimization_row_counts(
        portfolio_constraints=frames.portfolio_constraints,
        decisions=frames.decisions,
        config=config,
    )
    actual_counts = {
        "portfolio_constraints": int(len(frames.portfolio_constraints)),
        "optimization_decisions": int(len(frames.decisions)),
        "optimization_run_summary": int(len(frames.run_summary)),
        "optimized_inventory_replication_metrics": int(
            len(frames.optimized_replication_metrics)
        ),
        "optimized_inventory_summary": int(len(frames.optimized_summary)),
        "optimized_inventory_daily_trace": int(len(frames.optimized_daily_trace)),
    }
    _validate_row_counts(expected_counts, actual_counts)

    frames.portfolio_constraints.to_parquet(paths.portfolio_constraints, index=False)
    frames.decisions.to_parquet(paths.decisions, index=False)
    frames.run_summary.to_parquet(paths.run_summary, index=False)
    frames.optimized_replication_metrics.to_parquet(
        paths.optimized_replication_metrics,
        index=False,
    )
    frames.optimized_summary.to_parquet(paths.optimized_summary, index=False)
    frames.optimized_daily_trace.to_parquet(paths.optimized_daily_trace, index=False)
    paths.comparison.write_text(
        json.dumps(_json_safe(frames.comparison), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    manifest = _finalize_manifest(
        frames.manifest,
        config=config,
        config_path=config_path,
        output_paths=paths,
        expected_counts=expected_counts,
        actual_counts=actual_counts,
    )
    paths.manifest.write_text(
        json.dumps(_json_safe(manifest), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return paths, manifest


def expected_optimization_row_counts(
    *,
    portfolio_constraints: pd.DataFrame,
    decisions: pd.DataFrame,
    config: StockPilotConfig,
) -> dict[str, int]:
    """Return expected row counts for optimization outputs."""
    required = {"store_id", "cutoff"}
    if not required <= set(portfolio_constraints.columns):
        raise OptimizationError("portfolio constraints missing store/cutoff columns")
    if not {"unique_id", "cutoff"} <= set(decisions.columns):
        raise OptimizationError("optimization decisions missing unique_id/cutoff")
    store_cutoff_count = int(
        portfolio_constraints[["store_id", "cutoff"]].drop_duplicates().shape[0]
    )
    scenario_count = len(config.optimization.constraint_scenarios)
    source_count = len(config.optimization.source_policy_models)
    replication_count = config.inventory_simulation.simulation_replications
    review_count = lead_time_review_count(config)
    series_cutoff_count = int(
        decisions[["unique_id", "cutoff"]].drop_duplicates().shape[0]
    )
    return {
        "portfolio_constraints": (
            store_cutoff_count * replication_count * review_count * scenario_count
        ),
        "optimization_decisions": (
            series_cutoff_count
            * source_count
            * replication_count
            * review_count
            * scenario_count
        ),
        "optimization_run_summary": (
            store_cutoff_count
            * source_count
            * replication_count
            * review_count
            * scenario_count
        ),
        "optimized_inventory_replication_metrics": (
            series_cutoff_count * source_count * replication_count * scenario_count
        ),
        "optimized_inventory_summary": (
            series_cutoff_count * source_count * scenario_count
        ),
        "optimized_inventory_daily_trace": (
            series_cutoff_count
            * source_count
            * scenario_count
            * config.inventory_simulation.simulation_horizon_days
        ),
        "review_events_per_store_cutoff": review_count,
    }


def _finalize_manifest(
    manifest: dict[str, Any],
    *,
    config: StockPilotConfig,
    config_path: str | Path,
    output_paths: OptimizationArtifactPaths,
    expected_counts: dict[str, int],
    actual_counts: dict[str, int],
) -> dict[str, Any]:
    finalized = dict(manifest)
    finalized.update(
        {
            "generated_timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "project_version": __version__,
            "configuration_name": Path(config_path).name,
            "expected_row_counts": expected_counts,
            "actual_row_counts": actual_counts,
            "output_paths": output_paths.as_relative_strings(),
            "absolute_paths_stored": False,
            "raw_data_modified": False,
            "processed_or_forecast_artifacts_modified": False,
            "prior_inventory_artifacts_modified": False,
        }
    )
    if "synthetic_constraint_definitions" not in finalized:
        finalized["synthetic_constraint_definitions"] = {
            "review_budget": (
                "max(minimum_review_budget, historical-average reference "
                "purchase value times review_budget_ratio)"
            ),
            "receiving_capacity": (
                "max(minimum_receiving_capacity_units, historical-average "
                "reference order units times receiving_capacity_ratio)"
            ),
            "effective_unit_capacity": (
                "min(receiving_capacity, warehouse_capacity_units minus current "
                "on-hand and current units on order)"
            ),
        }
    return finalized


def _validate_row_counts(
    expected_counts: dict[str, int],
    actual_counts: dict[str, int],
) -> None:
    for key, expected in expected_counts.items():
        if key not in actual_counts:
            continue
        actual = actual_counts[key]
        if actual != expected:
            raise OptimizationError(
                f"{key} row count mismatch: expected {expected}, got {actual}"
            )


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    if pd.isna(value):
        return None
    return value


def _relative_to_project(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(project_root().resolve()))
    except ValueError:
        return path.name
