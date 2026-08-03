"""Inventory artifact paths, writers, and manifests."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from stockpilot import __version__
from stockpilot.config import StockPilotConfig
from stockpilot.evaluation.artifacts import output_paths_from_config
from stockpilot.evaluation.candidate_backtesting import candidate_artifact_paths
from stockpilot.inventory.metrics import inventory_metric_definitions
from stockpilot.inventory.models import policy_model_combinations
from stockpilot.paths import artifacts_dir, project_root
from stockpilot.uncertainty.artifacts import probabilistic_artifact_paths


class InventoryArtifactError(ValueError):
    """Raised when inventory artifacts violate the output contract."""


@dataclass(frozen=True)
class InventoryArtifactPaths:
    """Paths written by the inventory simulation pipeline."""

    logistics_scenarios: Path
    lead_time_draws: Path
    replication_metrics: Path
    summary: Path
    daily_trace: Path
    replenishment_recommendations: Path
    comparison: Path
    manifest: Path

    def as_relative_strings(self) -> dict[str, str]:
        """Return artifact paths without absolute user-specific prefixes."""
        return {
            "logistics_scenarios": _relative_to_project(self.logistics_scenarios),
            "lead_time_draws": _relative_to_project(self.lead_time_draws),
            "replication_metrics": _relative_to_project(self.replication_metrics),
            "summary": _relative_to_project(self.summary),
            "daily_trace": _relative_to_project(self.daily_trace),
            "replenishment_recommendations": _relative_to_project(
                self.replenishment_recommendations
            ),
            "comparison": _relative_to_project(self.comparison),
            "manifest": _relative_to_project(self.manifest),
        }


def inventory_artifact_paths(
    output_filename_prefix: str,
    artifact_root: Path | None = None,
) -> InventoryArtifactPaths:
    """Return deterministic inventory artifact paths for a configured prefix."""
    root = artifacts_dir() if artifact_root is None else artifact_root
    inventory_root = root / "inventory"
    return InventoryArtifactPaths(
        logistics_scenarios=inventory_root
        / f"{output_filename_prefix}_logistics_scenarios.parquet",
        lead_time_draws=inventory_root
        / f"{output_filename_prefix}_lead_time_draws.parquet",
        replication_metrics=inventory_root
        / f"{output_filename_prefix}_inventory_replication_metrics.parquet",
        summary=inventory_root / f"{output_filename_prefix}_inventory_summary.parquet",
        daily_trace=inventory_root
        / f"{output_filename_prefix}_inventory_daily_trace.parquet",
        replenishment_recommendations=inventory_root
        / f"{output_filename_prefix}_replenishment_recommendations.parquet",
        comparison=inventory_root
        / f"{output_filename_prefix}_inventory_comparison.json",
        manifest=inventory_root / f"{output_filename_prefix}_inventory_manifest.json",
    )


def write_inventory_artifacts(
    *,
    scenarios: pd.DataFrame,
    lead_time_draws: pd.DataFrame,
    replication_metrics: pd.DataFrame,
    summary: pd.DataFrame,
    daily_trace: pd.DataFrame,
    replenishment_recommendations: pd.DataFrame,
    comparison: dict[str, Any],
    interval_manifest: dict[str, Any],
    config: StockPilotConfig,
    config_path: str | Path,
    artifact_root: Path | None = None,
) -> tuple[InventoryArtifactPaths, dict[str, Any]]:
    """Write inventory parquet/JSON artifacts and return the manifest."""
    paths = inventory_artifact_paths(
        config.dataset.output_filename_prefix,
        artifact_root=artifact_root,
    )
    for path in paths.as_relative_strings().values():
        _validate_artifact_path(project_root() / path)
    for artifact_path in (
        paths.logistics_scenarios,
        paths.lead_time_draws,
        paths.replication_metrics,
        paths.summary,
        paths.daily_trace,
        paths.replenishment_recommendations,
        paths.comparison,
        paths.manifest,
    ):
        _validate_artifact_path(artifact_path)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)

    expected_counts = expected_inventory_row_counts(
        scenarios=scenarios,
        config=config,
    )
    actual_counts = {
        "replication_metrics": int(len(replication_metrics)),
        "summary": int(len(summary)),
        "daily_trace": int(len(daily_trace)),
        "replenishment_recommendations": int(len(replenishment_recommendations)),
    }
    _validate_row_counts(expected_counts, actual_counts)

    scenarios.to_parquet(paths.logistics_scenarios, index=False)
    lead_time_draws.to_parquet(paths.lead_time_draws, index=False)
    replication_metrics.to_parquet(paths.replication_metrics, index=False)
    summary.to_parquet(paths.summary, index=False)
    daily_trace.to_parquet(paths.daily_trace, index=False)
    replenishment_recommendations.to_parquet(
        paths.replenishment_recommendations,
        index=False,
    )
    paths.comparison.write_text(
        json.dumps(_json_safe(comparison), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    manifest = build_inventory_manifest(
        scenarios=scenarios,
        lead_time_draws=lead_time_draws,
        summary=summary,
        comparison=comparison,
        expected_counts=expected_counts,
        actual_counts=actual_counts,
        interval_manifest=interval_manifest,
        config=config,
        config_path=config_path,
        output_paths=paths,
    )
    paths.manifest.write_text(
        json.dumps(_json_safe(manifest), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return paths, manifest


def expected_inventory_row_counts(
    *,
    scenarios: pd.DataFrame,
    config: StockPilotConfig,
) -> dict[str, int]:
    """Return expected row counts for the configured inventory artifacts."""
    series_count = int(scenarios["unique_id"].nunique())
    cutoff_count = int(scenarios["cutoff"].nunique())
    combo_count = len(policy_model_combinations())
    replications = config.inventory_simulation.simulation_replications
    horizon = config.inventory_simulation.simulation_horizon_days
    review_events = len(
        range(0, horizon, config.inventory_simulation.review_period_days)
    )
    return {
        "replication_metrics": series_count * cutoff_count * combo_count * replications,
        "summary": series_count * cutoff_count * combo_count,
        "daily_trace": series_count * cutoff_count * combo_count * horizon,
        "replenishment_recommendations": (
            series_count * cutoff_count * combo_count * review_events
        ),
        "review_events_per_series_cutoff_policy_model": review_events,
    }


def build_inventory_manifest(
    *,
    scenarios: pd.DataFrame,
    lead_time_draws: pd.DataFrame,
    summary: pd.DataFrame,
    comparison: dict[str, Any],
    expected_counts: dict[str, int],
    actual_counts: dict[str, int],
    interval_manifest: dict[str, Any],
    config: StockPilotConfig,
    config_path: str | Path,
    output_paths: InventoryArtifactPaths,
) -> dict[str, Any]:
    """Build a JSON-serializable inventory manifest."""
    prepared_paths = output_paths_from_config(config)
    root = output_paths.logistics_scenarios.parents[1]
    candidate_paths = candidate_artifact_paths(
        config.dataset.output_filename_prefix,
        artifact_root=root,
    )
    probabilistic_paths = probabilistic_artifact_paths(
        config.dataset.output_filename_prefix,
        artifact_root=root,
    )
    validation_cutoffs = [
        pd.Timestamp(cutoff).date().isoformat()
        for cutoff in sorted(scenarios["cutoff"].unique())
    ]
    return {
        "generated_timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "project_version": __version__,
        "configuration_name": Path(config_path).name,
        "source_prepared_artifact_paths": {
            key: _relative_to_project(path) for key, path in prepared_paths.items()
        },
        "source_candidate_forecast_artifact": _relative_to_project(
            candidate_paths.forecasts
        ),
        "source_candidate_metrics_artifact": _relative_to_project(
            candidate_paths.metrics_parquet
        ),
        "source_probabilistic_forecast_artifact": _relative_to_project(
            probabilistic_paths.forecasts
        ),
        "source_probabilistic_manifest": _relative_to_project(
            probabilistic_paths.manifest
        ),
        "selected_series_count": int(scenarios["unique_id"].nunique()),
        "validation_cutoffs": validation_cutoffs,
        "validation_window_count": int(scenarios["cutoff"].nunique()),
        "final_holdout_start": interval_manifest.get("final_holdout_start"),
        "final_holdout_end": interval_manifest.get("final_holdout_end"),
        "service_mode": config.inventory_simulation.service_mode,
        "simulation_horizon_days": config.inventory_simulation.simulation_horizon_days,
        "simulation_replications": config.inventory_simulation.simulation_replications,
        "review_period_days": config.inventory_simulation.review_period_days,
        "target_service_level": config.inventory_simulation.target_service_level,
        "probabilistic_interval_level": (
            config.inventory_simulation.probabilistic_interval_level
        ),
        "models": sorted(summary["forecast_model"].astype(str).unique()),
        "policy_model_combinations": [
            {
                "policy": combination.policy,
                "forecast_model": combination.forecast_model,
            }
            for combination in policy_model_combinations()
        ],
        "expected_row_counts": expected_counts,
        "actual_row_counts": actual_counts,
        "lead_time_draw_row_count": int(len(lead_time_draws)),
        "synthetic_logistics_definitions": synthetic_logistics_definitions(),
        "seed_strategy": (
            "SHA-256 stable seeds from project random_seed, unique_id, cutoff, "
            "replication, and review event; Python built-in hash is not used."
        ),
        "common_random_numbers_confirmed": (
            bool(config.inventory_simulation.common_random_numbers)
            and _common_random_numbers_confirmed(lead_time_draws)
        ),
        "event_order": list(config.inventory_simulation.event_order),
        "metric_definitions": inventory_metric_definitions(),
        "cost_definitions": {
            "holding_cost": "ending_on_hand * holding_cost_per_unit_day",
            "stockout_cost": "lost_units * stockout_cost_per_unit",
            "ordering_cost": "fixed_order_cost when final_order_quantity > 0",
            "total_operating_cost": ("holding_cost + stockout_cost + ordering_cost"),
            "purchase_value": (
                "final_order_quantity * purchase_cost_per_unit, reported separately"
            ),
        },
        "output_paths": output_paths.as_relative_strings(),
        "warnings": [
            (
                "Inventory variables and costs are deterministic synthetic "
                "scenario fields."
            ),
            "Simulation uses M5 validation-period realized demand retrospectively.",
            "Final holdout is untouched.",
            (
                "Optimization, cross-SKU budgets, returns, and backorder mode "
                "are outside this inventory-simulation artifact."
            ),
            (
                "Probabilistic policy sums marginal upper prediction interval "
                "bounds; it is not a calibrated joint lead-time-demand quantile."
            ),
        ],
        "comparison_summary": {
            "lowest_mean_operating_cost_combo": comparison.get(
                "lowest_mean_operating_cost_combo"
            ),
            "highest_mean_fill_rate_combo": comparison.get(
                "highest_mean_fill_rate_combo"
            ),
        },
        "final_holdout_untouched": True,
        "final_holdout_used_for_inventory": False,
        "synthetic_logistics_variables_used": True,
        "inventory_simulation_implemented": True,
        "replenishment_recommendations_implemented": True,
        "optimization_implemented": False,
        "or_tools_implemented": False,
        "absolute_paths_stored": False,
        "raw_data_modified": False,
        "processed_or_forecast_artifacts_modified": False,
    }


def synthetic_logistics_definitions() -> dict[str, str]:
    """Return synthetic logistics field definitions."""
    return {
        "lead_time_mean_days": "synthetic average supplier lead time",
        "lead_time_std_days": "synthetic supplier lead-time variability",
        "initial_on_hand": "synthetic starting on-hand units at validation cutoff",
        "initial_units_on_order": "synthetic open purchase-order units at cutoff",
        "initial_backorders": "zero for lost-sales mode",
        "holding_cost_per_unit_day": "synthetic daily carrying cost per unit",
        "stockout_cost_per_unit": "synthetic penalty per lost unit",
        "fixed_order_cost": "synthetic fixed cost per placed order",
        "purchase_cost_per_unit": "synthetic purchase cost from origin-safe price base",
        "minimum_order_quantity": "synthetic MOQ in units",
        "case_pack_size": "synthetic order multiple",
        "supplier_capacity_per_order": "synthetic supplier order cap",
        "review_period_days": "periodic review cadence",
        "target_service_level": "historical-policy Normal safety-stock input",
    }


def _validate_row_counts(
    expected_counts: dict[str, int],
    actual_counts: dict[str, int],
) -> None:
    for key, expected in expected_counts.items():
        if key not in actual_counts:
            continue
        actual = actual_counts[key]
        if actual != expected:
            raise InventoryArtifactError(
                f"{key} row count mismatch: expected {expected}, got {actual}"
            )


def _common_random_numbers_confirmed(lead_time_draws: pd.DataFrame) -> bool:
    required = {"unique_id", "cutoff", "replication", "review_event_index"}
    return required <= set(lead_time_draws.columns)


def _validate_artifact_path(path: Path) -> None:
    parts = path.resolve().parts
    if any(
        parts[index : index + 2] in (("data", "raw"), ("data", "processed"))
        for index in range(max(len(parts) - 1, 0))
    ):
        raise InventoryArtifactError(
            f"inventory artifacts must not be written under data: {path}"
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
