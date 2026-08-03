"""Validation for constrained replenishment optimization inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from stockpilot.config import StockPilotConfig
from stockpilot.inventory.models import policy_model_combinations
from stockpilot.optimization.models import OptimizationError
from stockpilot.paths import project_root

REQUIRED_SCENARIO_COLUMNS: frozenset[str] = frozenset(
    {
        "unique_id",
        "cutoff",
        "validation_window",
        "item_id",
        "store_id",
        "state_id",
        "initial_on_hand",
        "initial_units_on_order",
        "holding_cost_per_unit_day",
        "stockout_cost_per_unit",
        "fixed_order_cost",
        "purchase_cost_per_unit",
        "minimum_order_quantity",
        "case_pack_size",
        "supplier_capacity_per_order",
        "protection_period_days",
        "service_mode",
    }
)

REQUIRED_LEAD_TIME_COLUMNS: frozenset[str] = frozenset(
    {
        "unique_id",
        "cutoff",
        "replication",
        "review_event_index",
        "review_day_index",
        "review_date",
        "lead_time_days",
    }
)

REQUIRED_FORECAST_COLUMNS: frozenset[str] = frozenset(
    {
        "unique_id",
        "cutoff",
        "validation_window",
        "ds",
        "model",
        "prediction",
        "y",
        "store_id",
        "upper_95",
    }
)


def validate_optimization_inputs(
    *,
    scenarios: pd.DataFrame,
    lead_time_draws: pd.DataFrame,
    probabilistic_forecasts: pd.DataFrame,
    inventory_manifest: dict[str, Any],
    config: StockPilotConfig,
    allow_final_holdout_evaluation: bool = False,
) -> None:
    """Validate artifact schemas and final-holdout protection."""
    _require_columns(scenarios, REQUIRED_SCENARIO_COLUMNS, "logistics scenarios")
    _require_columns(lead_time_draws, REQUIRED_LEAD_TIME_COLUMNS, "lead-time draws")
    _require_columns(
        probabilistic_forecasts,
        REQUIRED_FORECAST_COLUMNS,
        "probabilistic forecasts",
    )
    if config.inventory_simulation.service_mode != "lost_sales":
        raise OptimizationError("only lost_sales optimized simulation is implemented")
    if config.optimization.solver != "cp_sat":
        raise OptimizationError(
            f"unsupported optimization solver: {config.optimization.solver}"
        )
    _validate_source_policy_models(config)
    if allow_final_holdout_evaluation:
        _validate_final_holdout_evaluation_mode(
            inventory_manifest=inventory_manifest,
            config=config,
        )
    else:
        _validate_final_holdout(
            probabilistic_forecasts=probabilistic_forecasts,
            inventory_manifest=inventory_manifest,
        )
    if (
        "final_holdout_used" in scenarios.columns
        and scenarios["final_holdout_used"].any()
    ):
        raise OptimizationError("scenario rows indicate final holdout use")


def validate_artifact_write_path(path: Path) -> None:
    """Reject generated optimization outputs under data directories."""
    parts = path.resolve().parts
    if any(
        parts[index : index + 2] in (("data", "raw"), ("data", "processed"))
        for index in range(max(len(parts) - 1, 0))
    ):
        raise OptimizationError(
            f"optimization artifacts must not be written under data: {path}"
        )


def artifact_paths_are_relative(paths: dict[str, str]) -> bool:
    """Return whether artifact path strings avoid absolute user-specific prefixes."""
    return all(not Path(path).is_absolute() for path in paths.values())


def path_exists_from_project(relative_path: str) -> bool:
    """Check a project-relative artifact path."""
    return (project_root() / relative_path).exists()


def _require_columns(
    frame: pd.DataFrame,
    required: frozenset[str],
    name: str,
) -> None:
    missing = required - set(frame.columns)
    if missing:
        raise OptimizationError(f"{name} missing columns: {sorted(missing)}")


def _validate_source_policy_models(config: StockPilotConfig) -> None:
    implemented = {
        (combination.policy, combination.forecast_model)
        for combination in policy_model_combinations()
    }
    configured = {
        (source.policy, source.forecast_model)
        for source in config.optimization.source_policy_models
    }
    missing = configured - implemented
    if missing:
        raise OptimizationError(
            f"configured source policy/model combinations are unsupported: {missing}"
        )


def _validate_final_holdout(
    *,
    probabilistic_forecasts: pd.DataFrame,
    inventory_manifest: dict[str, Any],
) -> None:
    holdout_start = inventory_manifest.get("final_holdout_start")
    if holdout_start is None:
        raise OptimizationError("inventory manifest missing final_holdout_start")
    forecasts = probabilistic_forecasts.copy()
    forecasts["ds"] = pd.to_datetime(forecasts["ds"], errors="raise")
    if (forecasts["ds"] >= pd.Timestamp(holdout_start)).any():
        raise OptimizationError("optimization inputs include final-holdout forecasts")
    if not bool(inventory_manifest.get("final_holdout_untouched", False)):
        raise OptimizationError("inventory manifest does not confirm untouched holdout")


def _validate_final_holdout_evaluation_mode(
    *,
    inventory_manifest: dict[str, Any],
    config: StockPilotConfig,
) -> None:
    if not config.final_evaluation.enabled:
        raise OptimizationError(
            "final-holdout optimization mode requires final_evaluation.enabled"
        )
    if not bool(inventory_manifest.get("final_evaluation_mode", False)):
        raise OptimizationError(
            "final-holdout optimization mode requires final_evaluation_mode marker"
        )
