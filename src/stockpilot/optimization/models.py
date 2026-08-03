"""Data models for constrained replenishment optimization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


class OptimizationError(ValueError):
    """Raised when constrained optimization inputs or outputs are invalid."""


SOLVER_STATUS_NAMES: dict[int, str] = {
    0: "UNKNOWN",
    1: "MODEL_INVALID",
    2: "FEASIBLE",
    3: "INFEASIBLE",
    4: "OPTIMAL",
}

ACCEPTED_SOLVER_STATUSES: frozenset[str] = frozenset({"OPTIMAL", "FEASIBLE"})

REASON_CODES: tuple[str, ...] = (
    "no_replenishment_need",
    "fully_allocated",
    "partially_allocated_budget_binding",
    "partially_allocated_capacity_binding",
    "partially_allocated_supplier_capacity",
    "deferred_due_to_low_relative_priority",
    "below_moq_not_selected",
    "rounded_to_case_pack",
    "solver_feasible_not_optimal",
    "unavailable_input",
)


@dataclass(frozen=True)
class SourcePolicyModel:
    """One source replenishment policy/model combination."""

    policy: str
    forecast_model: str

    @property
    def label(self) -> str:
        """Return a stable display label."""
        return f"{self.policy} / {self.forecast_model}"


@dataclass(frozen=True)
class PortfolioConstraint:
    """Shared synthetic constraints for one store/review/scenario."""

    store_id: str
    cutoff: pd.Timestamp
    validation_window: int
    replication: int
    review_event_index: int
    review_date: pd.Timestamp
    constraint_scenario: str
    reference_purchase_value: float
    reference_order_units: int
    review_budget: float
    receiving_capacity: int
    warehouse_capacity_units: int
    current_total_on_hand: int
    current_total_units_on_order: int
    available_storage_capacity: int
    effective_unit_capacity: int
    review_budget_ratio: float
    receiving_capacity_ratio: float
    synthetic_data_label: str
    unit_capacity_simplification: str

    def as_record(self) -> dict[str, Any]:
        """Return a parquet-friendly row."""
        return {
            "store_id": self.store_id,
            "cutoff": self.cutoff,
            "validation_window": self.validation_window,
            "replication": self.replication,
            "review_event_index": self.review_event_index,
            "review_date": self.review_date,
            "constraint_scenario": self.constraint_scenario,
            "reference_purchase_value": self.reference_purchase_value,
            "reference_order_units": self.reference_order_units,
            "review_budget": self.review_budget,
            "receiving_capacity": self.receiving_capacity,
            "warehouse_capacity_units": self.warehouse_capacity_units,
            "current_total_on_hand": self.current_total_on_hand,
            "current_total_units_on_order": self.current_total_units_on_order,
            "available_storage_capacity": self.available_storage_capacity,
            "effective_unit_capacity": self.effective_unit_capacity,
            "review_budget_ratio": self.review_budget_ratio,
            "receiving_capacity_ratio": self.receiving_capacity_ratio,
            "synthetic_data_label": self.synthetic_data_label,
            "unit_capacity_simplification": self.unit_capacity_simplification,
        }


@dataclass(frozen=True)
class SkuOptimizationInput:
    """SKU-level forecast-derived input for one portfolio optimization model."""

    unique_id: str
    store_id: str
    cutoff: pd.Timestamp
    validation_window: int
    replication: int
    review_event_index: int
    review_date: pd.Timestamp
    source_policy: str
    source_forecast_model: str
    inventory_position: int
    protection_period_days: float
    order_up_to_level: float
    target_gap: int
    unconstrained_order_quantity: int
    raw_unconstrained_order_quantity: float
    minimum_order_quantity: int
    case_pack_size: int
    supplier_capacity_per_order: int
    purchase_cost_per_unit: float
    holding_cost_per_unit_day: float
    stockout_cost_per_unit: float
    fixed_order_cost: float
    expected_days_until_stockout: float | None
    urgency_multiplier: float
    urgency_fallback_used: bool
    shortfall_penalty_coefficient: float
    excess_penalty_coefficient: float
    fixed_order_cost_coefficient: float
    purchase_value_objective_coefficient: float
    forecast_truncated: bool
    forecast_missing_days: int
    optimizer_input_actual_demand_used: bool


@dataclass(frozen=True)
class SolverDecision:
    """One SKU decision returned by the CP-SAT solver."""

    sku_input: SkuOptimizationInput
    optimized_order_quantity: int
    pack_count: int
    order_active: int
    target_shortfall: int
    target_excess: int
    allocated_purchase_value: float
    allocation_ratio: float | None
    deferred_units: int
    reason_code: str
    solver_status: str


@dataclass(frozen=True)
class SolverRunResult:
    """One solved store-level optimization model."""

    constraint: PortfolioConstraint
    source_policy: str
    source_forecast_model: str
    solver_status: str
    objective_value: float
    best_objective_bound: float
    solve_time_seconds: float
    decisions: tuple[SolverDecision, ...]
    budget_used: float
    unit_capacity_used: int
    supplier_capacity_constrained_units: int
    warning: str | None = None


@dataclass(frozen=True)
class OptimizationFrames:
    """All frames produced by the portfolio optimization pipeline."""

    portfolio_constraints: pd.DataFrame
    decisions: pd.DataFrame
    run_summary: pd.DataFrame
    optimized_replication_metrics: pd.DataFrame
    optimized_summary: pd.DataFrame
    optimized_daily_trace: pd.DataFrame
    comparison: dict[str, Any]
    manifest: dict[str, Any]
