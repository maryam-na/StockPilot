from pathlib import Path

import ortools
import pandas as pd
import pytest

from stockpilot.config import StockPilotConfig, load_config
from stockpilot.optimization.artifacts import expected_optimization_row_counts
from stockpilot.optimization.metrics import (
    aggregate_scenario_source_metrics,
    build_optimization_comparison,
    constrained_pareto_frontier,
)
from stockpilot.optimization.models import (
    OptimizationError,
    PortfolioConstraint,
    SkuOptimizationInput,
)
from stockpilot.optimization.objective import (
    expected_days_until_stockout,
    purchase_value_penalty,
    scale_cost,
    urgency_multiplier,
)
from stockpilot.optimization.solver import solve_portfolio_replenishment
from stockpilot.optimization.validation import validate_artifact_write_path


def test_ortools_version_is_available() -> None:
    assert ortools.__version__ == "9.15.6755"


def test_objective_scaling_and_urgency_helpers() -> None:
    config = _config()
    forecasts = pd.DataFrame(
        {
            "ds": pd.date_range("2020-01-01", periods=3, freq="D"),
            "prediction": [2.0, 3.0, 4.0],
        }
    )

    assert scale_cost(1.23456, 10000) == 12346
    assert purchase_value_penalty(purchase_cost_per_unit=10.0, config=config) == 0.0
    expected_days, fallback = expected_days_until_stockout(
        on_hand=4,
        forecasts=forecasts,
        review_date=pd.Timestamp("2020-01-01"),
        value_column="prediction",
    )
    assert expected_days == 2.0
    assert not fallback
    urgency, urgency_fallback = urgency_multiplier(
        expected_days=0.0,
        review_period_days=7,
        enabled=True,
    )
    assert urgency == 2.0
    assert not urgency_fallback
    fallback_urgency, fallback_used = urgency_multiplier(
        expected_days=None,
        review_period_days=7,
        enabled=True,
    )
    assert fallback_urgency == 1.0
    assert fallback_used


def test_one_sku_optimum_respects_case_pack_moq_and_excess() -> None:
    result = solve_portfolio_replenishment(
        sku_inputs=(
            _sku(
                unique_id="sku_a",
                target_gap=5,
                case_pack_size=2,
                minimum_order_quantity=4,
                shortfall_penalty=10.0,
                excess_penalty=0.1,
                fixed_cost=0.0,
            ),
        ),
        constraint=_constraint(review_budget=1000.0, effective_unit_capacity=100),
        config=_config(),
    )

    decision = result.decisions[0]
    assert result.solver_status == "OPTIMAL"
    assert decision.optimized_order_quantity == 6
    assert decision.optimized_order_quantity == decision.pack_count * 2
    assert decision.order_active == 1
    assert decision.target_shortfall == 0
    assert decision.target_excess == 1
    assert decision.reason_code == "rounded_to_case_pack"


def test_zero_activation_produces_zero_order() -> None:
    result = solve_portfolio_replenishment(
        sku_inputs=(
            _sku(
                unique_id="sku_a",
                target_gap=0,
                case_pack_size=3,
                minimum_order_quantity=6,
            ),
        ),
        constraint=_constraint(review_budget=1000.0, effective_unit_capacity=100),
        config=_config(),
    )

    decision = result.decisions[0]
    assert decision.order_active == 0
    assert decision.pack_count == 0
    assert decision.optimized_order_quantity == 0
    assert decision.reason_code == "no_replenishment_need"


def test_shared_budget_prioritizes_higher_shortage_cost_sku() -> None:
    result = solve_portfolio_replenishment(
        sku_inputs=(
            _sku(unique_id="high_cost", target_gap=10, shortfall_penalty=10.0),
            _sku(unique_id="low_cost", target_gap=10, shortfall_penalty=1.0),
        ),
        constraint=_constraint(review_budget=10.0, effective_unit_capacity=20),
        config=_config(),
    )

    decisions = {
        decision.sku_input.unique_id: decision for decision in result.decisions
    }
    assert len(result.decisions) == 2
    assert result.budget_used <= 10.0
    assert decisions["high_cost"].optimized_order_quantity == 10
    assert decisions["low_cost"].optimized_order_quantity == 0
    assert decisions["low_cost"].deferred_units == 10


def test_capacity_and_supplier_constraints_limit_orders() -> None:
    result = solve_portfolio_replenishment(
        sku_inputs=(
            _sku(
                unique_id="sku_a",
                target_gap=20,
                case_pack_size=3,
                supplier_capacity=7,
                shortfall_penalty=10.0,
                fixed_cost=0.0,
            ),
        ),
        constraint=_constraint(review_budget=1000.0, effective_unit_capacity=5),
        config=_config(),
    )

    decision = result.decisions[0]
    assert result.unit_capacity_used <= 5
    assert decision.optimized_order_quantity == 3
    assert decision.optimized_order_quantity <= 7
    assert decision.optimized_order_quantity == decision.pack_count * 3


def test_high_fixed_order_cost_can_suppress_small_order() -> None:
    result = solve_portfolio_replenishment(
        sku_inputs=(
            _sku(
                unique_id="sku_a",
                target_gap=1,
                shortfall_penalty=1.0,
                fixed_cost=10.0,
            ),
        ),
        constraint=_constraint(review_budget=1000.0, effective_unit_capacity=100),
        config=_config(),
    )

    decision = result.decisions[0]
    assert decision.optimized_order_quantity == 0
    assert decision.target_shortfall == 1


def test_solver_fails_clearly_on_infeasible_model() -> None:
    with pytest.raises(OptimizationError, match="INFEASIBLE"):
        solve_portfolio_replenishment(
            sku_inputs=(_sku(unique_id="sku_a", target_gap=1),),
            constraint=_constraint(review_budget=1000.0, effective_unit_capacity=-1),
            config=_config(),
        )


def test_macro_and_micro_metrics_are_distinct_from_components() -> None:
    metrics = pd.DataFrame(
        {
            "source_policy": ["policy_a", "policy_a"],
            "source_forecast_model": ["model_a", "model_a"],
            "constraint_scenario": ["balanced", "balanced"],
            "total_demand": [100.0, 1.0],
            "fulfilled_demand": [90.0, 0.0],
            "fill_rate": [0.90, 0.0],
            "lost_units": [10.0, 1.0],
            "cycle_service_level": [0.8, 0.0],
            "avg_on_hand": [5.0, 1.0],
            "holding_cost": [1.0, 1.0],
            "stockout_cost": [10.0, 1.0],
            "ordering_cost": [2.0, 2.0],
            "total_operating_cost": [13.0, 4.0],
            "purchase_value": [30.0, 3.0],
            "number_orders": [1.0, 1.0],
            "total_ordered_units": [10.0, 1.0],
        }
    )

    aggregated = aggregate_scenario_source_metrics(metrics).iloc[0]

    assert aggregated["macro_fill_rate"] == pytest.approx(0.45)
    assert aggregated["micro_fill_rate"] == pytest.approx(90 / 101)


def test_pareto_keeps_equal_metrics_non_dominated() -> None:
    metrics = pd.DataFrame(
        {
            "source_policy": ["a", "b"],
            "source_forecast_model": ["m", "m"],
            "constraint_scenario": ["balanced", "balanced"],
            "total_operating_cost": [10.0, 10.0],
            "micro_fill_rate": [0.9, 0.9],
            "purchase_value": [5.0, 5.0],
            "lost_units": [1.0, 1.0],
            "total_deferred_units": [2.0, 2.0],
        }
    )

    pareto = constrained_pareto_frontier(metrics)

    assert pareto["is_pareto_efficient"].all()


def test_comparison_uses_deferred_units_from_decisions() -> None:
    replication_metrics = _replication_metrics_for_comparison()
    decisions = pd.DataFrame(
        {
            "source_policy": ["a", "b"],
            "source_forecast_model": ["m", "m"],
            "constraint_scenario": ["balanced", "balanced"],
            "deferred_units": [5.0, 0.0],
        }
    )
    run_summary = pd.DataFrame(
        {
            "solver_status": ["OPTIMAL"],
            "budget_binding": [False],
            "capacity_binding": [False],
            "allocation_rate": [1.0],
            "constraint_scenario": ["balanced"],
            "nonbinding_exact_match_rate": [1.0],
        }
    )

    comparison = build_optimization_comparison(
        optimized_replication_metrics=replication_metrics,
        run_summary=run_summary,
        decisions=decisions,
    )

    metrics = {
        row["source_policy"]: row for row in comparison["scenario_source_metrics"]
    }
    assert metrics["a"]["total_deferred_units"] == 5.0
    assert metrics["b"]["total_deferred_units"] == 0.0


def test_expected_demo_dimensions_are_calculated_from_config() -> None:
    config = _config()
    cutoffs = [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-29")]
    portfolio_constraints = pd.DataFrame(
        {
            "store_id": ["CA_1", "CA_1"],
            "cutoff": cutoffs,
        }
    )
    decisions = pd.DataFrame(
        {
            "unique_id": [
                f"sku_{series}_{cutoff_index}"
                for cutoff_index in range(2)
                for series in range(20)
            ],
            "cutoff": [
                cutoffs[cutoff_index] for cutoff_index in range(2) for _ in range(20)
            ],
        }
    )

    expected = expected_optimization_row_counts(
        portfolio_constraints=portfolio_constraints,
        decisions=decisions,
        config=config,
    )

    assert expected["optimization_decisions"] == 72000
    assert expected["optimization_run_summary"] == 3600
    assert expected["optimized_inventory_replication_metrics"] == 18000
    assert expected["optimized_inventory_summary"] == 360
    assert expected["optimized_inventory_daily_trace"] == 10080


def test_generated_paths_reject_data_directories(tmp_path: Path) -> None:
    with pytest.raises(OptimizationError, match="must not be written under data"):
        validate_artifact_write_path(tmp_path / "data" / "raw" / "bad.parquet")
    with pytest.raises(OptimizationError, match="must not be written under data"):
        validate_artifact_write_path(tmp_path / "data" / "processed" / "bad.parquet")


def _config() -> StockPilotConfig:
    return load_config("configs/demo.yaml")


def _constraint(
    *,
    review_budget: float,
    effective_unit_capacity: int,
) -> PortfolioConstraint:
    return PortfolioConstraint(
        store_id="store_1",
        cutoff=pd.Timestamp("2020-01-01"),
        validation_window=1,
        replication=0,
        review_event_index=0,
        review_date=pd.Timestamp("2020-01-02"),
        constraint_scenario="balanced",
        reference_purchase_value=100.0,
        reference_order_units=100,
        review_budget=review_budget,
        receiving_capacity=effective_unit_capacity,
        warehouse_capacity_units=100,
        current_total_on_hand=0,
        current_total_units_on_order=0,
        available_storage_capacity=effective_unit_capacity,
        effective_unit_capacity=effective_unit_capacity,
        review_budget_ratio=0.8,
        receiving_capacity_ratio=0.8,
        synthetic_data_label="synthetic_portfolio_constraint",
        unit_capacity_simplification="unit capacity test simplification",
    )


def _sku(
    *,
    unique_id: str,
    target_gap: int,
    case_pack_size: int = 1,
    minimum_order_quantity: int = 1,
    supplier_capacity: int = 100,
    purchase_cost: float = 1.0,
    shortfall_penalty: float = 1.0,
    excess_penalty: float = 0.0,
    fixed_cost: float = 0.0,
) -> SkuOptimizationInput:
    return SkuOptimizationInput(
        unique_id=unique_id,
        store_id="store_1",
        cutoff=pd.Timestamp("2020-01-01"),
        validation_window=1,
        replication=0,
        review_event_index=0,
        review_date=pd.Timestamp("2020-01-02"),
        source_policy="point_forecast",
        source_forecast_model="lightgbm_global",
        inventory_position=0,
        protection_period_days=7.0,
        order_up_to_level=float(target_gap),
        target_gap=target_gap,
        unconstrained_order_quantity=target_gap,
        raw_unconstrained_order_quantity=float(target_gap),
        minimum_order_quantity=minimum_order_quantity,
        case_pack_size=case_pack_size,
        supplier_capacity_per_order=supplier_capacity,
        purchase_cost_per_unit=purchase_cost,
        holding_cost_per_unit_day=0.01,
        stockout_cost_per_unit=shortfall_penalty,
        fixed_order_cost=fixed_cost,
        expected_days_until_stockout=1.0,
        urgency_multiplier=1.0,
        urgency_fallback_used=False,
        shortfall_penalty_coefficient=shortfall_penalty,
        excess_penalty_coefficient=excess_penalty,
        fixed_order_cost_coefficient=fixed_cost,
        purchase_value_objective_coefficient=0.0,
        forecast_truncated=False,
        forecast_missing_days=0,
        optimizer_input_actual_demand_used=False,
    )


def _replication_metrics_for_comparison() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "source_policy": ["a", "b"],
            "source_forecast_model": ["m", "m"],
            "constraint_scenario": ["balanced", "balanced"],
            "total_demand": [10.0, 10.0],
            "fulfilled_demand": [8.0, 9.0],
            "fill_rate": [0.8, 0.9],
            "lost_units": [2.0, 1.0],
            "cycle_service_level": [0.5, 0.5],
            "avg_on_hand": [2.0, 2.0],
            "holding_cost": [1.0, 1.0],
            "stockout_cost": [2.0, 1.0],
            "ordering_cost": [1.0, 1.0],
            "total_operating_cost": [4.0, 3.0],
            "purchase_value": [5.0, 5.0],
            "number_orders": [1.0, 1.0],
            "total_ordered_units": [5.0, 5.0],
        }
    )
