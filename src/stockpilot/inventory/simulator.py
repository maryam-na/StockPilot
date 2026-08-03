"""Lost-sales stochastic inventory simulator for validation-period artifacts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import pandas as pd

from stockpilot.config import StockPilotConfig
from stockpilot.inventory.models import (
    HISTORICAL_BENCHMARK_MODEL,
    PolicyModelCombination,
    policy_model_combinations,
)
from stockpilot.inventory.ordering import order_quantity_diagnostics
from stockpilot.inventory.policies import calculate_order_up_to_level


class InventorySimulationError(ValueError):
    """Raised when inventory simulation cannot be run safely."""


@dataclass(frozen=True)
class InventorySimulationFrames:
    """Raw frames produced by the inventory simulator."""

    replication_metrics: pd.DataFrame
    daily_trace: pd.DataFrame
    replenishment_recommendations: pd.DataFrame


@dataclass
class OpenOrder:
    """Open purchase order scheduled to arrive later."""

    quantity: int
    arrival_date: pd.Timestamp


def run_lost_sales_simulation(
    *,
    scenarios: pd.DataFrame,
    lead_time_draws: pd.DataFrame,
    probabilistic_forecasts: pd.DataFrame,
    config: StockPilotConfig,
) -> InventorySimulationFrames:
    """Run the configured lost-sales simulator for all policy/model combinations."""
    if config.inventory_simulation.service_mode != "lost_sales":
        raise InventorySimulationError("only lost_sales service mode is implemented")
    scenarios = _normalize_date_columns(scenarios, ("cutoff",))
    lead_time_draws = _normalize_date_columns(
        lead_time_draws,
        ("cutoff", "review_date"),
    )
    forecasts = _normalize_date_columns(probabilistic_forecasts, ("cutoff", "ds"))
    forecast_lookup = _forecast_lookup(forecasts)
    actual_lookup = _actual_demand_lookup(forecasts)
    lead_time_lookup = _lead_time_lookup(lead_time_draws)

    metric_records: list[dict[str, Any]] = []
    trace_records: list[dict[str, Any]] = []
    recommendation_records: list[dict[str, Any]] = []
    combinations = policy_model_combinations()

    for scenario in scenarios.to_dict(orient="records"):
        unique_id = str(scenario["unique_id"])
        cutoff = pd.Timestamp(scenario["cutoff"])
        cutoff_label = _date_label(cutoff)
        actuals = actual_lookup.get((unique_id, cutoff_label))
        if actuals is None:
            raise InventorySimulationError(
                f"actual validation demand missing for {unique_id}/{cutoff_label}"
            )
        if len(actuals) != config.inventory_simulation.simulation_horizon_days:
            raise InventorySimulationError(
                f"validation horizon mismatch for {unique_id}/{cutoff_label}"
            )
        for combination in combinations:
            model_forecasts = _forecasts_for_combination(
                forecast_lookup,
                unique_id,
                cutoff_label,
                combination,
            )
            for replication in range(
                config.inventory_simulation.simulation_replications
            ):
                result = _simulate_one_replication(
                    scenario=scenario,
                    actuals=actuals,
                    model_forecasts=model_forecasts,
                    combination=combination,
                    replication=replication,
                    lead_time_lookup=lead_time_lookup,
                    config=config,
                )
                metric_records.append(result["metrics"])
                if (
                    replication
                    == config.inventory_simulation.representative_trace_replication
                ):
                    trace_records.extend(result["trace"])
                    recommendation_records.extend(result["recommendations"])

    return InventorySimulationFrames(
        replication_metrics=pd.DataFrame(metric_records),
        daily_trace=pd.DataFrame(trace_records),
        replenishment_recommendations=pd.DataFrame(recommendation_records),
    )


def _simulate_one_replication(
    *,
    scenario: dict[str, Any],
    actuals: pd.DataFrame,
    model_forecasts: pd.DataFrame | None,
    combination: PolicyModelCombination,
    replication: int,
    lead_time_lookup: dict[tuple[str, str, int, int], int],
    config: StockPilotConfig,
) -> dict[str, Any]:
    inventory_config = config.inventory_simulation
    unique_id = str(scenario["unique_id"])
    cutoff = pd.Timestamp(scenario["cutoff"])
    cutoff_label = _date_label(cutoff)
    on_hand = int(scenario["initial_on_hand"])
    open_orders = _initial_open_orders(scenario, actuals)
    cycle_stockout: dict[int, bool] = {}
    trace_records: list[dict[str, Any]] = []
    recommendation_records: list[dict[str, Any]] = []
    totals = _empty_totals()

    for day_index, actual_row in enumerate(actuals.to_dict(orient="records")):
        date = pd.Timestamp(actual_row["ds"])
        cycle_index = day_index // inventory_config.review_period_days
        cycle_stockout.setdefault(cycle_index, False)
        starting_on_hand = on_hand
        arrival_units = _receive_arrivals(open_orders, date)
        on_hand += arrival_units
        inventory_position_before_order = on_hand + _units_on_order(open_orders)

        review_event_index: int | None = None
        order_diagnostics = _zero_order_diagnostics()
        policy_result: dict[str, Any] | None = None
        expected_arrival_date = pd.NaT
        lead_time_days = math.nan
        ordering_cost = 0.0
        purchase_value = 0.0
        order_placed = False

        if day_index % inventory_config.review_period_days == 0:
            review_event_index = day_index // inventory_config.review_period_days
            lead_time_days = _lead_time_days(
                lead_time_lookup,
                unique_id,
                cutoff_label,
                replication,
                review_event_index,
            )
            policy_result = calculate_order_up_to_level(
                policy=combination.policy,
                forecast_model=combination.forecast_model,
                review_date=date,
                scenario=scenario,
                forecasts=model_forecasts,
                config=config,
            )
            unconstrained = (
                float(policy_result["order_up_to_level"])
                - inventory_position_before_order
            )
            order_diagnostics = order_quantity_diagnostics(
                unconstrained,
                minimum_order_quantity=int(scenario["minimum_order_quantity"]),
                case_pack_size=int(scenario["case_pack_size"]),
                supplier_capacity_per_order=int(
                    scenario["supplier_capacity_per_order"]
                ),
            )
            final_quantity = int(order_diagnostics["final_order_quantity"])
            expected_arrival_date = date + pd.to_timedelta(
                int(lead_time_days),
                unit="D",
            )
            if final_quantity > 0:
                open_orders.append(
                    OpenOrder(
                        quantity=final_quantity, arrival_date=expected_arrival_date
                    )
                )
                ordering_cost = float(scenario["fixed_order_cost"])
                purchase_value = final_quantity * float(
                    scenario["purchase_cost_per_unit"]
                )
                order_placed = True
            recommendation_records.append(
                _recommendation_record(
                    scenario=scenario,
                    date=date,
                    replication=replication,
                    combination=combination,
                    inventory_position=inventory_position_before_order,
                    policy_result=policy_result,
                    order_diagnostics=order_diagnostics,
                    lead_time_days=int(lead_time_days),
                    expected_arrival_date=expected_arrival_date
                    if order_placed
                    else pd.NaT,
                )
            )

        demand = int(actual_row["y"])
        fulfilled = min(on_hand, demand)
        lost_units = demand - fulfilled
        ending_on_hand = on_hand - fulfilled
        on_hand = ending_on_hand
        if lost_units > 0 and demand > 0:
            cycle_stockout[cycle_index] = True
        holding_cost = ending_on_hand * float(scenario["holding_cost_per_unit_day"])
        stockout_cost = lost_units * float(scenario["stockout_cost_per_unit"])
        operating_cost = holding_cost + stockout_cost + ordering_cost
        if inventory_config.include_purchase_cost_in_primary_total:
            operating_cost += purchase_value
        totals = _update_totals(
            totals,
            demand=demand,
            fulfilled=fulfilled,
            lost_units=lost_units,
            ending_on_hand=ending_on_hand,
            holding_cost=holding_cost,
            stockout_cost=stockout_cost,
            ordering_cost=ordering_cost,
            operating_cost=operating_cost,
            purchase_value=purchase_value,
            order_diagnostics=order_diagnostics,
        )
        trace_records.append(
            _trace_record(
                scenario=scenario,
                date=date,
                day_index=day_index,
                replication=replication,
                combination=combination,
                starting_on_hand=starting_on_hand,
                arrival_units=arrival_units,
                inventory_position=inventory_position_before_order,
                order_diagnostics=order_diagnostics,
                review_event_index=review_event_index,
                lead_time_days=lead_time_days,
                expected_arrival_date=expected_arrival_date,
                demand=demand,
                fulfilled=fulfilled,
                lost_units=lost_units,
                ending_on_hand=ending_on_hand,
                ending_units_on_order=_units_on_order(open_orders),
                holding_cost=holding_cost,
                stockout_cost=stockout_cost,
                ordering_cost=ordering_cost,
                total_operating_cost=operating_cost,
                purchase_value=purchase_value,
                policy_result=policy_result,
            )
        )

    metrics = _metric_record(
        scenario=scenario,
        combination=combination,
        replication=replication,
        totals=totals,
        cycle_stockout=cycle_stockout,
        ending_on_hand=on_hand,
        ending_units_on_order=_units_on_order(open_orders),
        horizon_days=len(actuals),
    )
    return {
        "metrics": metrics,
        "trace": trace_records,
        "recommendations": recommendation_records,
    }


def _initial_open_orders(
    scenario: dict[str, Any],
    actuals: pd.DataFrame,
) -> list[OpenOrder]:
    quantity = int(scenario["initial_units_on_order"])
    if quantity <= 0:
        return []
    first_date = pd.Timestamp(actuals["ds"].iloc[0])
    initial_lead_time = max(1, int(round(float(scenario["lead_time_mean_days"]) / 2)))
    return [
        OpenOrder(
            quantity=quantity,
            arrival_date=first_date + pd.to_timedelta(initial_lead_time, unit="D"),
        )
    ]


def _receive_arrivals(open_orders: list[OpenOrder], date: pd.Timestamp) -> int:
    arriving = [order for order in open_orders if order.arrival_date <= date]
    remaining = [order for order in open_orders if order.arrival_date > date]
    open_orders[:] = remaining
    return int(sum(order.quantity for order in arriving))


def _units_on_order(open_orders: list[OpenOrder]) -> int:
    return int(sum(order.quantity for order in open_orders))


def _lead_time_days(
    lead_time_lookup: dict[tuple[str, str, int, int], int],
    unique_id: str,
    cutoff_label: str,
    replication: int,
    review_event_index: int,
) -> int:
    key = (unique_id, cutoff_label, replication, review_event_index)
    if key not in lead_time_lookup:
        raise InventorySimulationError(f"lead-time draw missing for {key}")
    return lead_time_lookup[key]


def _empty_totals() -> dict[str, float]:
    return {
        "total_demand": 0.0,
        "fulfilled_demand": 0.0,
        "lost_units": 0.0,
        "stockout_days": 0.0,
        "sum_on_hand": 0.0,
        "max_on_hand": 0.0,
        "number_orders": 0.0,
        "total_ordered_units": 0.0,
        "holding_cost": 0.0,
        "stockout_cost": 0.0,
        "ordering_cost": 0.0,
        "total_operating_cost": 0.0,
        "purchase_value": 0.0,
        "supplier_capacity_constrained_units": 0.0,
    }


def _update_totals(
    totals: dict[str, float],
    *,
    demand: int,
    fulfilled: int,
    lost_units: int,
    ending_on_hand: int,
    holding_cost: float,
    stockout_cost: float,
    ordering_cost: float,
    operating_cost: float,
    purchase_value: float,
    order_diagnostics: dict[str, Any],
) -> dict[str, float]:
    updated = dict(totals)
    updated["total_demand"] += demand
    updated["fulfilled_demand"] += fulfilled
    updated["lost_units"] += lost_units
    updated["stockout_days"] += 1 if lost_units > 0 and demand > 0 else 0
    updated["sum_on_hand"] += ending_on_hand
    updated["max_on_hand"] = max(updated["max_on_hand"], ending_on_hand)
    final_order_quantity = int(order_diagnostics["final_order_quantity"])
    updated["number_orders"] += 1 if final_order_quantity > 0 else 0
    updated["total_ordered_units"] += final_order_quantity
    updated["holding_cost"] += holding_cost
    updated["stockout_cost"] += stockout_cost
    updated["ordering_cost"] += ordering_cost
    updated["total_operating_cost"] += operating_cost
    updated["purchase_value"] += purchase_value
    updated["supplier_capacity_constrained_units"] += int(
        order_diagnostics["capacity_constrained_units"]
    )
    return updated


def _metric_record(
    *,
    scenario: dict[str, Any],
    combination: PolicyModelCombination,
    replication: int,
    totals: dict[str, float],
    cycle_stockout: dict[int, bool],
    ending_on_hand: int,
    ending_units_on_order: int,
    horizon_days: int,
) -> dict[str, Any]:
    avg_on_hand = totals["sum_on_hand"] / horizon_days if horizon_days else math.nan
    total_demand = totals["total_demand"]
    fill_rate = (
        totals["fulfilled_demand"] / total_demand if total_demand > 0 else math.nan
    )
    completed_cycles = len(cycle_stockout)
    cycle_service_level = (
        sum(not had_stockout for had_stockout in cycle_stockout.values())
        / completed_cycles
        if completed_cycles
        else math.nan
    )
    inventory_turnover = (
        totals["fulfilled_demand"] / avg_on_hand if avg_on_hand > 0 else math.nan
    )
    avg_order_quantity = (
        totals["total_ordered_units"] / totals["number_orders"]
        if totals["number_orders"] > 0
        else math.nan
    )
    return {
        "unique_id": scenario["unique_id"],
        "cutoff": pd.Timestamp(scenario["cutoff"]),
        "validation_window": int(scenario["validation_window"]),
        "policy": combination.policy,
        "forecast_model": combination.forecast_model,
        "replication": replication,
        "service_mode": scenario["service_mode"],
        "total_demand": total_demand,
        "fulfilled_demand": totals["fulfilled_demand"],
        "lost_units": totals["lost_units"],
        "fill_rate": fill_rate,
        "cycle_service_level": cycle_service_level,
        "completed_replenishment_cycles": completed_cycles,
        "stockout_days": totals["stockout_days"],
        "avg_on_hand": avg_on_hand,
        "max_on_hand": totals["max_on_hand"],
        "ending_on_hand": float(ending_on_hand),
        "ending_units_on_order": float(ending_units_on_order),
        "number_orders": totals["number_orders"],
        "total_ordered_units": totals["total_ordered_units"],
        "avg_order_quantity": avg_order_quantity,
        "inventory_turnover": inventory_turnover,
        "holding_cost": totals["holding_cost"],
        "stockout_cost": totals["stockout_cost"],
        "ordering_cost": totals["ordering_cost"],
        "total_operating_cost": totals["total_operating_cost"],
        "purchase_value": totals["purchase_value"],
        "supplier_capacity_constrained_units": totals[
            "supplier_capacity_constrained_units"
        ],
        "synthetic_data_label": "synthetic_logistics_validation_simulation",
        "final_holdout_used": False,
    }


def _recommendation_record(
    *,
    scenario: dict[str, Any],
    date: pd.Timestamp,
    replication: int,
    combination: PolicyModelCombination,
    inventory_position: int,
    policy_result: dict[str, Any],
    order_diagnostics: dict[str, Any],
    lead_time_days: int,
    expected_arrival_date: pd.Timestamp,
) -> dict[str, Any]:
    rationale = (
        f"{combination.policy} uses {policy_result['lead_time_demand_method']}; "
        "recommendation is retrospective validation scenario output, not a "
        "current purchase order."
    )
    return {
        "unique_id": scenario["unique_id"],
        "cutoff": pd.Timestamp(scenario["cutoff"]),
        "validation_window": int(scenario["validation_window"]),
        "review_date": date,
        "replication": replication,
        "policy": combination.policy,
        "forecast_model": combination.forecast_model,
        "inventory_position": int(inventory_position),
        "protection_period_days": float(scenario["protection_period_days"]),
        "requested_protection_days": int(policy_result["requested_protection_days"]),
        "available_protection_days": int(policy_result["available_protection_days"]),
        "forecast_truncated": bool(policy_result["forecast_truncated"]),
        "forecast_missing_days": int(policy_result["forecast_missing_days"]),
        "order_up_to_level": float(policy_result["order_up_to_level"]),
        "expected_protection_period_demand": float(
            policy_result["expected_protection_period_demand"]
        ),
        "safety_stock_units": float(policy_result["safety_stock_units"]),
        **order_diagnostics,
        "expected_arrival_date": expected_arrival_date,
        "lead_time_days": lead_time_days,
        "case_pack_size": int(scenario["case_pack_size"]),
        "minimum_order_quantity": int(scenario["minimum_order_quantity"]),
        "supplier_capacity_per_order": int(scenario["supplier_capacity_per_order"]),
        "rationale": rationale,
        "prediction_interval_joint_calibration_warning": policy_result[
            "prediction_interval_joint_calibration_warning"
        ],
        "synthetic_data_label": "synthetic_replenishment_recommendation",
        "not_current_order": True,
    }


def _trace_record(
    *,
    scenario: dict[str, Any],
    date: pd.Timestamp,
    day_index: int,
    replication: int,
    combination: PolicyModelCombination,
    starting_on_hand: int,
    arrival_units: int,
    inventory_position: int,
    order_diagnostics: dict[str, Any],
    review_event_index: int | None,
    lead_time_days: float,
    expected_arrival_date: pd.Timestamp,
    demand: int,
    fulfilled: int,
    lost_units: int,
    ending_on_hand: int,
    ending_units_on_order: int,
    holding_cost: float,
    stockout_cost: float,
    ordering_cost: float,
    total_operating_cost: float,
    purchase_value: float,
    policy_result: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "unique_id": scenario["unique_id"],
        "cutoff": pd.Timestamp(scenario["cutoff"]),
        "validation_window": int(scenario["validation_window"]),
        "ds": date,
        "day_index": day_index,
        "replication": replication,
        "policy": combination.policy,
        "forecast_model": combination.forecast_model,
        "review_event_index": review_event_index,
        "starting_on_hand": int(starting_on_hand),
        "arrival_units": int(arrival_units),
        "inventory_position": int(inventory_position),
        "order_up_to_level": (
            float(policy_result["order_up_to_level"])
            if policy_result is not None
            else math.nan
        ),
        **order_diagnostics,
        "lead_time_days": lead_time_days,
        "expected_arrival_date": expected_arrival_date,
        "demand": int(demand),
        "fulfilled_demand": int(fulfilled),
        "lost_units": int(lost_units),
        "ending_on_hand": int(ending_on_hand),
        "ending_units_on_order": int(ending_units_on_order),
        "holding_cost": float(holding_cost),
        "stockout_cost": float(stockout_cost),
        "ordering_cost": float(ordering_cost),
        "total_operating_cost": float(total_operating_cost),
        "purchase_value": float(purchase_value),
        "stockout_occurred": bool(lost_units > 0 and demand > 0),
        "event_order": (
            "receive_arrivals -> review_and_order -> realize_demand -> "
            "calculate_end_of_day_costs"
        ),
        "synthetic_data_label": "synthetic_inventory_daily_trace",
    }


def _zero_order_diagnostics() -> dict[str, Any]:
    return {
        "unconstrained_order_quantity": 0.0,
        "nonnegative_order_quantity": 0,
        "moq_adjusted_order_quantity": 0,
        "case_pack_adjusted_order_quantity": 0,
        "final_order_quantity": 0,
        "capacity_constrained_units": 0,
    }


def _forecasts_for_combination(
    forecast_lookup: dict[tuple[str, str, str], pd.DataFrame],
    unique_id: str,
    cutoff_label: str,
    combination: PolicyModelCombination,
) -> pd.DataFrame | None:
    if combination.forecast_model == HISTORICAL_BENCHMARK_MODEL:
        return None
    key = (unique_id, cutoff_label, combination.forecast_model)
    if key not in forecast_lookup:
        raise InventorySimulationError(f"forecast rows missing for {key}")
    return forecast_lookup[key]


def _forecast_lookup(
    forecasts: pd.DataFrame,
) -> dict[tuple[str, str, str], pd.DataFrame]:
    lookup: dict[tuple[str, str, str], pd.DataFrame] = {}
    grouped = forecasts.groupby(["unique_id", "cutoff", "model"], sort=True)
    for (unique_id, cutoff, model), group in grouped:
        lookup[(str(unique_id), _date_label(pd.Timestamp(cutoff)), str(model))] = (
            group.sort_values("ds").copy()
        )
    return lookup


def _actual_demand_lookup(
    forecasts: pd.DataFrame,
) -> dict[tuple[str, str], pd.DataFrame]:
    first_model = sorted(forecasts["model"].astype(str).unique())[0]
    actuals = forecasts.loc[forecasts["model"].astype(str) == first_model].copy()
    lookup: dict[tuple[str, str], pd.DataFrame] = {}
    grouped = actuals.groupby(["unique_id", "cutoff"], sort=True)
    for (unique_id, cutoff), group in grouped:
        lookup[(str(unique_id), _date_label(pd.Timestamp(cutoff)))] = group[
            ["ds", "y"]
        ].sort_values("ds")
    return lookup


def _lead_time_lookup(
    lead_time_draws: pd.DataFrame,
) -> dict[tuple[str, str, int, int], int]:
    records: dict[tuple[str, str, int, int], int] = {}
    for row in lead_time_draws.to_dict(orient="records"):
        records[
            (
                str(row["unique_id"]),
                _date_label(pd.Timestamp(row["cutoff"])),
                int(row["replication"]),
                int(row["review_event_index"]),
            )
        ] = int(row["lead_time_days"])
    return records


def _normalize_date_columns(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
) -> pd.DataFrame:
    normalized = frame.copy()
    for column in columns:
        normalized[column] = pd.to_datetime(normalized[column], errors="raise")
    return normalized


def _date_label(value: pd.Timestamp) -> str:
    return cast(str, value.date().isoformat())
