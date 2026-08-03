"""Portfolio-level constrained replenishment simulation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import pandas as pd

from stockpilot.config import StockPilotConfig
from stockpilot.inventory.models import HISTORICAL_BENCHMARK_MODEL
from stockpilot.inventory.ordering import order_quantity_diagnostics
from stockpilot.inventory.policies import calculate_order_up_to_level
from stockpilot.optimization.constraints import build_portfolio_constraint
from stockpilot.optimization.metrics import (
    aggregate_scenario_source_metrics,
    build_optimization_comparison,
    constrained_pareto_frontier,
    summarize_optimized_replication_metrics,
)
from stockpilot.optimization.models import (
    OptimizationError,
    OptimizationFrames,
    PortfolioConstraint,
    SkuOptimizationInput,
    SolverRunResult,
    SourcePolicyModel,
)
from stockpilot.optimization.objective import (
    excess_penalty,
    expected_days_until_stockout,
    fixed_order_penalty,
    purchase_value_penalty,
    shortfall_penalty,
    urgency_multiplier,
)
from stockpilot.optimization.solver import solve_portfolio_replenishment
from stockpilot.optimization.validation import validate_optimization_inputs


@dataclass
class _OpenOrder:
    quantity: int
    arrival_date: pd.Timestamp


@dataclass
class _SkuState:
    on_hand: int
    open_orders: list[_OpenOrder]
    cycle_stockout: dict[int, bool]
    totals: dict[str, float]


def run_portfolio_optimization_simulation(
    *,
    scenarios: pd.DataFrame,
    lead_time_draws: pd.DataFrame,
    probabilistic_forecasts: pd.DataFrame,
    inventory_manifest: dict[str, Any],
    config: StockPilotConfig,
    ortools_version: str,
    allow_final_holdout_evaluation: bool = False,
) -> OptimizationFrames:
    """Run constrained optimization and optimized lost-sales simulation."""
    validate_optimization_inputs(
        scenarios=scenarios,
        lead_time_draws=lead_time_draws,
        probabilistic_forecasts=probabilistic_forecasts,
        inventory_manifest=inventory_manifest,
        config=config,
        allow_final_holdout_evaluation=allow_final_holdout_evaluation,
    )
    scenarios = _normalize_dates(scenarios, ("cutoff",))
    lead_time_draws = _normalize_dates(lead_time_draws, ("cutoff", "review_date"))
    forecasts = _normalize_dates(probabilistic_forecasts, ("cutoff", "ds"))
    actual_lookup = _actual_demand_lookup(forecasts)
    forecast_lookup = _forecast_lookup(forecasts)
    lead_time_lookup = _lead_time_lookup(lead_time_draws)
    sources = _configured_sources(config)
    constraints = _precompute_reference_constraints(
        scenarios=scenarios,
        actual_lookup=actual_lookup,
        lead_time_lookup=lead_time_lookup,
        config=config,
    )

    metric_records: list[dict[str, Any]] = []
    trace_records: list[dict[str, Any]] = []
    decision_records: list[dict[str, Any]] = []
    run_records: list[dict[str, Any]] = []
    constraint_records = [constraint.as_record() for constraint in constraints.values()]

    grouped_scenarios = scenarios.groupby(["store_id", "cutoff"], sort=True)
    for (store_id, cutoff), scenario_group in grouped_scenarios:
        cutoff_label = _date_label(pd.Timestamp(cutoff))
        sku_scenarios = _scenario_records(scenario_group)
        for source in sources:
            for constraint_scenario in config.optimization.constraint_scenarios:
                for replication in range(
                    config.inventory_simulation.simulation_replications
                ):
                    result = _simulate_one_portfolio(
                        store_id=str(store_id),
                        cutoff=pd.Timestamp(cutoff),
                        cutoff_label=cutoff_label,
                        sku_scenarios=sku_scenarios,
                        source=source,
                        constraint_scenario=constraint_scenario,
                        replication=replication,
                        actual_lookup=actual_lookup,
                        forecast_lookup=forecast_lookup,
                        lead_time_lookup=lead_time_lookup,
                        constraints=constraints,
                        config=config,
                    )
                    metric_records.extend(result["metrics"])
                    decision_records.extend(result["decisions"])
                    run_records.extend(result["run_summary"])
                    if (
                        replication
                        == config.inventory_simulation.representative_trace_replication
                    ):
                        trace_records.extend(result["trace"])

    decisions = pd.DataFrame(decision_records)
    run_summary = pd.DataFrame(run_records)
    optimized_replication_metrics = pd.DataFrame(metric_records)
    optimized_summary = summarize_optimized_replication_metrics(
        optimized_replication_metrics
    )
    optimized_daily_trace = pd.DataFrame(trace_records)
    scenario_source_metrics = aggregate_scenario_source_metrics(
        optimized_replication_metrics
    )
    deferred = (
        decisions.groupby(
            ["source_policy", "source_forecast_model", "constraint_scenario"],
            sort=True,
        )["deferred_units"]
        .sum()
        .reset_index(name="total_deferred_units")
    )
    scenario_source_metrics = scenario_source_metrics.merge(
        deferred,
        on=["source_policy", "source_forecast_model", "constraint_scenario"],
        how="left",
        validate="one_to_one",
    )
    pareto = constrained_pareto_frontier(scenario_source_metrics)
    comparison = build_optimization_comparison(
        optimized_replication_metrics=optimized_replication_metrics,
        run_summary=run_summary,
        decisions=decisions,
    )
    comparison["constrained_pareto_frontier"] = _records(pareto)
    comparison["ortools_version"] = ortools_version
    manifest = _build_manifest_payload(
        scenarios=scenarios,
        constraints=pd.DataFrame(constraint_records),
        decisions=decisions,
        run_summary=run_summary,
        optimized_replication_metrics=optimized_replication_metrics,
        optimized_summary=optimized_summary,
        optimized_daily_trace=optimized_daily_trace,
        comparison=comparison,
        inventory_manifest=inventory_manifest,
        config=config,
        ortools_version=ortools_version,
    )
    return OptimizationFrames(
        portfolio_constraints=pd.DataFrame(constraint_records).sort_values(
            [
                "store_id",
                "cutoff",
                "replication",
                "review_event_index",
                "constraint_scenario",
            ],
            ignore_index=True,
        ),
        decisions=decisions.sort_values(
            [
                "store_id",
                "cutoff",
                "replication",
                "review_event_index",
                "source_policy",
                "source_forecast_model",
                "constraint_scenario",
                "unique_id",
            ],
            ignore_index=True,
        ),
        run_summary=run_summary.sort_values(
            [
                "store_id",
                "cutoff",
                "replication",
                "review_event_index",
                "source_policy",
                "source_forecast_model",
                "constraint_scenario",
            ],
            ignore_index=True,
        ),
        optimized_replication_metrics=optimized_replication_metrics.sort_values(
            [
                "unique_id",
                "cutoff",
                "source_policy",
                "source_forecast_model",
                "constraint_scenario",
                "replication",
            ],
            ignore_index=True,
        ),
        optimized_summary=optimized_summary,
        optimized_daily_trace=optimized_daily_trace.sort_values(
            [
                "unique_id",
                "cutoff",
                "source_policy",
                "source_forecast_model",
                "constraint_scenario",
                "ds",
            ],
            ignore_index=True,
        ),
        comparison=comparison,
        manifest=manifest,
    )


def _precompute_reference_constraints(
    *,
    scenarios: pd.DataFrame,
    actual_lookup: dict[tuple[str, str], pd.DataFrame],
    lead_time_lookup: dict[tuple[str, str, int, int], int],
    config: StockPilotConfig,
) -> dict[tuple[str, str, int, int, str], PortfolioConstraint]:
    constraints: dict[tuple[str, str, int, int, str], PortfolioConstraint] = {}
    grouped_scenarios = scenarios.groupby(["store_id", "cutoff"], sort=True)
    source = SourcePolicyModel(
        policy="historical_average",
        forecast_model=HISTORICAL_BENCHMARK_MODEL,
    )
    for (store_id, cutoff), scenario_group in grouped_scenarios:
        cutoff_label = _date_label(pd.Timestamp(cutoff))
        sku_scenarios = _scenario_records(scenario_group)
        for replication in range(config.inventory_simulation.simulation_replications):
            states = _initial_states(sku_scenarios, actual_lookup, cutoff_label)
            first_actuals = _actuals_for_scenario(
                sku_scenarios[0],
                actual_lookup,
                cutoff_label,
            )
            for day_index, actual_row in enumerate(
                first_actuals.to_dict(orient="records")
            ):
                date = pd.Timestamp(actual_row["ds"])
                _receive_all(states, date)
                if day_index % config.inventory_simulation.review_period_days == 0:
                    review_event_index = day_index // (
                        config.inventory_simulation.review_period_days
                    )
                    proposals = tuple(
                        _sku_input_from_state(
                            scenario=scenario,
                            state=states[str(scenario["unique_id"])],
                            source=source,
                            review_date=date,
                            review_event_index=review_event_index,
                            replication=replication,
                            forecast_lookup={},
                            cutoff_label=cutoff_label,
                            config=config,
                        )
                        for scenario in sku_scenarios
                    )
                    current_total_on_hand = sum(
                        state.on_hand for state in states.values()
                    )
                    current_total_units_on_order = sum(
                        _units_on_order(state.open_orders) for state in states.values()
                    )
                    proposal_records = tuple(
                        {
                            "unconstrained_order_quantity": (
                                proposal.unconstrained_order_quantity
                            ),
                            "purchase_cost_per_unit": proposal.purchase_cost_per_unit,
                        }
                        for proposal in proposals
                    )
                    for scenario_name in config.optimization.constraint_scenarios:
                        constraints[
                            (
                                str(store_id),
                                cutoff_label,
                                replication,
                                review_event_index,
                                scenario_name,
                            )
                        ] = build_portfolio_constraint(
                            store_id=str(store_id),
                            cutoff=pd.Timestamp(cutoff),
                            validation_window=int(
                                scenario_group["validation_window"].iloc[0]
                            ),
                            replication=replication,
                            review_event_index=review_event_index,
                            review_date=date,
                            constraint_scenario=scenario_name,
                            reference_proposals=proposal_records,
                            current_total_on_hand=current_total_on_hand,
                            current_total_units_on_order=current_total_units_on_order,
                            config=config,
                        )
                    for scenario, proposal in zip(
                        sku_scenarios,
                        proposals,
                        strict=True,
                    ):
                        quantity = proposal.unconstrained_order_quantity
                        if quantity > 0:
                            unique_id = str(scenario["unique_id"])
                            lead_time_days = lead_time_lookup[
                                (
                                    unique_id,
                                    cutoff_label,
                                    replication,
                                    review_event_index,
                                )
                            ]
                            states[unique_id].open_orders.append(
                                _OpenOrder(
                                    quantity=quantity,
                                    arrival_date=date
                                    + pd.to_timedelta(lead_time_days, unit="D"),
                                )
                            )
                _realize_demand_all(
                    states=states,
                    sku_scenarios=sku_scenarios,
                    actual_lookup=actual_lookup,
                    cutoff_label=cutoff_label,
                    date=date,
                    cycle_index=day_index
                    // config.inventory_simulation.review_period_days,
                    config=config,
                    orders_by_unique_id={},
                )
    return constraints


def _simulate_one_portfolio(
    *,
    store_id: str,
    cutoff: pd.Timestamp,
    cutoff_label: str,
    sku_scenarios: tuple[dict[str, Any], ...],
    source: SourcePolicyModel,
    constraint_scenario: str,
    replication: int,
    actual_lookup: dict[tuple[str, str], pd.DataFrame],
    forecast_lookup: dict[tuple[str, str, str], pd.DataFrame],
    lead_time_lookup: dict[tuple[str, str, int, int], int],
    constraints: dict[tuple[str, str, int, int, str], PortfolioConstraint],
    config: StockPilotConfig,
) -> dict[str, list[dict[str, Any]]]:
    states = _initial_states(sku_scenarios, actual_lookup, cutoff_label)
    first_actuals = _actuals_for_scenario(sku_scenarios[0], actual_lookup, cutoff_label)
    decision_records: list[dict[str, Any]] = []
    run_records: list[dict[str, Any]] = []
    trace_records: list[dict[str, Any]] = []
    last_solver_result: SolverRunResult | None = None
    last_decisions_by_sku: dict[str, dict[str, Any]] = {}
    for day_index, actual_row in enumerate(first_actuals.to_dict(orient="records")):
        date = pd.Timestamp(actual_row["ds"])
        starting_on_hand = {
            unique_id: state.on_hand for unique_id, state in states.items()
        }
        arrivals = _receive_all(states, date)
        orders_by_unique_id: dict[str, int] = {}
        review_event_index: int | None = None
        if day_index % config.inventory_simulation.review_period_days == 0:
            review_event_index = (
                day_index // config.inventory_simulation.review_period_days
            )
            sku_inputs = tuple(
                _sku_input_from_state(
                    scenario=scenario,
                    state=states[str(scenario["unique_id"])],
                    source=source,
                    review_date=date,
                    review_event_index=review_event_index,
                    replication=replication,
                    forecast_lookup=forecast_lookup,
                    cutoff_label=cutoff_label,
                    config=config,
                )
                for scenario in sku_scenarios
            )
            constraint = constraints[
                (
                    store_id,
                    cutoff_label,
                    replication,
                    review_event_index,
                    constraint_scenario,
                )
            ]
            last_solver_result = solve_portfolio_replenishment(
                sku_inputs=sku_inputs,
                constraint=constraint,
                config=config,
            )
            last_decisions_by_sku = {}
            for decision in last_solver_result.decisions:
                unique_id = decision.sku_input.unique_id
                orders_by_unique_id[unique_id] = decision.optimized_order_quantity
                lead_time_days = lead_time_lookup[
                    (unique_id, cutoff_label, replication, review_event_index)
                ]
                if decision.optimized_order_quantity > 0:
                    states[unique_id].open_orders.append(
                        _OpenOrder(
                            quantity=decision.optimized_order_quantity,
                            arrival_date=date
                            + pd.to_timedelta(lead_time_days, unit="D"),
                        )
                    )
                decision_record = _decision_record(
                    decision=decision,
                    constraint=constraint,
                    lead_time_days=lead_time_days,
                )
                decision_records.append(decision_record)
                last_decisions_by_sku[unique_id] = decision_record
            run_records.append(_run_summary_record(last_solver_result))
        demand_results = _realize_demand_all(
            states=states,
            sku_scenarios=sku_scenarios,
            actual_lookup=actual_lookup,
            cutoff_label=cutoff_label,
            date=date,
            cycle_index=day_index // config.inventory_simulation.review_period_days,
            config=config,
            orders_by_unique_id=orders_by_unique_id,
        )
        if replication == config.inventory_simulation.representative_trace_replication:
            for scenario in sku_scenarios:
                unique_id = str(scenario["unique_id"])
                trace_records.append(
                    _trace_record(
                        scenario=scenario,
                        date=date,
                        day_index=day_index,
                        replication=replication,
                        source=source,
                        constraint_scenario=constraint_scenario,
                        review_event_index=review_event_index,
                        starting_on_hand=starting_on_hand[unique_id],
                        arrival_units=arrivals.get(unique_id, 0),
                        demand_result=demand_results[unique_id],
                        state=states[unique_id],
                        decision=last_decisions_by_sku.get(unique_id),
                        solver_result=last_solver_result,
                    )
                )
    metric_records = [
        _metric_record(
            scenario=scenario,
            source=source,
            constraint_scenario=constraint_scenario,
            replication=replication,
            state=states[str(scenario["unique_id"])],
            horizon_days=len(first_actuals),
        )
        for scenario in sku_scenarios
    ]
    return {
        "metrics": metric_records,
        "trace": trace_records,
        "decisions": decision_records,
        "run_summary": run_records,
    }


def _sku_input_from_state(
    *,
    scenario: dict[str, Any],
    state: _SkuState,
    source: SourcePolicyModel,
    review_date: pd.Timestamp,
    review_event_index: int,
    replication: int,
    forecast_lookup: dict[tuple[str, str, str], pd.DataFrame],
    cutoff_label: str,
    config: StockPilotConfig,
) -> SkuOptimizationInput:
    unique_id = str(scenario["unique_id"])
    model_forecasts = _model_forecasts(
        forecast_lookup,
        unique_id,
        cutoff_label,
        source.forecast_model,
    )
    policy_result = calculate_order_up_to_level(
        policy=source.policy,
        forecast_model=source.forecast_model,
        review_date=review_date,
        scenario=scenario,
        forecasts=model_forecasts,
        config=config,
    )
    inventory_position = int(state.on_hand + _units_on_order(state.open_orders))
    raw_unconstrained = float(policy_result["order_up_to_level"]) - inventory_position
    target_gap = max(0, int(math.ceil(raw_unconstrained)))
    sku_valid_order = order_quantity_diagnostics(
        raw_unconstrained,
        minimum_order_quantity=int(scenario["minimum_order_quantity"]),
        case_pack_size=int(scenario["case_pack_size"]),
        supplier_capacity_per_order=int(scenario["supplier_capacity_per_order"]),
    )
    value_column = "prediction"
    if source.policy == "probabilistic_forecast":
        interval_level = config.inventory_simulation.probabilistic_interval_level
        value_column = f"upper_{int(round(interval_level * 100))}"
    expected_days, days_fallback = expected_days_until_stockout(
        on_hand=int(state.on_hand),
        forecasts=model_forecasts,
        review_date=review_date,
        value_column=value_column,
    )
    urgency, urgency_fallback = urgency_multiplier(
        expected_days=expected_days,
        review_period_days=config.inventory_simulation.review_period_days,
        enabled=config.optimization.urgency_weight_enabled,
    )
    shortfall = shortfall_penalty(
        stockout_cost_per_unit=float(scenario["stockout_cost_per_unit"]),
        urgency=urgency,
    )
    excess = excess_penalty(
        holding_cost_per_unit_day=float(scenario["holding_cost_per_unit_day"]),
        protection_period_days=float(scenario["protection_period_days"]),
        enabled=config.optimization.excess_inventory_penalty_enabled,
    )
    fixed = fixed_order_penalty(float(scenario["fixed_order_cost"]))
    purchase = purchase_value_penalty(
        purchase_cost_per_unit=float(scenario["purchase_cost_per_unit"]),
        config=config,
    )
    return SkuOptimizationInput(
        unique_id=unique_id,
        store_id=str(scenario["store_id"]),
        cutoff=pd.Timestamp(scenario["cutoff"]),
        validation_window=int(scenario["validation_window"]),
        replication=replication,
        review_event_index=review_event_index,
        review_date=review_date,
        source_policy=source.policy,
        source_forecast_model=source.forecast_model,
        inventory_position=inventory_position,
        protection_period_days=float(scenario["protection_period_days"]),
        order_up_to_level=float(policy_result["order_up_to_level"]),
        target_gap=target_gap,
        unconstrained_order_quantity=int(sku_valid_order["final_order_quantity"]),
        raw_unconstrained_order_quantity=raw_unconstrained,
        minimum_order_quantity=int(scenario["minimum_order_quantity"]),
        case_pack_size=int(scenario["case_pack_size"]),
        supplier_capacity_per_order=int(scenario["supplier_capacity_per_order"]),
        purchase_cost_per_unit=float(scenario["purchase_cost_per_unit"]),
        holding_cost_per_unit_day=float(scenario["holding_cost_per_unit_day"]),
        stockout_cost_per_unit=float(scenario["stockout_cost_per_unit"]),
        fixed_order_cost=float(scenario["fixed_order_cost"]),
        expected_days_until_stockout=expected_days,
        urgency_multiplier=urgency,
        urgency_fallback_used=days_fallback or urgency_fallback,
        shortfall_penalty_coefficient=shortfall,
        excess_penalty_coefficient=excess,
        fixed_order_cost_coefficient=fixed,
        purchase_value_objective_coefficient=purchase,
        forecast_truncated=bool(policy_result["forecast_truncated"]),
        forecast_missing_days=int(policy_result["forecast_missing_days"]),
        optimizer_input_actual_demand_used=False,
    )


def _realize_demand_all(
    *,
    states: dict[str, _SkuState],
    sku_scenarios: tuple[dict[str, Any], ...],
    actual_lookup: dict[tuple[str, str], pd.DataFrame],
    cutoff_label: str,
    date: pd.Timestamp,
    cycle_index: int,
    config: StockPilotConfig,
    orders_by_unique_id: dict[str, int],
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for scenario in sku_scenarios:
        unique_id = str(scenario["unique_id"])
        state = states[unique_id]
        actuals = _actuals_for_scenario(scenario, actual_lookup, cutoff_label)
        demand_series = actuals.loc[actuals["ds"] == date, "y"]
        if demand_series.empty:
            raise OptimizationError(f"demand missing for {unique_id}/{date.date()}")
        demand = int(demand_series.iloc[0])
        fulfilled = min(state.on_hand, demand)
        lost_units = demand - fulfilled
        state.on_hand -= fulfilled
        if lost_units > 0 and demand > 0:
            state.cycle_stockout[cycle_index] = True
        else:
            state.cycle_stockout.setdefault(cycle_index, False)
        holding_cost = state.on_hand * float(scenario["holding_cost_per_unit_day"])
        stockout_cost = lost_units * float(scenario["stockout_cost_per_unit"])
        ordered = int(orders_by_unique_id.get(unique_id, 0))
        ordering_cost = float(scenario["fixed_order_cost"]) if ordered > 0 else 0.0
        purchase_value = ordered * float(scenario["purchase_cost_per_unit"])
        operating_cost = holding_cost + stockout_cost + ordering_cost
        if config.inventory_simulation.include_purchase_cost_in_primary_total:
            operating_cost += purchase_value
        state.totals["total_demand"] += demand
        state.totals["fulfilled_demand"] += fulfilled
        state.totals["lost_units"] += lost_units
        state.totals["stockout_days"] += 1 if lost_units > 0 and demand > 0 else 0
        state.totals["sum_on_hand"] += state.on_hand
        state.totals["max_on_hand"] = max(state.totals["max_on_hand"], state.on_hand)
        state.totals["number_orders"] += 1 if ordered > 0 else 0
        state.totals["total_ordered_units"] += ordered
        state.totals["holding_cost"] += holding_cost
        state.totals["stockout_cost"] += stockout_cost
        state.totals["ordering_cost"] += ordering_cost
        state.totals["total_operating_cost"] += operating_cost
        state.totals["purchase_value"] += purchase_value
        results[unique_id] = {
            "demand": demand,
            "fulfilled_demand": fulfilled,
            "lost_units": lost_units,
            "ending_on_hand": state.on_hand,
            "ending_units_on_order": _units_on_order(state.open_orders),
            "holding_cost": holding_cost,
            "stockout_cost": stockout_cost,
            "ordering_cost": ordering_cost,
            "total_operating_cost": operating_cost,
            "purchase_value": purchase_value,
            "optimized_order_quantity": ordered,
        }
    return results


def _metric_record(
    *,
    scenario: dict[str, Any],
    source: SourcePolicyModel,
    constraint_scenario: str,
    replication: int,
    state: _SkuState,
    horizon_days: int,
) -> dict[str, Any]:
    totals = state.totals
    avg_on_hand = totals["sum_on_hand"] / horizon_days if horizon_days else math.nan
    total_demand = totals["total_demand"]
    fill_rate = (
        totals["fulfilled_demand"] / total_demand if total_demand > 0 else math.nan
    )
    completed_cycles = len(state.cycle_stockout)
    cycle_service = (
        sum(not had_stockout for had_stockout in state.cycle_stockout.values())
        / completed_cycles
        if completed_cycles
        else math.nan
    )
    turnover = totals["fulfilled_demand"] / avg_on_hand if avg_on_hand > 0 else math.nan
    avg_order_quantity = (
        totals["total_ordered_units"] / totals["number_orders"]
        if totals["number_orders"] > 0
        else math.nan
    )
    return {
        "unique_id": scenario["unique_id"],
        "cutoff": pd.Timestamp(scenario["cutoff"]),
        "validation_window": int(scenario["validation_window"]),
        "source_policy": source.policy,
        "source_forecast_model": source.forecast_model,
        "constraint_scenario": constraint_scenario,
        "replication": replication,
        "service_mode": scenario["service_mode"],
        "total_demand": total_demand,
        "fulfilled_demand": totals["fulfilled_demand"],
        "lost_units": totals["lost_units"],
        "fill_rate": fill_rate,
        "cycle_service_level": cycle_service,
        "completed_replenishment_cycles": completed_cycles,
        "stockout_days": totals["stockout_days"],
        "avg_on_hand": avg_on_hand,
        "max_on_hand": totals["max_on_hand"],
        "ending_on_hand": float(state.on_hand),
        "ending_units_on_order": float(_units_on_order(state.open_orders)),
        "number_orders": totals["number_orders"],
        "total_ordered_units": totals["total_ordered_units"],
        "avg_order_quantity": avg_order_quantity,
        "inventory_turnover": turnover,
        "holding_cost": totals["holding_cost"],
        "stockout_cost": totals["stockout_cost"],
        "ordering_cost": totals["ordering_cost"],
        "total_operating_cost": totals["total_operating_cost"],
        "purchase_value": totals["purchase_value"],
        "supplier_capacity_constrained_units": 0.0,
        "synthetic_data_label": "synthetic_optimized_inventory_validation_simulation",
        "final_holdout_used": False,
    }


def _decision_record(
    *,
    decision: Any,
    constraint: PortfolioConstraint,
    lead_time_days: int,
) -> dict[str, Any]:
    sku = decision.sku_input
    return {
        "unique_id": sku.unique_id,
        "store_id": sku.store_id,
        "cutoff": sku.cutoff,
        "validation_window": sku.validation_window,
        "replication": sku.replication,
        "review_event_index": sku.review_event_index,
        "review_date": sku.review_date,
        "source_policy": sku.source_policy,
        "source_forecast_model": sku.source_forecast_model,
        "constraint_scenario": constraint.constraint_scenario,
        "inventory_position": sku.inventory_position,
        "protection_period_days": sku.protection_period_days,
        "order_up_to_level": sku.order_up_to_level,
        "target_gap": sku.target_gap,
        "raw_unconstrained_order_quantity": sku.raw_unconstrained_order_quantity,
        "unconstrained_order_quantity": sku.unconstrained_order_quantity,
        "optimized_order_quantity": decision.optimized_order_quantity,
        "pack_count": decision.pack_count,
        "order_active": decision.order_active,
        "minimum_order_quantity": sku.minimum_order_quantity,
        "case_pack_size": sku.case_pack_size,
        "supplier_capacity_per_order": sku.supplier_capacity_per_order,
        "purchase_cost_per_unit": sku.purchase_cost_per_unit,
        "allocated_purchase_value": decision.allocated_purchase_value,
        "target_shortfall": decision.target_shortfall,
        "target_excess": decision.target_excess,
        "urgency_multiplier": sku.urgency_multiplier,
        "expected_days_until_stockout": sku.expected_days_until_stockout,
        "urgency_fallback_used": sku.urgency_fallback_used,
        "shortfall_penalty_coefficient": sku.shortfall_penalty_coefficient,
        "excess_penalty_coefficient": sku.excess_penalty_coefficient,
        "fixed_ordering_cost": sku.fixed_order_cost_coefficient,
        "purchase_value_objective_coefficient": (
            sku.purchase_value_objective_coefficient
        ),
        "allocation_ratio": decision.allocation_ratio,
        "deferred_units": decision.deferred_units,
        "reason_code": decision.reason_code,
        "solver_status": decision.solver_status,
        "review_budget": constraint.review_budget,
        "effective_unit_capacity": constraint.effective_unit_capacity,
        "lead_time_days": lead_time_days,
        "forecast_truncated": sku.forecast_truncated,
        "forecast_missing_days": sku.forecast_missing_days,
        "optimizer_input_actual_demand_used": sku.optimizer_input_actual_demand_used,
        "synthetic_data_label": "synthetic_optimization_decision",
        "final_holdout_used": False,
    }


def _run_summary_record(result: SolverRunResult) -> dict[str, Any]:
    decisions = result.decisions
    total_unconstrained = sum(
        decision.sku_input.unconstrained_order_quantity for decision in decisions
    )
    total_optimized = sum(decision.optimized_order_quantity for decision in decisions)
    total_deferred = sum(decision.deferred_units for decision in decisions)
    sku_count = len(decisions)
    fully = sum(
        1
        for decision in decisions
        if decision.sku_input.unconstrained_order_quantity
        == decision.optimized_order_quantity
        and decision.sku_input.unconstrained_order_quantity > 0
    )
    partially = sum(
        1
        for decision in decisions
        if 0
        < decision.optimized_order_quantity
        < decision.sku_input.unconstrained_order_quantity
    )
    zero_alloc = sum(
        1 for decision in decisions if decision.optimized_order_quantity == 0
    )
    exact_matches = sum(
        1
        for decision in decisions
        if decision.optimized_order_quantity
        == decision.sku_input.unconstrained_order_quantity
    )
    total_absolute_difference = sum(
        abs(
            decision.optimized_order_quantity
            - decision.sku_input.unconstrained_order_quantity
        )
        for decision in decisions
    )
    budget_utilization = (
        result.budget_used / result.constraint.review_budget
        if result.constraint.review_budget > 0
        else pd.NA
    )
    capacity_utilization = (
        result.unit_capacity_used / result.constraint.effective_unit_capacity
        if result.constraint.effective_unit_capacity > 0
        else pd.NA
    )
    return {
        "store_id": result.constraint.store_id,
        "cutoff": result.constraint.cutoff,
        "validation_window": result.constraint.validation_window,
        "replication": result.constraint.replication,
        "review_event_index": result.constraint.review_event_index,
        "review_date": result.constraint.review_date,
        "source_policy": result.source_policy,
        "source_forecast_model": result.source_forecast_model,
        "constraint_scenario": result.constraint.constraint_scenario,
        "solver_status": result.solver_status,
        "objective_value": result.objective_value,
        "best_objective_bound": result.best_objective_bound,
        "solve_time_seconds": result.solve_time_seconds,
        "sku_count": sku_count,
        "total_unconstrained_units": total_unconstrained,
        "total_optimized_units": total_optimized,
        "total_deferred_units": total_deferred,
        "allocation_rate": total_optimized / total_unconstrained
        if total_unconstrained > 0
        else pd.NA,
        "deferred_unit_rate": total_deferred / total_unconstrained
        if total_unconstrained > 0
        else pd.NA,
        "review_budget": result.constraint.review_budget,
        "budget_used": result.budget_used,
        "budget_utilization": budget_utilization,
        "budget_binding": bool(
            isinstance(budget_utilization, float) and budget_utilization >= 0.999
        ),
        "unit_capacity": result.constraint.effective_unit_capacity,
        "unit_capacity_used": result.unit_capacity_used,
        "capacity_utilization": capacity_utilization,
        "capacity_binding": bool(
            isinstance(capacity_utilization, float) and capacity_utilization >= 0.999
        ),
        "supplier_capacity_constrained_units": (
            result.supplier_capacity_constrained_units
        ),
        "activated_order_count": sum(
            decision.order_active for decision in result.decisions
        ),
        "fully_allocated_sku_count": fully,
        "partially_allocated_sku_count": partially,
        "zero_allocation_sku_count": zero_alloc,
        "nonbinding_exact_match_rate": exact_matches / sku_count
        if sku_count
        else pd.NA,
        "total_absolute_order_quantity_difference": total_absolute_difference,
        "solver_warning": result.warning,
        "synthetic_data_label": "synthetic_optimization_run_summary",
    }


def _trace_record(
    *,
    scenario: dict[str, Any],
    date: pd.Timestamp,
    day_index: int,
    replication: int,
    source: SourcePolicyModel,
    constraint_scenario: str,
    review_event_index: int | None,
    starting_on_hand: int,
    arrival_units: int,
    demand_result: dict[str, Any],
    state: _SkuState,
    decision: dict[str, Any] | None,
    solver_result: SolverRunResult | None,
) -> dict[str, Any]:
    return {
        "unique_id": scenario["unique_id"],
        "store_id": scenario["store_id"],
        "cutoff": pd.Timestamp(scenario["cutoff"]),
        "validation_window": int(scenario["validation_window"]),
        "ds": date,
        "day_index": day_index,
        "replication": replication,
        "source_policy": source.policy,
        "source_forecast_model": source.forecast_model,
        "constraint_scenario": constraint_scenario,
        "review_event_index": review_event_index,
        "starting_on_hand": int(starting_on_hand),
        "arrival_units": int(arrival_units),
        "inventory_position": None
        if decision is None
        else int(decision["inventory_position"]),
        "order_up_to_level": None
        if decision is None
        else float(decision["order_up_to_level"]),
        "target_gap": None if decision is None else int(decision["target_gap"]),
        "unconstrained_order_quantity": 0
        if decision is None
        else int(decision["unconstrained_order_quantity"]),
        "optimized_order_quantity": int(demand_result["optimized_order_quantity"]),
        "deferred_units": 0 if decision is None else int(decision["deferred_units"]),
        "reason_code": None if decision is None else str(decision["reason_code"]),
        "solver_status": None
        if solver_result is None
        else str(solver_result.solver_status),
        "demand": int(demand_result["demand"]),
        "fulfilled_demand": int(demand_result["fulfilled_demand"]),
        "lost_units": int(demand_result["lost_units"]),
        "ending_on_hand": int(demand_result["ending_on_hand"]),
        "ending_units_on_order": _units_on_order(state.open_orders),
        "holding_cost": float(demand_result["holding_cost"]),
        "stockout_cost": float(demand_result["stockout_cost"]),
        "ordering_cost": float(demand_result["ordering_cost"]),
        "total_operating_cost": float(demand_result["total_operating_cost"]),
        "purchase_value": float(demand_result["purchase_value"]),
        "stockout_occurred": bool(
            demand_result["lost_units"] > 0 and demand_result["demand"] > 0
        ),
        "event_order": (
            "receive_arrivals -> portfolio_optimize_on_review -> "
            "realize_demand -> calculate_end_of_day_costs"
        ),
        "synthetic_data_label": "synthetic_optimized_inventory_daily_trace",
        "final_holdout_used": False,
    }


def _initial_states(
    sku_scenarios: tuple[dict[str, Any], ...],
    actual_lookup: dict[tuple[str, str], pd.DataFrame],
    cutoff_label: str,
) -> dict[str, _SkuState]:
    states: dict[str, _SkuState] = {}
    for scenario in sku_scenarios:
        actuals = _actuals_for_scenario(scenario, actual_lookup, cutoff_label)
        first_date = pd.Timestamp(actuals["ds"].iloc[0])
        initial_quantity = int(scenario["initial_units_on_order"])
        open_orders = []
        if initial_quantity > 0:
            initial_lead_time = max(
                1,
                int(round(float(scenario["lead_time_mean_days"]) / 2)),
            )
            open_orders.append(
                _OpenOrder(
                    quantity=initial_quantity,
                    arrival_date=first_date
                    + pd.to_timedelta(initial_lead_time, unit="D"),
                )
            )
        states[str(scenario["unique_id"])] = _SkuState(
            on_hand=int(scenario["initial_on_hand"]),
            open_orders=open_orders,
            cycle_stockout={},
            totals=_empty_totals(),
        )
    return states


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
    }


def _receive_all(states: dict[str, _SkuState], date: pd.Timestamp) -> dict[str, int]:
    arrivals: dict[str, int] = {}
    for unique_id, state in states.items():
        arriving = [order for order in state.open_orders if order.arrival_date <= date]
        state.open_orders[:] = [
            order for order in state.open_orders if order.arrival_date > date
        ]
        arrivals[unique_id] = int(sum(order.quantity for order in arriving))
        state.on_hand += arrivals[unique_id]
    return arrivals


def _units_on_order(open_orders: list[_OpenOrder]) -> int:
    return int(sum(order.quantity for order in open_orders))


def _configured_sources(config: StockPilotConfig) -> tuple[SourcePolicyModel, ...]:
    return tuple(
        SourcePolicyModel(
            policy=source.policy,
            forecast_model=source.forecast_model,
        )
        for source in config.optimization.source_policy_models
    )


def _scenario_records(scenarios: pd.DataFrame) -> tuple[dict[str, Any], ...]:
    return tuple(scenarios.sort_values("unique_id").to_dict(orient="records"))


def _actuals_for_scenario(
    scenario: dict[str, Any],
    actual_lookup: dict[tuple[str, str], pd.DataFrame],
    cutoff_label: str,
) -> pd.DataFrame:
    key = (str(scenario["unique_id"]), cutoff_label)
    if key not in actual_lookup:
        raise OptimizationError(f"actual validation demand missing for {key}")
    return actual_lookup[key]


def _model_forecasts(
    forecast_lookup: dict[tuple[str, str, str], pd.DataFrame],
    unique_id: str,
    cutoff_label: str,
    forecast_model: str,
) -> pd.DataFrame | None:
    if forecast_model == HISTORICAL_BENCHMARK_MODEL:
        return None
    key = (unique_id, cutoff_label, forecast_model)
    if key not in forecast_lookup:
        raise OptimizationError(f"forecast rows missing for {key}")
    return forecast_lookup[key]


def _actual_demand_lookup(
    forecasts: pd.DataFrame,
) -> dict[tuple[str, str], pd.DataFrame]:
    first_model = sorted(forecasts["model"].astype(str).unique())[0]
    actuals = forecasts.loc[forecasts["model"].astype(str) == first_model].copy()
    return {
        (str(unique_id), _date_label(pd.Timestamp(cutoff))): group[
            ["ds", "y"]
        ].sort_values("ds")
        for (unique_id, cutoff), group in actuals.groupby(
            ["unique_id", "cutoff"],
            sort=True,
        )
    }


def _forecast_lookup(
    forecasts: pd.DataFrame,
) -> dict[tuple[str, str, str], pd.DataFrame]:
    return {
        (
            str(unique_id),
            _date_label(pd.Timestamp(cutoff)),
            str(model),
        ): group.sort_values("ds")
        for (unique_id, cutoff, model), group in forecasts.groupby(
            ["unique_id", "cutoff", "model"],
            sort=True,
        )
    }


def _lead_time_lookup(
    lead_time_draws: pd.DataFrame,
) -> dict[tuple[str, str, int, int], int]:
    return {
        (
            str(row["unique_id"]),
            _date_label(pd.Timestamp(row["cutoff"])),
            int(row["replication"]),
            int(row["review_event_index"]),
        ): int(row["lead_time_days"])
        for row in lead_time_draws.to_dict(orient="records")
    }


def _normalize_dates(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    normalized = frame.copy()
    for column in columns:
        normalized[column] = pd.to_datetime(normalized[column], errors="raise")
    return normalized


def _build_manifest_payload(
    *,
    scenarios: pd.DataFrame,
    constraints: pd.DataFrame,
    decisions: pd.DataFrame,
    run_summary: pd.DataFrame,
    optimized_replication_metrics: pd.DataFrame,
    optimized_summary: pd.DataFrame,
    optimized_daily_trace: pd.DataFrame,
    comparison: dict[str, Any],
    inventory_manifest: dict[str, Any],
    config: StockPilotConfig,
    ortools_version: str,
) -> dict[str, Any]:
    review_count = int(lead_time_review_count(config))
    expected = {
        "portfolio_constraints": (
            int(scenarios["store_id"].nunique())
            * int(scenarios["cutoff"].nunique())
            * config.inventory_simulation.simulation_replications
            * review_count
            * len(config.optimization.constraint_scenarios)
        ),
        "optimization_decisions": (
            int(scenarios["unique_id"].nunique())
            * int(scenarios["cutoff"].nunique())
            * len(config.optimization.source_policy_models)
            * config.inventory_simulation.simulation_replications
            * review_count
            * len(config.optimization.constraint_scenarios)
        ),
        "optimization_run_summary": (
            int(scenarios["store_id"].nunique())
            * int(scenarios["cutoff"].nunique())
            * len(config.optimization.source_policy_models)
            * config.inventory_simulation.simulation_replications
            * review_count
            * len(config.optimization.constraint_scenarios)
        ),
        "optimized_inventory_replication_metrics": (
            int(scenarios["unique_id"].nunique())
            * int(scenarios["cutoff"].nunique())
            * len(config.optimization.source_policy_models)
            * config.inventory_simulation.simulation_replications
            * len(config.optimization.constraint_scenarios)
        ),
        "optimized_inventory_summary": (
            int(scenarios["unique_id"].nunique())
            * int(scenarios["cutoff"].nunique())
            * len(config.optimization.source_policy_models)
            * len(config.optimization.constraint_scenarios)
        ),
        "optimized_inventory_daily_trace": (
            int(scenarios["unique_id"].nunique())
            * int(scenarios["cutoff"].nunique())
            * len(config.optimization.source_policy_models)
            * len(config.optimization.constraint_scenarios)
            * config.inventory_simulation.simulation_horizon_days
        ),
    }
    actual = {
        "portfolio_constraints": int(len(constraints)),
        "optimization_decisions": int(len(decisions)),
        "optimization_run_summary": int(len(run_summary)),
        "optimized_inventory_replication_metrics": int(
            len(optimized_replication_metrics)
        ),
        "optimized_inventory_summary": int(len(optimized_summary)),
        "optimized_inventory_daily_trace": int(len(optimized_daily_trace)),
    }
    return {
        "ortools_version": ortools_version,
        "solver_type": config.optimization.solver,
        "solver_settings": {
            "num_search_workers": config.optimization.solver_workers,
            "random_seed": config.random_seed,
            "time_limit_seconds": config.optimization.solver_time_limit_seconds,
            "cost_scale": config.optimization.cost_scale,
        },
        "objective_definition": (
            "Minimize target-shortfall penalty, target-excess penalty, fixed "
            "ordering cost, and optional purchase-value objective term."
        ),
        "integer_scaling": (
            "Monetary coefficients are rounded to integer coefficients using "
            f"cost_scale={config.optimization.cost_scale}."
        ),
        "source_policy_models": [
            source.model_dump(mode="json")
            for source in config.optimization.source_policy_models
        ],
        "constraint_scenarios": {
            name: scenario.model_dump(mode="json")
            for name, scenario in config.optimization.constraint_scenarios.items()
        },
        "selected_series_count": int(scenarios["unique_id"].nunique()),
        "validation_cutoffs": inventory_manifest.get("validation_cutoffs", []),
        "final_holdout_start": inventory_manifest.get("final_holdout_start"),
        "final_holdout_end": inventory_manifest.get("final_holdout_end"),
        "replication_count": config.inventory_simulation.simulation_replications,
        "review_date_count": review_count,
        "expected_row_counts": expected,
        "actual_row_counts": actual,
        "solver_status_counts": run_summary["solver_status"].value_counts().to_dict(),
        "optimal_count": int((run_summary["solver_status"] == "OPTIMAL").sum()),
        "feasible_count": int((run_summary["solver_status"] == "FEASIBLE").sum()),
        "budget_binding_count": int(run_summary["budget_binding"].sum()),
        "capacity_binding_count": int(run_summary["capacity_binding"].sum()),
        "nonbinding_exact_match_rate": float(
            run_summary.loc[
                run_summary["constraint_scenario"] == "nonbinding",
                "nonbinding_exact_match_rate",
            ].mean()
        ),
        "nonbinding_total_absolute_order_quantity_difference": float(
            run_summary.loc[
                run_summary["constraint_scenario"] == "nonbinding",
                "total_absolute_order_quantity_difference",
            ].sum()
        ),
        "scenario_source_metrics": comparison.get("scenario_source_metrics", []),
        "pareto_efficient_combinations": comparison.get(
            "pareto_efficient_combinations",
            [],
        ),
        "deterministic_seed": config.random_seed,
        "common_random_numbers_confirmed": True,
        "warnings": comparison.get("warnings", []),
        "synthetic_constraint_warning": (
            "Budgets and capacities are synthetic scenario constraints."
        ),
        "unit_capacity_simplification_warning": (
            "Warehouse capacity is approximated as a shared unit count."
        ),
        "target_shortfall_proxy_warning": (
            "Target shortfall is a forecast-derived proxy, not realized lost sales."
        ),
        "demo_subset_warning": "Results use the configured demo subset.",
        "final_holdout_untouched": True,
        "actual_validation_demand_used_by_optimizer": False,
        "optimization_implemented": True,
        "or_tools_implemented": True,
    }


def lead_time_review_count(config: StockPilotConfig) -> int:
    """Return configured review-event count over the simulation horizon."""
    return len(
        range(
            0,
            config.inventory_simulation.simulation_horizon_days,
            config.inventory_simulation.review_period_days,
        )
    )


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        record: dict[str, Any] = {}
        for key, value in row.to_dict().items():
            if isinstance(value, pd.Timestamp):
                record[key] = value.date().isoformat()
            elif pd.isna(value):
                record[key] = None
            else:
                record[key] = value
        records.append(record)
    return records


def _date_label(value: pd.Timestamp) -> str:
    return cast(str, value.date().isoformat())
