"""OR-Tools CP-SAT portfolio replenishment solver."""

from __future__ import annotations

import math
from typing import Any

from ortools.sat.python import cp_model

from stockpilot.config import StockPilotConfig
from stockpilot.optimization.explanations import (
    allocation_reason_code,
    validate_reason_code,
)
from stockpilot.optimization.models import (
    ACCEPTED_SOLVER_STATUSES,
    SOLVER_STATUS_NAMES,
    OptimizationError,
    PortfolioConstraint,
    SkuOptimizationInput,
    SolverDecision,
    SolverRunResult,
)
from stockpilot.optimization.objective import scale_cost, scaled_money


def solve_portfolio_replenishment(
    *,
    sku_inputs: tuple[SkuOptimizationInput, ...],
    constraint: PortfolioConstraint,
    config: StockPilotConfig,
) -> SolverRunResult:
    """Solve one shared constrained replenishment model with OR-Tools CP-SAT."""
    if not sku_inputs:
        raise OptimizationError("portfolio solver requires at least one SKU")
    source_policy = sku_inputs[0].source_policy
    source_forecast_model = sku_inputs[0].source_forecast_model
    if any(
        sku.source_policy != source_policy
        or sku.source_forecast_model != source_forecast_model
        for sku in sku_inputs
    ):
        raise OptimizationError("all SKU inputs in one solver run must share a source")

    model = cp_model.CpModel()
    variables: list[dict[str, Any]] = []
    budget_terms = []
    capacity_terms = []
    objective_terms = []
    for index, sku in enumerate(sku_inputs):
        if sku.case_pack_size <= 0 or sku.supplier_capacity_per_order <= 0:
            raise OptimizationError("case pack and supplier capacity must be positive")
        max_pack_count = sku.supplier_capacity_per_order // sku.case_pack_size
        minimum_pack_count = math.ceil(sku.minimum_order_quantity / sku.case_pack_size)
        pack_count = model.new_int_var(0, max_pack_count, f"pack_count_{index}")
        order_active = model.new_bool_var(f"order_active_{index}")
        target_shortfall = model.new_int_var(
            0,
            max(sku.target_gap, sku.supplier_capacity_per_order),
            f"target_shortfall_{index}",
        )
        target_excess = model.new_int_var(
            0,
            max(sku.target_gap, sku.supplier_capacity_per_order),
            f"target_excess_{index}",
        )
        order_quantity_expr = pack_count * sku.case_pack_size
        model.add(pack_count >= minimum_pack_count * order_active)
        model.add(pack_count <= max_pack_count * order_active)
        model.add(target_shortfall >= sku.target_gap - order_quantity_expr)
        model.add(target_shortfall >= 0)
        model.add(target_excess >= order_quantity_expr - sku.target_gap)
        model.add(target_excess >= 0)
        purchase_cost_scaled = scaled_money(
            sku.purchase_cost_per_unit,
            config.optimization.cost_scale,
        )
        budget_terms.append(order_quantity_expr * purchase_cost_scaled)
        capacity_terms.append(order_quantity_expr)
        objective_terms.extend(
            [
                target_shortfall
                * scale_cost(
                    sku.shortfall_penalty_coefficient,
                    config.optimization.cost_scale,
                ),
                target_excess
                * scale_cost(
                    sku.excess_penalty_coefficient,
                    config.optimization.cost_scale,
                ),
                order_active
                * scale_cost(
                    sku.fixed_order_cost_coefficient,
                    config.optimization.cost_scale,
                ),
                order_quantity_expr
                * scale_cost(
                    sku.purchase_value_objective_coefficient,
                    config.optimization.cost_scale,
                ),
            ]
        )
        variables.append(
            {
                "sku": sku,
                "pack_count": pack_count,
                "order_active": order_active,
                "target_shortfall": target_shortfall,
                "target_excess": target_excess,
                "order_quantity_expression": order_quantity_expr,
                "max_pack_count": max_pack_count,
            }
        )

    model.add(
        sum(budget_terms)
        <= scaled_money(constraint.review_budget, config.optimization.cost_scale)
    )
    model.add(sum(capacity_terms) <= int(constraint.effective_unit_capacity))
    model.minimize(sum(objective_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = (
        config.optimization.solver_time_limit_seconds
    )
    solver.parameters.num_search_workers = config.optimization.solver_workers
    solver.parameters.random_seed = config.random_seed
    status_code = solver.solve(model)
    solver_status = SOLVER_STATUS_NAMES.get(int(status_code), f"STATUS_{status_code}")
    if solver_status not in ACCEPTED_SOLVER_STATUSES:
        raise OptimizationError(f"portfolio optimization failed: {solver_status}")

    raw_decisions: list[tuple[SkuOptimizationInput, int, int, int, int, int]] = []
    budget_used = 0.0
    unit_capacity_used = 0
    supplier_capacity_constrained_units = 0
    for variable in variables:
        sku = variable["sku"]
        pack_count_value = int(solver.value(variable["pack_count"]))
        order_active_value = int(solver.value(variable["order_active"]))
        order_quantity = pack_count_value * int(sku.case_pack_size)
        shortfall = int(solver.value(variable["target_shortfall"]))
        excess = int(solver.value(variable["target_excess"]))
        budget_used += order_quantity * sku.purchase_cost_per_unit
        unit_capacity_used += order_quantity
        supplier_capacity_constrained_units += max(
            0,
            sku.unconstrained_order_quantity - sku.supplier_capacity_per_order,
        )
        raw_decisions.append(
            (
                sku,
                order_quantity,
                pack_count_value,
                order_active_value,
                shortfall,
                excess,
            )
        )

    budget_binding = _is_binding(budget_used, constraint.review_budget)
    capacity_binding = unit_capacity_used >= int(constraint.effective_unit_capacity)
    decisions = tuple(
        _decision_from_solution(
            sku=sku,
            optimized_order_quantity=order_quantity,
            pack_count=pack_count,
            order_active=order_active,
            target_shortfall=shortfall,
            target_excess=excess,
            solver_status=solver_status,
            budget_binding=budget_binding,
            capacity_binding=capacity_binding,
        )
        for (
            sku,
            order_quantity,
            pack_count,
            order_active,
            shortfall,
            excess,
        ) in raw_decisions
    )

    return SolverRunResult(
        constraint=constraint,
        source_policy=source_policy,
        source_forecast_model=source_forecast_model,
        solver_status=solver_status,
        objective_value=float(solver.objective_value) / config.optimization.cost_scale,
        best_objective_bound=float(solver.best_objective_bound)
        / config.optimization.cost_scale,
        solve_time_seconds=float(solver.wall_time),
        decisions=decisions,
        budget_used=float(budget_used),
        unit_capacity_used=int(unit_capacity_used),
        supplier_capacity_constrained_units=int(supplier_capacity_constrained_units),
        warning=(
            "Accepted FEASIBLE solver status; result is not proven optimal."
            if solver_status == "FEASIBLE"
            else None
        ),
    )


def _decision_from_solution(
    *,
    sku: SkuOptimizationInput,
    optimized_order_quantity: int,
    pack_count: int,
    order_active: int,
    target_shortfall: int,
    target_excess: int,
    solver_status: str,
    budget_binding: bool,
    capacity_binding: bool,
) -> SolverDecision:
    allocated_purchase_value = optimized_order_quantity * sku.purchase_cost_per_unit
    allocation_ratio = (
        optimized_order_quantity / sku.unconstrained_order_quantity
        if sku.unconstrained_order_quantity > 0
        else None
    )
    deferred_units = max(0, sku.unconstrained_order_quantity - optimized_order_quantity)
    reason_code = validate_reason_code(
        allocation_reason_code(
            target_gap=sku.target_gap,
            unconstrained_order_quantity=sku.unconstrained_order_quantity,
            optimized_order_quantity=optimized_order_quantity,
            minimum_order_quantity=sku.minimum_order_quantity,
            case_pack_size=sku.case_pack_size,
            supplier_capacity_per_order=sku.supplier_capacity_per_order,
            solver_status=solver_status,
            budget_binding=budget_binding,
            capacity_binding=capacity_binding,
        )
    )
    return SolverDecision(
        sku_input=sku,
        optimized_order_quantity=optimized_order_quantity,
        pack_count=pack_count,
        order_active=order_active,
        target_shortfall=target_shortfall,
        target_excess=target_excess,
        allocated_purchase_value=allocated_purchase_value,
        allocation_ratio=allocation_ratio,
        deferred_units=deferred_units,
        reason_code=reason_code,
        solver_status=solver_status,
    )


def _is_binding(used: float, limit: float) -> bool:
    return used >= limit - 1e-9
