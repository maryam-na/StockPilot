"""Reason-code helpers for constrained optimization decisions."""

from __future__ import annotations

from stockpilot.optimization.models import REASON_CODES


def allocation_reason_code(
    *,
    target_gap: int,
    unconstrained_order_quantity: int,
    optimized_order_quantity: int,
    minimum_order_quantity: int,
    case_pack_size: int,
    supplier_capacity_per_order: int,
    solver_status: str,
    budget_binding: bool,
    capacity_binding: bool,
) -> str:
    """Assign a concise reason code from solver outcomes and utilization."""
    if solver_status == "FEASIBLE":
        return "solver_feasible_not_optimal"
    if target_gap <= 0 or unconstrained_order_quantity <= 0:
        return "no_replenishment_need"
    if optimized_order_quantity <= 0 and target_gap < minimum_order_quantity:
        return "below_moq_not_selected"
    if optimized_order_quantity <= 0:
        return "deferred_due_to_low_relative_priority"
    if optimized_order_quantity < unconstrained_order_quantity:
        if optimized_order_quantity >= supplier_capacity_per_order:
            return "partially_allocated_supplier_capacity"
        if budget_binding:
            return "partially_allocated_budget_binding"
        if capacity_binding:
            return "partially_allocated_capacity_binding"
        return "deferred_due_to_low_relative_priority"
    if optimized_order_quantity % case_pack_size == 0 and target_gap % case_pack_size:
        return "rounded_to_case_pack"
    return "fully_allocated"


def validate_reason_code(reason_code: str) -> str:
    """Fail clearly for unsupported reason codes."""
    if reason_code not in REASON_CODES:
        raise ValueError(f"unsupported optimization reason code: {reason_code}")
    return reason_code
