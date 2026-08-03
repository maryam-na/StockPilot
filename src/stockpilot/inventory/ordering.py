"""Order quantity rounding and replenishment constraint diagnostics."""

from __future__ import annotations

import math
from typing import Any


def round_up_to_multiple(value: int, multiple: int) -> int:
    """Round a nonnegative integer up to a positive integer multiple."""
    if multiple <= 0:
        raise ValueError("multiple must be positive")
    if value <= 0:
        return 0
    return int(math.ceil(value / multiple) * multiple)


def order_quantity_diagnostics(
    unconstrained_order_quantity: float,
    *,
    minimum_order_quantity: int,
    case_pack_size: int,
    supplier_capacity_per_order: int,
) -> dict[str, Any]:
    """Apply lower bound, MOQ, case-pack, and supplier-capacity constraints."""
    if minimum_order_quantity <= 0:
        raise ValueError("minimum_order_quantity must be positive")
    if case_pack_size <= 0:
        raise ValueError("case_pack_size must be positive")
    if supplier_capacity_per_order <= 0:
        raise ValueError("supplier_capacity_per_order must be positive")

    nonnegative_order_quantity = max(0, int(math.ceil(unconstrained_order_quantity)))
    if nonnegative_order_quantity == 0:
        moq_adjusted = 0
    else:
        moq_adjusted = max(nonnegative_order_quantity, minimum_order_quantity)
    case_pack_adjusted = round_up_to_multiple(moq_adjusted, case_pack_size)
    final_order_quantity = min(case_pack_adjusted, supplier_capacity_per_order)
    capacity_constrained_units = max(0, case_pack_adjusted - final_order_quantity)
    return {
        "unconstrained_order_quantity": float(unconstrained_order_quantity),
        "nonnegative_order_quantity": int(nonnegative_order_quantity),
        "moq_adjusted_order_quantity": int(moq_adjusted),
        "case_pack_adjusted_order_quantity": int(case_pack_adjusted),
        "final_order_quantity": int(final_order_quantity),
        "capacity_constrained_units": int(capacity_constrained_units),
    }
