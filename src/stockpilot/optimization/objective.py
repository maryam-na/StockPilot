"""Objective scaling and priority helpers for portfolio optimization."""

from __future__ import annotations

import math

import pandas as pd

from stockpilot.config import StockPilotConfig
from stockpilot.optimization.models import OptimizationError

MAX_CP_SAT_COEFFICIENT = 10**12


def scale_cost(value: float, cost_scale: int) -> int:
    """Convert a monetary objective coefficient to a CP-SAT integer."""
    if cost_scale <= 0:
        raise OptimizationError("cost_scale must be positive")
    if not math.isfinite(value):
        raise OptimizationError(f"nonfinite objective coefficient: {value}")
    scaled = int(round(value * cost_scale))
    if abs(scaled) > MAX_CP_SAT_COEFFICIENT:
        raise OptimizationError(f"scaled objective coefficient overflows: {scaled}")
    return scaled


def scaled_money(value: float, cost_scale: int) -> int:
    """Convert a monetary constraint amount to a CP-SAT integer."""
    return max(0, scale_cost(value, cost_scale))


def expected_days_until_stockout(
    *,
    on_hand: int,
    forecasts: pd.DataFrame | None,
    review_date: pd.Timestamp,
    value_column: str,
) -> tuple[float | None, bool]:
    """Estimate days until stockout from forecast-derived demand only."""
    if forecasts is None or forecasts.empty or value_column not in forecasts.columns:
        return None, True
    future = forecasts.loc[forecasts["ds"] >= review_date].sort_values("ds")
    if future.empty:
        return None, True
    cumulative = 0.0
    for offset, row in enumerate(future.to_dict(orient="records"), start=1):
        demand = max(0.0, float(row[value_column]))
        cumulative += demand
        if cumulative > on_hand:
            return float(offset), False
    return float(len(future) + 1), False


def urgency_multiplier(
    *,
    expected_days: float | None,
    review_period_days: int,
    enabled: bool,
) -> tuple[float, bool]:
    """Return a bounded forecast-derived urgency multiplier."""
    if not enabled:
        return 1.0, False
    if expected_days is None or not math.isfinite(expected_days):
        return 1.0, True
    if review_period_days <= 0:
        raise OptimizationError("review_period_days must be positive")
    urgency = 1.0 + max(0.0, review_period_days - expected_days) / review_period_days
    return min(2.0, max(1.0, urgency)), False


def shortfall_penalty(
    *,
    stockout_cost_per_unit: float,
    urgency: float,
) -> float:
    """Unscaled target-shortfall objective coefficient."""
    coefficient = stockout_cost_per_unit * urgency
    _validate_nonnegative_finite(coefficient, "shortfall penalty")
    return coefficient


def excess_penalty(
    *,
    holding_cost_per_unit_day: float,
    protection_period_days: float,
    enabled: bool,
) -> float:
    """Unscaled target-excess objective coefficient."""
    if not enabled:
        return 0.0
    coefficient = holding_cost_per_unit_day * protection_period_days
    _validate_nonnegative_finite(coefficient, "excess penalty")
    return coefficient


def fixed_order_penalty(fixed_order_cost: float) -> float:
    """Unscaled fixed-order objective coefficient."""
    _validate_nonnegative_finite(fixed_order_cost, "fixed ordering cost")
    return fixed_order_cost


def purchase_value_penalty(
    *,
    purchase_cost_per_unit: float,
    config: StockPilotConfig,
) -> float:
    """Unscaled optional purchase-value objective coefficient."""
    coefficient = (
        purchase_cost_per_unit * config.optimization.purchase_value_objective_weight
    )
    _validate_nonnegative_finite(coefficient, "purchase objective coefficient")
    return coefficient


def _validate_nonnegative_finite(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0:
        raise OptimizationError(f"{name} must be finite and nonnegative")
