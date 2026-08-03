"""Synthetic shared-constraint construction for portfolio optimization."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from stockpilot.config import StockPilotConfig
from stockpilot.optimization.models import PortfolioConstraint

UNIT_CAPACITY_SIMPLIFICATION = (
    "Effective unit capacity is min(receiving capacity, warehouse capacity minus "
    "current on-hand and units on order). It is a conservative unit-count "
    "approximation, not a volume, location, dimension, or arrival-date-specific "
    "warehouse model."
)


def build_portfolio_constraint(
    *,
    store_id: str,
    cutoff: pd.Timestamp,
    validation_window: int,
    replication: int,
    review_event_index: int,
    review_date: pd.Timestamp,
    constraint_scenario: str,
    reference_proposals: tuple[dict[str, Any], ...],
    current_total_on_hand: int,
    current_total_units_on_order: int,
    config: StockPilotConfig,
) -> PortfolioConstraint:
    """Build one shared synthetic budget and capacity row."""
    scenario_config = config.optimization.constraint_scenarios[constraint_scenario]
    reference_purchase_value = float(
        sum(
            int(proposal["unconstrained_order_quantity"])
            * float(proposal["purchase_cost_per_unit"])
            for proposal in reference_proposals
        )
    )
    reference_order_units = int(
        sum(
            int(proposal["unconstrained_order_quantity"])
            for proposal in reference_proposals
        )
    )
    review_budget = max(
        float(config.optimization.minimum_review_budget),
        reference_purchase_value * float(scenario_config.review_budget_ratio),
    )
    receiving_capacity = max(
        int(config.optimization.minimum_receiving_capacity_units),
        int(
            math.ceil(
                reference_order_units * float(scenario_config.receiving_capacity_ratio)
            )
        ),
    )
    warehouse_capacity_units = int(
        config.synthetic_logistics.synthetic_warehouse_capacity_units
    )
    available_storage_capacity = max(
        0,
        warehouse_capacity_units
        - int(current_total_on_hand)
        - int(current_total_units_on_order),
    )
    effective_unit_capacity = min(receiving_capacity, available_storage_capacity)
    return PortfolioConstraint(
        store_id=store_id,
        cutoff=pd.Timestamp(cutoff),
        validation_window=int(validation_window),
        replication=int(replication),
        review_event_index=int(review_event_index),
        review_date=pd.Timestamp(review_date),
        constraint_scenario=constraint_scenario,
        reference_purchase_value=reference_purchase_value,
        reference_order_units=reference_order_units,
        review_budget=float(review_budget),
        receiving_capacity=int(receiving_capacity),
        warehouse_capacity_units=warehouse_capacity_units,
        current_total_on_hand=int(current_total_on_hand),
        current_total_units_on_order=int(current_total_units_on_order),
        available_storage_capacity=int(available_storage_capacity),
        effective_unit_capacity=int(effective_unit_capacity),
        review_budget_ratio=float(scenario_config.review_budget_ratio),
        receiving_capacity_ratio=float(scenario_config.receiving_capacity_ratio),
        synthetic_data_label="synthetic_portfolio_constraint",
        unit_capacity_simplification=UNIT_CAPACITY_SIMPLIFICATION,
    )
