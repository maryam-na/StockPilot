"""Deterministic synthetic logistics scenario generation."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from stockpilot.config import StockPilotConfig
from stockpilot.inventory.ordering import round_up_to_multiple
from stockpilot.logistics.seeds import seeded_rng, stable_seed


def build_logistics_scenarios(
    observations: pd.DataFrame,
    forecasts: pd.DataFrame,
    config: StockPilotConfig,
) -> pd.DataFrame:
    """Build one synthetic logistics row per series and validation cutoff."""
    inventory_config = config.inventory_simulation
    observations = observations.copy()
    forecasts = forecasts.copy()
    observations["ds"] = pd.to_datetime(observations["ds"], errors="raise")
    forecasts["cutoff"] = pd.to_datetime(forecasts["cutoff"], errors="raise")
    cutoffs = [pd.Timestamp(value) for value in sorted(forecasts["cutoff"].unique())]
    unique_ids = sorted(forecasts["unique_id"].astype(str).unique())
    earliest_cutoff = min(cutoffs)
    records: list[dict[str, Any]] = []

    for unique_id in unique_ids:
        series_history = observations.loc[observations["unique_id"] == unique_id].copy()
        if series_history.empty:
            raise ValueError(f"observations missing series {unique_id}")
        static = _static_synthetic_attributes(
            series_history,
            earliest_cutoff,
            config,
        )
        for cutoff in cutoffs:
            cutoff_history = series_history.loc[series_history["ds"] <= cutoff]
            initial_state = _initial_state(
                cutoff_history,
                cutoff,
                static,
                config,
            )
            metadata = series_history.iloc[0]
            records.append(
                {
                    "unique_id": unique_id,
                    "cutoff": cutoff,
                    "validation_window": _validation_window_for_cutoff(
                        forecasts,
                        cutoff,
                    ),
                    "item_id": metadata["item_id"],
                    "dept_id": metadata["dept_id"],
                    "cat_id": metadata["cat_id"],
                    "store_id": metadata["store_id"],
                    "state_id": metadata["state_id"],
                    **static,
                    **initial_state,
                    "service_mode": inventory_config.service_mode,
                    "review_period_days": inventory_config.review_period_days,
                    "target_service_level": inventory_config.target_service_level,
                    "probabilistic_interval_level": (
                        inventory_config.probabilistic_interval_level
                    ),
                    "synthetic_data_label": "synthetic_logistics",
                    "scenario_version": "synthetic-logistics-v1",
                    "calculation_scope": (
                        "static fields use deterministic series seeds; initial "
                        "inventory uses demand at or before the cutoff only"
                    ),
                }
            )
    scenarios = pd.DataFrame(records).sort_values(
        ["unique_id", "cutoff"],
        ignore_index=True,
    )
    _validate_scenarios(scenarios)
    return scenarios


def build_lead_time_draws(
    scenarios: pd.DataFrame,
    config: StockPilotConfig,
) -> pd.DataFrame:
    """Generate policy-independent stochastic lead times for review events."""
    inventory_config = config.inventory_simulation
    review_day_indices = tuple(
        range(
            0,
            inventory_config.simulation_horizon_days,
            inventory_config.review_period_days,
        )
    )
    records: list[dict[str, Any]] = []
    for scenario in scenarios.to_dict(orient="records"):
        unique_id = str(scenario["unique_id"])
        cutoff = pd.Timestamp(scenario["cutoff"])
        validation_start = cutoff + pd.to_timedelta(1, unit="D")
        for replication in range(inventory_config.simulation_replications):
            for review_event_index, review_day_index in enumerate(review_day_indices):
                seed = stable_seed(
                    config.random_seed,
                    "lead_time",
                    unique_id,
                    cutoff.date().isoformat(),
                    replication,
                    review_event_index,
                )
                rng = seeded_rng(
                    config.random_seed,
                    "lead_time",
                    unique_id,
                    cutoff.date().isoformat(),
                    replication,
                    review_event_index,
                )
                mean = float(scenario["lead_time_mean_days"])
                std = float(scenario["lead_time_std_days"])
                draw = rng.gauss(mean, std) if std > 0 else mean
                lead_time_days = max(1, int(round(draw)))
                records.append(
                    {
                        "unique_id": unique_id,
                        "cutoff": cutoff,
                        "validation_window": int(scenario["validation_window"]),
                        "replication": replication,
                        "review_event_index": review_event_index,
                        "review_day_index": review_day_index,
                        "review_date": validation_start
                        + pd.to_timedelta(int(review_day_index), unit="D"),
                        "lead_time_days": lead_time_days,
                        "lead_time_seed": seed,
                        "common_random_numbers": (
                            inventory_config.common_random_numbers
                        ),
                    }
                )
    return pd.DataFrame(records).sort_values(
        ["unique_id", "cutoff", "replication", "review_event_index"],
        ignore_index=True,
    )


def _static_synthetic_attributes(
    series_history: pd.DataFrame,
    earliest_cutoff: pd.Timestamp,
    config: StockPilotConfig,
) -> dict[str, Any]:
    inventory_config = config.inventory_simulation
    unique_id = str(series_history["unique_id"].iloc[0])
    rng = seeded_rng(config.random_seed, "synthetic_logistics_static", unique_id)
    lead_time_mean = rng.uniform(
        inventory_config.lead_time_mean_days_min,
        inventory_config.lead_time_mean_days_max,
    )
    lead_time_std = rng.uniform(
        inventory_config.lead_time_std_days_min,
        inventory_config.lead_time_std_days_max,
    )
    holding_cost = rng.uniform(
        inventory_config.holding_cost_per_unit_day_min,
        inventory_config.holding_cost_per_unit_day_max,
    )
    stockout_cost = rng.uniform(
        inventory_config.stockout_cost_per_unit_min,
        inventory_config.stockout_cost_per_unit_max,
    )
    fixed_order_cost = rng.uniform(
        inventory_config.fixed_order_cost_min,
        inventory_config.fixed_order_cost_max,
    )
    purchase_cost_multiplier = rng.uniform(
        inventory_config.purchase_cost_multiplier_min,
        inventory_config.purchase_cost_multiplier_max,
    )
    case_pack_size = rng.choice(inventory_config.case_pack_size_choices)
    moq_multiplier = rng.choice(
        inventory_config.minimum_order_quantity_multiplier_choices
    )
    minimum_order_quantity = int(case_pack_size * moq_multiplier)
    history = series_history.loc[series_history["ds"] <= earliest_cutoff]
    trailing = history.tail(inventory_config.historical_lookback_days)
    trailing_mean = float(trailing["y"].mean()) if not trailing.empty else 0.0
    protection_period = lead_time_mean + inventory_config.review_period_days
    capacity_multiplier = rng.uniform(
        inventory_config.supplier_capacity_multiplier_min,
        inventory_config.supplier_capacity_multiplier_max,
    )
    capacity_base = max(
        minimum_order_quantity,
        case_pack_size,
        int(math.ceil(trailing_mean * protection_period * capacity_multiplier)),
    )
    supplier_capacity = round_up_to_multiple(capacity_base, case_pack_size)
    purchase_price_base = _origin_safe_purchase_price(series_history, earliest_cutoff)
    purchase_cost = max(0.01, purchase_price_base * purchase_cost_multiplier)
    return {
        "lead_time_mean_days": float(lead_time_mean),
        "lead_time_std_days": float(lead_time_std),
        "holding_cost_per_unit_day": float(holding_cost),
        "stockout_cost_per_unit": float(stockout_cost),
        "fixed_order_cost": float(fixed_order_cost),
        "purchase_cost_per_unit": float(purchase_cost),
        "purchase_cost_multiplier": float(purchase_cost_multiplier),
        "minimum_order_quantity": int(minimum_order_quantity),
        "case_pack_size": int(case_pack_size),
        "supplier_capacity_per_order": int(supplier_capacity),
        "static_synthetic_seed": stable_seed(
            config.random_seed,
            "synthetic_logistics_static",
            unique_id,
        ),
        "static_purchase_price_source": "last_non_null_price_at_or_before_first_cutoff",
    }


def _initial_state(
    history: pd.DataFrame,
    cutoff: pd.Timestamp,
    static: dict[str, Any],
    config: StockPilotConfig,
) -> dict[str, Any]:
    inventory_config = config.inventory_simulation
    unique_id = str(history["unique_id"].iloc[0])
    trailing = history.tail(inventory_config.historical_lookback_days)
    trailing_mean = float(trailing["y"].mean()) if not trailing.empty else 0.0
    trailing_std = float(trailing["y"].std(ddof=0)) if len(trailing) > 1 else 0.0
    protection_period = (
        float(static["lead_time_mean_days"]) + inventory_config.review_period_days
    )
    initial_on_hand = round_up_to_multiple(
        int(math.ceil(trailing_mean * protection_period)),
        int(static["case_pack_size"]),
    )
    rng = seeded_rng(
        config.random_seed,
        "initial_inventory",
        unique_id,
        cutoff.date().isoformat(),
    )
    initial_units_on_order = 0
    if rng.random() < 0.15:
        initial_units_on_order = int(static["case_pack_size"]) * rng.choice((1, 2))
    return {
        "initial_on_hand": int(initial_on_hand),
        "initial_units_on_order": int(initial_units_on_order),
        "initial_backorders": 0,
        "historical_lookback_days": inventory_config.historical_lookback_days,
        "trailing_mean_demand": trailing_mean,
        "trailing_std_demand": trailing_std,
        "protection_period_days": protection_period,
        "initial_on_hand_formula": (
            "ceil(trailing_mean_demand * "
            "(lead_time_mean_days + review_period_days)), rounded up to case pack"
        ),
        "initial_units_on_order_formula": (
            "stable deterministic low-probability open-order scenario; mostly zero"
        ),
        "initial_state_seed": stable_seed(
            config.random_seed,
            "initial_inventory",
            unique_id,
            cutoff.date().isoformat(),
        ),
        "initial_state_history_end": cutoff.date().isoformat(),
    }


def _origin_safe_purchase_price(
    series_history: pd.DataFrame,
    earliest_cutoff: pd.Timestamp,
) -> float:
    historical_prices = series_history.loc[
        (series_history["ds"] <= earliest_cutoff)
        & series_history["sell_price"].notna(),
        "sell_price",
    ]
    if historical_prices.empty:
        return 1.0
    return float(historical_prices.iloc[-1])


def _validation_window_for_cutoff(forecasts: pd.DataFrame, cutoff: pd.Timestamp) -> int:
    rows = forecasts.loc[forecasts["cutoff"] == cutoff, "validation_window"]
    if rows.empty:
        raise ValueError(f"forecast artifact missing cutoff {cutoff.date()}")
    return int(rows.iloc[0])


def _validate_scenarios(scenarios: pd.DataFrame) -> None:
    integer_columns = [
        "initial_on_hand",
        "initial_units_on_order",
        "initial_backorders",
        "minimum_order_quantity",
        "case_pack_size",
        "supplier_capacity_per_order",
    ]
    for column in integer_columns:
        if (scenarios[column].astype(float) < 0).any():
            raise ValueError(f"{column} must be nonnegative")
        if not (scenarios[column].astype(float) % 1 == 0).all():
            raise ValueError(f"{column} must be integer-valued")
    if (scenarios["initial_backorders"] != 0).any():
        raise ValueError("lost-sales scenarios must have zero initial backorders")
    if (scenarios["case_pack_size"] <= 0).any():
        raise ValueError("case pack size must be positive")
    if (scenarios["minimum_order_quantity"] <= 0).any():
        raise ValueError("minimum order quantity must be positive")
    if (scenarios["supplier_capacity_per_order"] <= 0).any():
        raise ValueError("supplier capacity must be positive")
