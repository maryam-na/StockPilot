"""Replenishment policy calculations for inventory simulation."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any

import pandas as pd

from stockpilot.config import StockPilotConfig
from stockpilot.inventory.models import HISTORICAL_BENCHMARK_MODEL


class PolicyInputError(ValueError):
    """Raised when policy decisions cannot be computed from available artifacts."""


def calculate_order_up_to_level(
    *,
    policy: str,
    forecast_model: str,
    review_date: pd.Timestamp,
    scenario: dict[str, Any],
    forecasts: pd.DataFrame | None,
    config: StockPilotConfig,
) -> dict[str, Any]:
    """Calculate a policy's order-up-to level without using validation actuals."""
    if policy == "historical_average":
        return _historical_average_order_up_to(scenario, config)
    if forecast_model == HISTORICAL_BENCHMARK_MODEL:
        raise PolicyInputError("forecast-driven policies require a forecast model")
    if forecasts is None or forecasts.empty:
        raise PolicyInputError(
            f"forecast rows are missing for {policy}/{forecast_model}"
        )
    if policy == "point_forecast":
        return _point_forecast_order_up_to(
            review_date=review_date,
            forecasts=forecasts,
            scenario=scenario,
            value_column="prediction",
            policy_description="sum of available point forecasts",
        )
    if policy == "probabilistic_forecast":
        label = _interval_label(
            config.inventory_simulation.probabilistic_interval_level
        )
        upper_column = f"upper_{label}"
        if upper_column not in forecasts.columns:
            raise PolicyInputError(f"forecast rows missing {upper_column}")
        return _point_forecast_order_up_to(
            review_date=review_date,
            forecasts=forecasts,
            scenario=scenario,
            value_column=upper_column,
            policy_description=(
                f"sum of marginal {label}% upper prediction interval bounds"
            ),
        )
    raise PolicyInputError(f"unsupported inventory policy: {policy}")


def _historical_average_order_up_to(
    scenario: dict[str, Any],
    config: StockPilotConfig,
) -> dict[str, Any]:
    protection_period_days = _protection_period_days(scenario, config)
    trailing_mean = float(scenario["trailing_mean_demand"])
    trailing_std = float(scenario["trailing_std_demand"])
    z_value = NormalDist().inv_cdf(config.inventory_simulation.target_service_level)
    expected_demand = trailing_mean * protection_period_days
    safety_stock = z_value * trailing_std * math.sqrt(protection_period_days)
    order_up_to = max(0.0, expected_demand + safety_stock)
    return {
        "order_up_to_level": float(order_up_to),
        "expected_protection_period_demand": float(expected_demand),
        "safety_stock_units": float(max(0.0, safety_stock)),
        "requested_protection_days": int(math.ceil(protection_period_days)),
        "available_protection_days": int(math.ceil(protection_period_days)),
        "forecast_truncated": False,
        "forecast_missing_days": 0,
        "lead_time_demand_method": (
            "historical trailing mean plus Normal safety stock from pre-cutoff "
            "history only"
        ),
        "prediction_interval_joint_calibration_warning": None,
    }


def _point_forecast_order_up_to(
    *,
    review_date: pd.Timestamp,
    forecasts: pd.DataFrame,
    scenario: dict[str, Any],
    value_column: str,
    policy_description: str,
) -> dict[str, Any]:
    protection_days = int(math.ceil(float(scenario["protection_period_days"])))
    horizon_end = review_date + pd.to_timedelta(protection_days - 1, unit="D")
    available = forecasts.loc[
        (forecasts["ds"] >= review_date) & (forecasts["ds"] <= horizon_end)
    ].sort_values("ds")
    if available.empty:
        raise PolicyInputError(
            "no forecast rows available inside the requested protection period"
        )
    available_days = int(available["ds"].nunique())
    missing_days = max(0, protection_days - available_days)
    order_up_to = float(pd.to_numeric(available[value_column], errors="raise").sum())
    warning = None
    if value_column.startswith("upper_"):
        warning = (
            "Summing marginal daily upper prediction interval bounds is a "
            "conservative approximation, not a calibrated joint lead-time-demand "
            "quantile and not a 95% cycle-service guarantee."
        )
    return {
        "order_up_to_level": max(0.0, order_up_to),
        "expected_protection_period_demand": max(0.0, order_up_to),
        "safety_stock_units": 0.0,
        "requested_protection_days": protection_days,
        "available_protection_days": available_days,
        "forecast_truncated": missing_days > 0,
        "forecast_missing_days": missing_days,
        "lead_time_demand_method": policy_description,
        "prediction_interval_joint_calibration_warning": warning,
    }


def _protection_period_days(
    scenario: dict[str, Any],
    config: StockPilotConfig,
) -> float:
    return float(scenario["lead_time_mean_days"]) + float(
        config.inventory_simulation.review_period_days
    )


def _interval_label(level: float) -> str:
    return str(int(round(level * 100)))
