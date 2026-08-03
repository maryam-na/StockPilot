"""Inventory simulation metrics and replication summaries."""

from __future__ import annotations

from typing import Any, cast

import pandas as pd

REPLICATION_METRIC_COLUMNS: tuple[str, ...] = (
    "total_demand",
    "fulfilled_demand",
    "lost_units",
    "fill_rate",
    "cycle_service_level",
    "stockout_days",
    "avg_on_hand",
    "max_on_hand",
    "ending_on_hand",
    "ending_units_on_order",
    "number_orders",
    "total_ordered_units",
    "avg_order_quantity",
    "inventory_turnover",
    "holding_cost",
    "stockout_cost",
    "ordering_cost",
    "total_operating_cost",
    "purchase_value",
    "supplier_capacity_constrained_units",
)

SUMMARY_GROUP_COLUMNS: tuple[str, ...] = (
    "unique_id",
    "cutoff",
    "validation_window",
    "policy",
    "forecast_model",
    "service_mode",
)


def inventory_metric_definitions() -> dict[str, str]:
    """Return metric definitions stored in inventory manifests."""
    return {
        "fill_rate": (
            "fulfilled_demand / total_demand; undefined when total demand is zero"
        ),
        "cycle_service_level": (
            "completed review cycles without any stockout / completed review cycles"
        ),
        "stockout_days": (
            "count of days with positive demand and insufficient on-hand inventory"
        ),
        "lost_units": "demand units not fulfilled in lost-sales mode",
        "avg_on_hand": "mean end-of-day on-hand inventory across simulated days",
        "inventory_turnover": (
            "fulfilled demand divided by average on-hand inventory; undefined "
            "when average inventory is zero"
        ),
        "holding_cost": "ending_on_hand * holding_cost_per_unit_day, summed by day",
        "stockout_cost": "lost_units * stockout_cost_per_unit, summed by day",
        "ordering_cost": (
            "fixed_order_cost charged only on days where final_order_quantity > 0"
        ),
        "total_operating_cost": (
            "holding_cost + stockout_cost + ordering_cost; purchase value is "
            "reported separately by default"
        ),
        "purchase_value": "final_order_quantity * purchase_cost_per_unit",
    }


def summarize_replication_metrics(replication_metrics: pd.DataFrame) -> pd.DataFrame:
    """Summarize replication-level metrics by series, cutoff, policy, and model."""
    if replication_metrics.empty:
        raise ValueError("replication metrics must not be empty")
    missing = set(SUMMARY_GROUP_COLUMNS) - set(replication_metrics.columns)
    if missing:
        raise ValueError(f"replication metrics missing grouping columns: {missing}")
    summary_records: list[dict[str, Any]] = []
    grouped = replication_metrics.groupby(list(SUMMARY_GROUP_COLUMNS), sort=True)
    for group_key, group in grouped:
        record: dict[str, Any] = {
            column: value
            for column, value in zip(
                SUMMARY_GROUP_COLUMNS,
                _normalize_group_key(group_key),
                strict=True,
            )
        }
        record["replication_count"] = int(group["replication"].nunique())
        record.update(_aggregate_component_ratios(group))
        for metric in REPLICATION_METRIC_COLUMNS:
            values = pd.to_numeric(group[metric], errors="coerce")
            stats = _metric_stats(values)
            record[f"{metric}_mean"] = stats["mean"]
            record[f"{metric}_median"] = stats["median"]
            record[f"{metric}_std"] = stats["std"]
            record[f"{metric}_p05"] = stats["p05"]
            record[f"{metric}_p95"] = stats["p95"]
        summary_records.append(record)
    return pd.DataFrame(summary_records).sort_values(
        ["unique_id", "cutoff", "policy", "forecast_model"],
        ignore_index=True,
    )


def _aggregate_component_ratios(group: pd.DataFrame) -> dict[str, Any]:
    total_demand = float(group["total_demand"].sum())
    fulfilled = float(group["fulfilled_demand"].sum())
    avg_on_hand_mean = float(group["avg_on_hand"].mean())
    completed_cycles = float(group["completed_replenishment_cycles"].sum())
    cycle_successes = float(
        (
            group["cycle_service_level"].fillna(0)
            * group["completed_replenishment_cycles"]
        ).sum()
    )
    return {
        "aggregate_fill_rate": (
            fulfilled / total_demand if total_demand > 0 else pd.NA
        ),
        "aggregate_cycle_service_level": (
            cycle_successes / completed_cycles if completed_cycles > 0 else pd.NA
        ),
        "aggregate_inventory_turnover": (
            fulfilled / (avg_on_hand_mean * len(group))
            if avg_on_hand_mean > 0
            else pd.NA
        ),
    }


def _normalize_group_key(group_key: object) -> tuple[object, ...]:
    if isinstance(group_key, tuple):
        return group_key
    return (group_key,)


def _nan_safe_float(value: object) -> float | None:
    if pd.isna(value):
        return None
    return float(cast(float, value))


def _metric_stats(values: pd.Series) -> dict[str, float | None]:
    defined = values.dropna()
    if defined.empty:
        return {"mean": None, "median": None, "std": None, "p05": None, "p95": None}
    return {
        "mean": _nan_safe_float(defined.mean()),
        "median": _nan_safe_float(defined.median()),
        "std": _nan_safe_float(defined.std()),
        "p05": _nan_safe_float(defined.quantile(0.05)),
        "p95": _nan_safe_float(defined.quantile(0.95)),
    }
