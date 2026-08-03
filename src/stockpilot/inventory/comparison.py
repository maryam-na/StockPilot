"""Inventory policy comparison helpers."""

from __future__ import annotations

from typing import Any, cast

import pandas as pd

from stockpilot.inventory.models import HISTORICAL_BENCHMARK_MODEL


def build_inventory_comparison(summary: pd.DataFrame) -> dict[str, Any]:
    """Compare policy/model summaries against the historical benchmark."""
    if summary.empty:
        raise ValueError("inventory summary must not be empty")
    benchmark = summary.loc[
        (summary["policy"] == "historical_average")
        & (summary["forecast_model"] == HISTORICAL_BENCHMARK_MODEL)
    ].copy()
    if benchmark.empty:
        raise ValueError("historical benchmark summary rows are missing")
    comparison_rows = _comparison_rows(summary, benchmark)
    portfolio = _portfolio_summary(comparison_rows)
    return {
        "comparison_scope": (
            "Synthetic lost-sales validation simulation on M5 demo validation "
            "windows; not final holdout and not measured business impact."
        ),
        "benchmark_policy": "historical_average",
        "benchmark_forecast_model": HISTORICAL_BENCHMARK_MODEL,
        "policy_model_summary": portfolio,
        "lowest_mean_operating_cost_combo": _best_combo(
            portfolio,
            "total_operating_cost_mean",
            minimize=True,
        ),
        "highest_mean_fill_rate_combo": _best_combo(
            portfolio,
            "fill_rate_mean",
            minimize=False,
        ),
        "comparison_rows": comparison_rows.to_dict(orient="records"),
        "warnings": [
            "Synthetic logistics costs are scenario values, not merchant costs.",
            "Comparisons use historical validation windows only.",
            "Purchase value is reported separately from primary operating cost.",
        ],
    }


def _comparison_rows(summary: pd.DataFrame, benchmark: pd.DataFrame) -> pd.DataFrame:
    key_columns = ["unique_id", "cutoff", "validation_window"]
    benchmark_columns = key_columns + [
        "fill_rate_mean",
        "lost_units_mean",
        "avg_on_hand_mean",
        "total_operating_cost_mean",
        "stockout_cost_mean",
        "holding_cost_mean",
    ]
    merged = summary.merge(
        benchmark[benchmark_columns],
        on=key_columns,
        suffixes=("", "_benchmark"),
        how="left",
    )
    for metric in (
        "fill_rate_mean",
        "lost_units_mean",
        "avg_on_hand_mean",
        "total_operating_cost_mean",
        "stockout_cost_mean",
        "holding_cost_mean",
    ):
        merged[f"{metric}_delta_vs_historical"] = (
            merged[metric] - merged[f"{metric}_benchmark"]
        )
    return merged.sort_values(
        ["unique_id", "cutoff", "policy", "forecast_model"],
        ignore_index=True,
    )


def _portfolio_summary(comparison_rows: pd.DataFrame) -> list[dict[str, Any]]:
    grouped = comparison_rows.groupby(["policy", "forecast_model"], sort=True)
    records: list[dict[str, Any]] = []
    columns = [
        "fill_rate_mean",
        "lost_units_mean",
        "avg_on_hand_mean",
        "total_operating_cost_mean",
        "stockout_cost_mean",
        "holding_cost_mean",
        "fill_rate_mean_delta_vs_historical",
        "lost_units_mean_delta_vs_historical",
        "avg_on_hand_mean_delta_vs_historical",
        "total_operating_cost_mean_delta_vs_historical",
        "stockout_cost_mean_delta_vs_historical",
        "holding_cost_mean_delta_vs_historical",
    ]
    for (policy, forecast_model), group in grouped:
        record: dict[str, Any] = {
            "policy": str(policy),
            "forecast_model": str(forecast_model),
            "series_cutoff_count": int(len(group)),
        }
        for column in columns:
            record[column] = _safe_float(
                pd.to_numeric(group[column], errors="coerce").mean()
            )
        records.append(record)
    return records


def _best_combo(
    records: list[dict[str, Any]],
    metric: str,
    *,
    minimize: bool,
) -> dict[str, Any] | None:
    defined = [
        record for record in records if isinstance(record.get(metric), int | float)
    ]
    if not defined:
        return None
    return sorted(
        defined,
        key=lambda record: (
            float(record[metric]) if minimize else -float(record[metric]),
            str(record["policy"]),
            str(record["forecast_model"]),
        ),
    )[0]


def _safe_float(value: object) -> float | None:
    if pd.isna(value):
        return None
    return float(cast(float, value))
