"""Metrics and comparisons for constrained optimization outputs."""

from __future__ import annotations

from typing import Any, cast

import pandas as pd

from stockpilot.inventory.metrics import summarize_replication_metrics


def summarize_optimized_replication_metrics(
    replication_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize optimized replication metrics with constraint scenarios."""
    if replication_metrics.empty:
        raise ValueError("optimized replication metrics must not be empty")
    records: list[pd.DataFrame] = []
    group_columns = ["constraint_scenario"]
    for _, group in replication_metrics.groupby(group_columns, sort=True):
        summary_input = group.drop(
            columns=[
                column
                for column in ("policy", "forecast_model")
                if column in group.columns
            ]
        ).rename(
            columns={
                "source_policy": "policy",
                "source_forecast_model": "forecast_model",
            }
        )
        summary = summarize_replication_metrics(
            summary_input,
        )
        summary = summary.rename(
            columns={
                "policy": "source_policy",
                "forecast_model": "source_forecast_model",
            }
        )
        summary["constraint_scenario"] = str(group["constraint_scenario"].iloc[0])
        records.append(summary)
    result = pd.concat(records, ignore_index=True)
    sort_columns = [
        "unique_id",
        "cutoff",
        "source_policy",
        "source_forecast_model",
        "constraint_scenario",
    ]
    return result.sort_values(sort_columns, ignore_index=True)


def build_optimization_comparison(
    *,
    optimized_replication_metrics: pd.DataFrame,
    run_summary: pd.DataFrame,
    decisions: pd.DataFrame,
) -> dict[str, Any]:
    """Build JSON-safe constrained-versus-source policy comparison."""
    scenario_source = aggregate_scenario_source_metrics(optimized_replication_metrics)
    deferred = (
        decisions.groupby(
            ["source_policy", "source_forecast_model", "constraint_scenario"],
            sort=True,
        )["deferred_units"]
        .sum()
        .reset_index(name="total_deferred_units")
    )
    scenario_source = scenario_source.merge(
        deferred,
        on=["source_policy", "source_forecast_model", "constraint_scenario"],
        how="left",
        validate="one_to_one",
    )
    scenario_source["total_deferred_units"] = (
        scenario_source["total_deferred_units"].fillna(0.0).astype(float)
    )
    pareto = constrained_pareto_frontier(scenario_source)
    nonbinding = run_summary.loc[
        run_summary["constraint_scenario"] == "nonbinding"
    ].copy()
    nonbinding_exact_match_rate = float(
        nonbinding["nonbinding_exact_match_rate"].mean()
    )
    nonbinding_abs_difference = (
        float(nonbinding["total_absolute_order_quantity_difference"].sum())
        if "total_absolute_order_quantity_difference" in nonbinding.columns
        else 0.0
    )
    warnings = [
        "Constraints, costs, lead times, and inventory states are synthetic.",
        (
            "The optimizer minimizes a forecast-derived target-shortfall "
            "proxy; realized validation outcomes are retrospective."
        ),
        (
            "Results are demo-subset validation scenarios, not real merchant "
            "recommendations or measured business impact."
        ),
    ]
    if nonbinding_exact_match_rate < 0.95:
        warnings.append(
            "Nonbinding scenario changed a material share of SKU recommendations. "
            "Differences can arise from fixed ordering cost, target-excess "
            "penalties, MOQ/case-pack/supplier rules, and the effective "
            "warehouse-capacity approximation; nonbinding is a diagnostic, not "
            "a guaranteed identity transform."
        )
    return {
        "analysis_scope": "Synthetic constrained optimization validation scenarios.",
        "scenario_source_metrics": _records(scenario_source),
        "pareto_efficient_combinations": _records(
            pareto.loc[pareto["is_pareto_efficient"]]
        ),
        "solver_status_counts": run_summary["solver_status"].value_counts().to_dict(),
        "budget_binding_frequency": float(run_summary["budget_binding"].mean()),
        "capacity_binding_frequency": float(run_summary["capacity_binding"].mean()),
        "allocation_rate_by_scenario": (
            run_summary.groupby("constraint_scenario")["allocation_rate"]
            .mean()
            .to_dict()
        ),
        "nonbinding_exact_match_rate": nonbinding_exact_match_rate,
        "nonbinding_total_absolute_order_quantity_difference": (
            nonbinding_abs_difference
        ),
        "total_deferred_units": float(decisions["deferred_units"].sum()),
        "warnings": warnings,
    }


def aggregate_scenario_source_metrics(
    replication_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate optimized outcomes by source policy/model and scenario."""
    grouped = replication_metrics.groupby(
        ["source_policy", "source_forecast_model", "constraint_scenario"],
        sort=True,
    )
    records: list[dict[str, Any]] = []
    for group_key, group in grouped:
        source_policy, source_model, scenario = group_key
        total_demand = float(group["total_demand"].sum())
        fulfilled = float(group["fulfilled_demand"].sum())
        records.append(
            {
                "source_policy": source_policy,
                "source_forecast_model": source_model,
                "constraint_scenario": scenario,
                "replication_count": int(len(group)),
                "micro_total_demand": total_demand,
                "micro_total_fulfilled_demand": fulfilled,
                "micro_fill_rate": fulfilled / total_demand
                if total_demand > 0
                else pd.NA,
                "macro_fill_rate": float(group["fill_rate"].mean()),
                "lost_units": float(group["lost_units"].sum()),
                "cycle_service_level": float(group["cycle_service_level"].mean()),
                "avg_on_hand": float(group["avg_on_hand"].mean()),
                "holding_cost": float(group["holding_cost"].sum()),
                "stockout_cost": float(group["stockout_cost"].sum()),
                "ordering_cost": float(group["ordering_cost"].sum()),
                "total_operating_cost": float(group["total_operating_cost"].sum()),
                "purchase_value": float(group["purchase_value"].sum()),
                "number_orders": float(group["number_orders"].sum()),
                "total_ordered_units": float(group["total_ordered_units"].sum()),
            }
        )
    return pd.DataFrame(records).sort_values(
        ["constraint_scenario", "source_policy", "source_forecast_model"],
        ignore_index=True,
    )


def constrained_pareto_frontier(metrics: pd.DataFrame) -> pd.DataFrame:
    """Mark dominated constrained combinations for requested frontiers."""
    frontier_specs = [
        (
            "micro_fill_rate_vs_total_operating_cost",
            "total_operating_cost",
            "micro_fill_rate",
            True,
            False,
        ),
        (
            "micro_fill_rate_vs_purchase_value",
            "purchase_value",
            "micro_fill_rate",
            True,
            False,
        ),
        (
            "lost_units_vs_total_operating_cost",
            "total_operating_cost",
            "lost_units",
            True,
            True,
        ),
        (
            "deferred_units_vs_operating_cost",
            "total_operating_cost",
            "total_deferred_units",
            True,
            True,
        ),
    ]
    metrics = metrics.copy()
    if "total_deferred_units" not in metrics.columns:
        metrics["total_deferred_units"] = 0.0
    records: list[dict[str, Any]] = []
    for name, x_metric, y_metric, x_minimize, y_minimize in frontier_specs:
        candidates = metrics.dropna(subset=[x_metric, y_metric])
        for _, row in candidates.iterrows():
            dominator = _dominator(
                row=row,
                candidates=candidates,
                x_metric=x_metric,
                y_metric=y_metric,
                x_minimize=x_minimize,
                y_minimize=y_minimize,
            )
            records.append(
                {
                    "frontier_name": name,
                    "source_policy": row["source_policy"],
                    "source_forecast_model": row["source_forecast_model"],
                    "constraint_scenario": row["constraint_scenario"],
                    "x_metric_name": x_metric,
                    "x_metric_value": float(row[x_metric]),
                    "x_objective": "minimize" if x_minimize else "maximize",
                    "y_metric_name": y_metric,
                    "y_metric_value": float(row[y_metric]),
                    "y_objective": "minimize" if y_minimize else "maximize",
                    "is_pareto_efficient": dominator is None,
                    "dominated_by_source_policy": None
                    if dominator is None
                    else str(dominator["source_policy"]),
                    "dominated_by_source_forecast_model": None
                    if dominator is None
                    else str(dominator["source_forecast_model"]),
                    "dominated_by_constraint_scenario": None
                    if dominator is None
                    else str(dominator["constraint_scenario"]),
                }
            )
    return pd.DataFrame(records).sort_values(
        ["frontier_name", "is_pareto_efficient", "constraint_scenario"],
        ascending=[True, False, True],
        ignore_index=True,
    )


def _dominator(
    *,
    row: pd.Series,
    candidates: pd.DataFrame,
    x_metric: str,
    y_metric: str,
    x_minimize: bool,
    y_minimize: bool,
) -> pd.Series | None:
    for _, other in candidates.iterrows():
        same = (
            other["source_policy"] == row["source_policy"]
            and other["source_forecast_model"] == row["source_forecast_model"]
            and other["constraint_scenario"] == row["constraint_scenario"]
        )
        if same:
            continue
        x_ok = _at_least_as_good(other[x_metric], row[x_metric], x_minimize)
        y_ok = _at_least_as_good(other[y_metric], row[y_metric], y_minimize)
        x_strict = _strictly_better(other[x_metric], row[x_metric], x_minimize)
        y_strict = _strictly_better(other[y_metric], row[y_metric], y_minimize)
        if x_ok and y_ok and (x_strict or y_strict):
            return other
    return None


def _at_least_as_good(other: object, candidate: object, minimize: bool) -> bool:
    other_value = _as_float(other)
    candidate_value = _as_float(candidate)
    return (
        other_value <= candidate_value if minimize else other_value >= candidate_value
    )


def _strictly_better(other: object, candidate: object, minimize: bool) -> bool:
    other_value = _as_float(other)
    candidate_value = _as_float(candidate)
    return other_value < candidate_value if minimize else other_value > candidate_value


def _as_float(value: object) -> float:
    return float(cast(float, value))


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
