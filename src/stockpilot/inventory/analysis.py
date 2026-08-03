"""Inventory service-cost analysis over precomputed simulation artifacts."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pandas as pd

from stockpilot import __version__
from stockpilot.config import StockPilotConfig
from stockpilot.inventory.ordering import order_quantity_diagnostics
from stockpilot.paths import artifacts_dir, project_root

SERVICE_TARGET_DEFAULT = 0.95
SENSITIVITY_INTERVAL_LEVELS: tuple[float, ...] = (0.80, 0.95)
SENSITIVITY_MULTIPLIERS: tuple[float, ...] = (0.00, 0.25, 0.50, 0.75, 1.00)
FORECAST_MODELS: tuple[str, ...] = (
    "last_value",
    "seasonal_naive_7",
    "seasonal_naive_28",
    "autoets_7",
    "lightgbm_global",
)


class InventoryAnalysisError(ValueError):
    """Raised when inventory analysis inputs are incomplete or unsafe."""


@dataclass(frozen=True)
class InventoryAnalysisResult:
    """Computed inventory-analysis artifact frames and JSON payload."""

    micro_macro_metrics: pd.DataFrame
    service_target_analysis: pd.DataFrame
    pareto_frontier: pd.DataFrame
    policy_sensitivity: pd.DataFrame
    policy_analysis: dict[str, Any]


@dataclass(frozen=True)
class InventoryAnalysisArtifactPaths:
    """Paths written by the inventory service-cost analysis pipeline."""

    micro_macro_metrics: Path
    service_target_analysis: Path
    pareto_frontier: Path
    policy_sensitivity: Path
    policy_analysis: Path

    def as_relative_strings(self) -> dict[str, str]:
        """Return artifact paths without absolute user-specific prefixes."""
        return {
            "micro_macro_metrics": _relative_to_project(self.micro_macro_metrics),
            "service_target_analysis": _relative_to_project(
                self.service_target_analysis
            ),
            "pareto_frontier": _relative_to_project(self.pareto_frontier),
            "policy_sensitivity": _relative_to_project(self.policy_sensitivity),
            "policy_analysis": _relative_to_project(self.policy_analysis),
        }


@dataclass
class _OpenOrder:
    quantity: int
    arrival_date: pd.Timestamp


def run_inventory_results_analysis(
    *,
    replication_metrics: pd.DataFrame,
    summary: pd.DataFrame,
    scenarios: pd.DataFrame,
    lead_time_draws: pd.DataFrame,
    probabilistic_forecasts: pd.DataFrame,
    inventory_manifest: dict[str, Any],
    config: StockPilotConfig,
) -> InventoryAnalysisResult:
    """Compute all requested inventory service-cost analysis outputs."""
    validate_final_holdout_exclusion(
        replication_metrics=replication_metrics,
        probabilistic_forecasts=probabilistic_forecasts,
        inventory_manifest=inventory_manifest,
    )
    enriched_replication, enriched_summary = enrich_inventory_metrics(
        replication_metrics=replication_metrics,
        summary=summary,
        probabilistic_forecasts=probabilistic_forecasts,
    )
    micro_macro = compute_micro_macro_metrics(enriched_replication, enriched_summary)
    service_target = compute_service_target_analysis(
        enriched_replication,
        enriched_summary,
        target_service_level=float(config.inventory_simulation.target_service_level),
    )
    pareto = compute_pareto_frontiers(micro_macro, service_target)
    sensitivity = compute_policy_sensitivity(
        scenarios=scenarios,
        lead_time_draws=lead_time_draws,
        probabilistic_forecasts=probabilistic_forecasts,
        config=config,
    )
    cost_distributions = synthetic_cost_distributions(scenarios)
    policy_analysis = build_policy_analysis_payload(
        micro_macro_metrics=micro_macro,
        service_target_analysis=service_target,
        pareto_frontier=pareto,
        policy_sensitivity=sensitivity,
        cost_distributions=cost_distributions,
        inventory_manifest=inventory_manifest,
        config=config,
    )
    return InventoryAnalysisResult(
        micro_macro_metrics=micro_macro,
        service_target_analysis=service_target,
        pareto_frontier=pareto,
        policy_sensitivity=sensitivity,
        policy_analysis=policy_analysis,
    )


def inventory_analysis_artifact_paths(
    output_filename_prefix: str,
    artifact_root: Path | None = None,
) -> InventoryAnalysisArtifactPaths:
    """Return deterministic service-cost analysis artifact paths."""
    root = artifacts_dir() if artifact_root is None else artifact_root
    inventory_root = root / "inventory"
    return InventoryAnalysisArtifactPaths(
        micro_macro_metrics=inventory_root
        / f"{output_filename_prefix}_inventory_micro_macro_metrics.parquet",
        service_target_analysis=inventory_root
        / f"{output_filename_prefix}_service_target_analysis.parquet",
        pareto_frontier=inventory_root
        / f"{output_filename_prefix}_pareto_frontier.parquet",
        policy_sensitivity=inventory_root
        / f"{output_filename_prefix}_policy_sensitivity.parquet",
        policy_analysis=inventory_root
        / f"{output_filename_prefix}_policy_analysis.json",
    )


def write_inventory_analysis_artifacts(
    *,
    result: InventoryAnalysisResult,
    config: StockPilotConfig,
    config_path: str | Path,
    artifact_root: Path | None = None,
) -> tuple[InventoryAnalysisArtifactPaths, dict[str, Any]]:
    """Write service-cost analysis parquet/JSON artifacts."""
    paths = inventory_analysis_artifact_paths(
        config.dataset.output_filename_prefix,
        artifact_root=artifact_root,
    )
    for artifact_path in (
        paths.micro_macro_metrics,
        paths.service_target_analysis,
        paths.pareto_frontier,
        paths.policy_sensitivity,
        paths.policy_analysis,
    ):
        _validate_artifact_path(artifact_path)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)

    result.micro_macro_metrics.to_parquet(paths.micro_macro_metrics, index=False)
    result.service_target_analysis.to_parquet(
        paths.service_target_analysis,
        index=False,
    )
    result.pareto_frontier.to_parquet(paths.pareto_frontier, index=False)
    result.policy_sensitivity.to_parquet(paths.policy_sensitivity, index=False)
    payload = dict(result.policy_analysis)
    payload.update(
        {
            "generated_timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "project_version": __version__,
            "configuration_name": Path(config_path).name,
            "output_paths": paths.as_relative_strings(),
            "actual_row_counts": {
                "micro_macro_metrics": int(len(result.micro_macro_metrics)),
                "service_target_analysis": int(len(result.service_target_analysis)),
                "pareto_frontier": int(len(result.pareto_frontier)),
                "policy_sensitivity": int(len(result.policy_sensitivity)),
            },
        }
    )
    paths.policy_analysis.write_text(
        json.dumps(_json_safe(payload), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return paths, payload


def enrich_inventory_metrics(
    *,
    replication_metrics: pd.DataFrame,
    summary: pd.DataFrame,
    probabilistic_forecasts: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach demand segment and intermittent status to inventory metric rows."""
    segments = _segment_lookup(probabilistic_forecasts)
    replication = _normalize_cutoff(replication_metrics).merge(
        segments,
        on=["unique_id", "cutoff"],
        how="left",
        validate="many_to_one",
    )
    summary_enriched = _normalize_cutoff(summary).merge(
        segments,
        on=["unique_id", "cutoff"],
        how="left",
        validate="many_to_one",
    )
    _validate_no_missing_segments(replication, "replication metrics")
    _validate_no_missing_segments(summary_enriched, "summary metrics")
    return replication, summary_enriched


def compute_micro_macro_metrics(
    replication_metrics: pd.DataFrame,
    summary: pd.DataFrame,
) -> pd.DataFrame:
    """Compute macro and micro metrics at approved aggregation levels."""
    groupings: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("policy_model", ("policy", "forecast_model")),
        ("validation_cutoff", ("policy", "forecast_model", "cutoff")),
        (
            "demand_volume_segment",
            ("policy", "forecast_model", "demand_volume_segment"),
        ),
        ("intermittent_status", ("policy", "forecast_model", "is_intermittent")),
        (
            "cutoff_segment_intermittent",
            (
                "policy",
                "forecast_model",
                "cutoff",
                "demand_volume_segment",
                "is_intermittent",
            ),
        ),
    )
    records: list[dict[str, Any]] = []
    for aggregation_level, group_columns in groupings:
        summary_grouped = summary.groupby(list(group_columns), dropna=False, sort=True)
        replication_grouped = replication_metrics.groupby(
            list(group_columns),
            dropna=False,
            sort=True,
        )
        for group_key, summary_group in summary_grouped:
            key_values = _group_key_values(group_key, len(group_columns))
            try:
                replication_group = replication_grouped.get_group(group_key)
            except KeyError as exc:
                raise InventoryAnalysisError(
                    f"replication group missing for {aggregation_level}: {group_key}"
                ) from exc
            record = _dimension_record(aggregation_level, group_columns, key_values)
            record.update(_macro_metrics(summary_group))
            record.update(_micro_metrics(replication_group))
            records.append(record)
    return pd.DataFrame(records).sort_values(
        ["aggregation_level", "policy", "forecast_model", "cutoff"],
        ignore_index=True,
        na_position="last",
    )


def compute_service_target_analysis(
    replication_metrics: pd.DataFrame,
    summary: pd.DataFrame,
    *,
    target_service_level: float = SERVICE_TARGET_DEFAULT,
) -> pd.DataFrame:
    """Evaluate service target attainment without relying on averages alone."""
    records: list[dict[str, Any]] = []
    grouped_summary = summary.groupby(["policy", "forecast_model"], sort=True)
    grouped_replications = replication_metrics.groupby(
        ["policy", "forecast_model"],
        sort=True,
    )
    for group_key, summary_group in grouped_summary:
        replication_group = grouped_replications.get_group(group_key)
        macro = _macro_metrics(summary_group)
        micro = _micro_metrics(replication_group)
        series_fill_rate = pd.to_numeric(
            summary_group["fill_rate_mean"],
            errors="coerce",
        )
        replication_fill_rate = pd.to_numeric(
            replication_group["fill_rate"],
            errors="coerce",
        )
        policy, forecast_model = _group_key_values(group_key, 2)
        records.append(
            {
                "policy": policy,
                "forecast_model": forecast_model,
                "target_service_level": target_service_level,
                "macro_fill_rate": macro["macro_mean_series_fill_rate"],
                "micro_fill_rate": micro["micro_fill_rate"],
                "series_cutoff_count": int(len(summary_group)),
                "replication_count": int(len(replication_group)),
                "series_cutoff_fill_rate_attainment_rate": _threshold_rate(
                    series_fill_rate,
                    target_service_level,
                ),
                "series_cutoff_fill_rate_attainment_percentage": (
                    100.0 * _threshold_rate(series_fill_rate, target_service_level)
                ),
                "replication_fill_rate_attainment_rate": _threshold_rate(
                    replication_fill_rate,
                    target_service_level,
                ),
                "replication_fill_rate_attainment_percentage": (
                    100.0 * _threshold_rate(replication_fill_rate, target_service_level)
                ),
                "fill_rate_p05": _quantile(replication_fill_rate, 0.05),
                "fill_rate_median": _quantile(replication_fill_rate, 0.50),
                "fill_rate_p95": _quantile(replication_fill_rate, 0.95),
                "average_fill_rate_ge_target": bool(
                    pd.notna(micro["micro_fill_rate"])
                    and float(micro["micro_fill_rate"]) >= target_service_level
                ),
                "service_target_warning": (
                    "Do not describe a policy as meeting the service target solely "
                    "because its average fill rate exceeds the target."
                ),
            }
        )
    return pd.DataFrame(records).sort_values(
        ["policy", "forecast_model"],
        ignore_index=True,
    )


def compute_pareto_frontiers(
    micro_macro_metrics: pd.DataFrame,
    service_target_analysis: pd.DataFrame,
) -> pd.DataFrame:
    """Compute all requested Pareto frontiers."""
    combo_metrics = micro_macro_metrics.loc[
        micro_macro_metrics["aggregation_level"] == "policy_model"
    ].copy()
    frontiers = [
        _pareto_frontier(
            combo_metrics,
            frontier_name="macro_fill_rate_vs_mean_operating_cost",
            x_metric_name="macro_mean_series_operating_cost",
            y_metric_name="macro_mean_series_fill_rate",
            x_minimize=True,
            y_minimize=False,
        ),
        _pareto_frontier(
            combo_metrics,
            frontier_name="micro_fill_rate_vs_total_operating_cost",
            x_metric_name="micro_total_operating_cost",
            y_metric_name="micro_fill_rate",
            x_minimize=True,
            y_minimize=False,
        ),
        _pareto_frontier(
            combo_metrics,
            frontier_name="lost_units_vs_operating_cost",
            x_metric_name="micro_total_operating_cost",
            y_metric_name="micro_total_lost_units",
            x_minimize=True,
            y_minimize=True,
        ),
        _pareto_frontier(
            combo_metrics,
            frontier_name="average_inventory_vs_fill_rate",
            x_metric_name="macro_mean_series_avg_inventory",
            y_metric_name="macro_mean_series_fill_rate",
            x_minimize=True,
            y_minimize=False,
        ),
    ]
    result = pd.concat(frontiers, ignore_index=True)
    target_columns = service_target_analysis[
        [
            "policy",
            "forecast_model",
            "series_cutoff_fill_rate_attainment_rate",
            "replication_fill_rate_attainment_rate",
        ]
    ]
    return result.merge(
        target_columns,
        on=["policy", "forecast_model"],
        how="left",
        validate="many_to_one",
    ).sort_values(
        ["frontier_name", "is_pareto_efficient", "policy", "forecast_model"],
        ascending=[True, False, True, True],
        ignore_index=True,
    )


def compute_policy_sensitivity(
    *,
    scenarios: pd.DataFrame,
    lead_time_draws: pd.DataFrame,
    probabilistic_forecasts: pd.DataFrame,
    config: StockPilotConfig,
    interval_levels: tuple[float, ...] = SENSITIVITY_INTERVAL_LEVELS,
    multipliers: tuple[float, ...] = SENSITIVITY_MULTIPLIERS,
) -> pd.DataFrame:
    """Evaluate interval multipliers using existing demand, logistics, and CRN paths."""
    _validate_interval_columns(probabilistic_forecasts, interval_levels)
    scenarios = _normalize_cutoff(scenarios)
    forecasts = _normalize_forecasts(probabilistic_forecasts)
    actual_lookup = _actual_demand_lookup(forecasts)
    forecast_lookup = _forecast_lookup(forecasts)
    lead_time_lookup = _lead_time_lookup(lead_time_draws)
    lead_time_signature = lead_time_path_signature(lead_time_draws)
    records: list[dict[str, Any]] = []
    for scenario in scenarios.to_dict(orient="records"):
        unique_id = str(scenario["unique_id"])
        cutoff = pd.Timestamp(scenario["cutoff"])
        cutoff_label = _date_label(cutoff)
        actuals = actual_lookup[(unique_id, cutoff_label)]
        for forecast_model in FORECAST_MODELS:
            model_forecasts = forecast_lookup[(unique_id, cutoff_label, forecast_model)]
            for interval_level in interval_levels:
                for multiplier in multipliers:
                    for replication in range(
                        config.inventory_simulation.simulation_replications
                    ):
                        records.append(
                            _simulate_sensitivity_replication(
                                scenario=scenario,
                                actuals=actuals,
                                forecasts=model_forecasts,
                                forecast_model=forecast_model,
                                interval_level=interval_level,
                                multiplier=multiplier,
                                replication=replication,
                                lead_time_lookup=lead_time_lookup,
                                lead_time_path_signature=lead_time_signature,
                                config=config,
                            )
                        )
    replication_results = pd.DataFrame(records)
    return _summarize_policy_sensitivity(replication_results)


def sensitivity_order_up_to(
    *,
    forecasts: pd.DataFrame,
    review_date: pd.Timestamp,
    protection_period_days: float,
    interval_level: float,
    multiplier: float,
) -> dict[str, Any]:
    """Calculate an interpolated point-to-upper interval protection demand."""
    if multiplier < 0 or multiplier > 1:
        raise InventoryAnalysisError("sensitivity multiplier must be in [0, 1]")
    label = _interval_label(interval_level)
    upper_column = f"upper_{label}"
    if upper_column not in forecasts.columns:
        raise InventoryAnalysisError(f"forecast rows missing {upper_column}")
    protection_days = int(math.ceil(protection_period_days))
    horizon_end = review_date + pd.to_timedelta(protection_days - 1, unit="D")
    available = forecasts.loc[
        (forecasts["ds"] >= review_date) & (forecasts["ds"] <= horizon_end)
    ].sort_values("ds")
    if available.empty:
        raise InventoryAnalysisError(
            "no forecast rows in sensitivity protection period"
        )
    point_sum = float(pd.to_numeric(available["prediction"], errors="raise").sum())
    upper_sum = float(pd.to_numeric(available[upper_column], errors="raise").sum())
    order_up_to = point_sum + (float(multiplier) * (upper_sum - point_sum))
    return {
        "order_up_to_level": max(0.0, order_up_to),
        "point_forecast_protection_demand": point_sum,
        "upper_interval_protection_demand": upper_sum,
        "requested_protection_days": protection_days,
        "available_protection_days": int(available["ds"].nunique()),
        "forecast_truncated": int(available["ds"].nunique()) < protection_days,
        "forecast_missing_days": max(
            0,
            protection_days - int(available["ds"].nunique()),
        ),
    }


def synthetic_cost_distributions(scenarios: pd.DataFrame) -> dict[str, Any]:
    """Summarize synthetic cost distributions and relative cost ratios."""
    static = scenarios.sort_values(["unique_id", "cutoff"]).drop_duplicates("unique_id")
    cost_columns = (
        "holding_cost_per_unit_day",
        "stockout_cost_per_unit",
        "fixed_order_cost",
        "purchase_cost_per_unit",
    )
    distributions = {
        column: _distribution(pd.to_numeric(static[column], errors="coerce"))
        for column in cost_columns
    }
    ratios = {
        "stockout_to_daily_holding_cost_ratio": _distribution(
            static["stockout_cost_per_unit"] / static["holding_cost_per_unit_day"]
        ),
        "fixed_order_to_stockout_cost_ratio": _distribution(
            static["fixed_order_cost"] / static["stockout_cost_per_unit"]
        ),
        "purchase_to_stockout_cost_ratio": _distribution(
            static["purchase_cost_per_unit"] / static["stockout_cost_per_unit"]
        ),
    }
    stockout_holding_median = ratios["stockout_to_daily_holding_cost_ratio"]["median"]
    interpretation = (
        "Synthetic stockout penalties are expensive relative to one day of "
        "holding cost."
        if stockout_holding_median is not None and stockout_holding_median >= 100
        else "Synthetic stockout penalties are not especially high relative to holding."
    )
    return {
        "distributions": distributions,
        "ratios": ratios,
        "interpretation": interpretation,
        "scenario_changed": False,
    }


def validate_final_holdout_exclusion(
    *,
    replication_metrics: pd.DataFrame,
    probabilistic_forecasts: pd.DataFrame,
    inventory_manifest: dict[str, Any],
    allow_missing_holdout: bool = False,
) -> None:
    """Validate that analysis inputs do not use final-holdout observations."""
    holdout_start = inventory_manifest.get("final_holdout_start")
    if holdout_start is None:
        if allow_missing_holdout:
            return
        raise InventoryAnalysisError("inventory manifest missing final_holdout_start")
    final_holdout_start = pd.Timestamp(holdout_start)
    forecasts = _normalize_forecasts(probabilistic_forecasts)
    if (forecasts["ds"] >= final_holdout_start).any():
        raise InventoryAnalysisError("probabilistic forecasts include final holdout")
    if (
        "final_holdout_used" in replication_metrics.columns
        and replication_metrics["final_holdout_used"].astype(bool).any()
    ):
        raise InventoryAnalysisError("inventory metrics indicate final holdout use")


def lead_time_path_signature(lead_time_draws: pd.DataFrame) -> str:
    """Return a deterministic signature of the lead-time path table."""
    columns = [
        "unique_id",
        "cutoff",
        "replication",
        "review_event_index",
        "lead_time_days",
    ]
    normalized = _normalize_cutoff(lead_time_draws)[columns].sort_values(columns)
    payload = normalized.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_policy_analysis_payload(
    *,
    micro_macro_metrics: pd.DataFrame,
    service_target_analysis: pd.DataFrame,
    pareto_frontier: pd.DataFrame,
    policy_sensitivity: pd.DataFrame,
    cost_distributions: dict[str, Any],
    inventory_manifest: dict[str, Any],
    config: StockPilotConfig,
) -> dict[str, Any]:
    """Build the machine-readable service-cost trade-off analysis JSON."""
    overall = micro_macro_metrics.loc[
        micro_macro_metrics["aggregation_level"] == "policy_model"
    ].copy()
    return {
        "analysis_scope": (
            "Synthetic inventory validation analysis from existing inventory "
            "and probabilistic forecast artifacts."
        ),
        "source_inventory_manifest_timestamp": inventory_manifest.get(
            "generated_timestamp"
        ),
        "validation_cutoffs": inventory_manifest.get("validation_cutoffs", []),
        "final_holdout_start": inventory_manifest.get("final_holdout_start"),
        "final_holdout_end": inventory_manifest.get("final_holdout_end"),
        "final_holdout_untouched": True,
        "target_service_level": float(config.inventory_simulation.target_service_level),
        "macro_micro_metric_definitions": {
            "macro_mean_series_fill_rate": (
                "Mean of series/cutoff-level fill-rate summaries."
            ),
            "micro_fill_rate": (
                "sum(fulfilled_demand) / sum(total_demand), never an average of "
                "series-level fill rates."
            ),
        },
        "service_target_warning": (
            "A policy is not declared to meet the target solely because average "
            "fill rate exceeds 0.95."
        ),
        "pareto_efficient_combinations": _pareto_payload(pareto_frontier),
        "topline_policy_model_metrics": _records(overall),
        "service_target_analysis": _records(service_target_analysis),
        "sensitivity_results": _sensitivity_payload(policy_sensitivity),
        "cost_distributions": cost_distributions,
        "warnings": [
            "All logistics and costs are synthetic scenario values.",
            (
                "Sensitivity multipliers interpolate point forecasts and interval "
                "bounds; they do not have conformal coverage."
            ),
            (
                "No OR-Tools optimization, budget allocation, or cross-SKU "
                "optimization was implemented."
            ),
        ],
        "optimization_implemented": False,
        "or_tools_implemented": False,
    }


def _simulate_sensitivity_replication(
    *,
    scenario: dict[str, Any],
    actuals: pd.DataFrame,
    forecasts: pd.DataFrame,
    forecast_model: str,
    interval_level: float,
    multiplier: float,
    replication: int,
    lead_time_lookup: dict[tuple[str, str, int, int], int],
    lead_time_path_signature: str,
    config: StockPilotConfig,
) -> dict[str, Any]:
    unique_id = str(scenario["unique_id"])
    cutoff = pd.Timestamp(scenario["cutoff"])
    cutoff_label = _date_label(cutoff)
    on_hand = int(scenario["initial_on_hand"])
    open_orders = _initial_open_orders(scenario, actuals)
    totals = _empty_totals()
    cycle_stockout: dict[int, bool] = {}
    for day_index, actual_row in enumerate(actuals.to_dict(orient="records")):
        date = pd.Timestamp(actual_row["ds"])
        cycle_index = day_index // config.inventory_simulation.review_period_days
        cycle_stockout.setdefault(cycle_index, False)
        arrivals = _receive_arrivals(open_orders, date)
        on_hand += arrivals
        inventory_position = on_hand + _units_on_order(open_orders)
        order_diagnostics = _zero_order_diagnostics()
        ordering_cost = 0.0
        purchase_value = 0.0
        if day_index % config.inventory_simulation.review_period_days == 0:
            review_event_index = (
                day_index // config.inventory_simulation.review_period_days
            )
            lead_time_days = lead_time_lookup[
                (unique_id, cutoff_label, replication, review_event_index)
            ]
            policy = sensitivity_order_up_to(
                forecasts=forecasts,
                review_date=date,
                protection_period_days=float(scenario["protection_period_days"]),
                interval_level=interval_level,
                multiplier=multiplier,
            )
            order_diagnostics = order_quantity_diagnostics(
                float(policy["order_up_to_level"]) - inventory_position,
                minimum_order_quantity=int(scenario["minimum_order_quantity"]),
                case_pack_size=int(scenario["case_pack_size"]),
                supplier_capacity_per_order=int(
                    scenario["supplier_capacity_per_order"]
                ),
            )
            final_quantity = int(order_diagnostics["final_order_quantity"])
            if final_quantity > 0:
                open_orders.append(
                    _OpenOrder(
                        quantity=final_quantity,
                        arrival_date=date
                        + pd.to_timedelta(int(lead_time_days), unit="D"),
                    )
                )
                ordering_cost = float(scenario["fixed_order_cost"])
                purchase_value = final_quantity * float(
                    scenario["purchase_cost_per_unit"]
                )
        demand = int(actual_row["y"])
        fulfilled = min(on_hand, demand)
        lost_units = demand - fulfilled
        on_hand -= fulfilled
        if lost_units > 0 and demand > 0:
            cycle_stockout[cycle_index] = True
        holding_cost = on_hand * float(scenario["holding_cost_per_unit_day"])
        stockout_cost = lost_units * float(scenario["stockout_cost_per_unit"])
        operating_cost = holding_cost + stockout_cost + ordering_cost
        totals = _update_totals(
            totals,
            demand=demand,
            fulfilled=fulfilled,
            lost_units=lost_units,
            ending_on_hand=on_hand,
            holding_cost=holding_cost,
            stockout_cost=stockout_cost,
            ordering_cost=ordering_cost,
            operating_cost=operating_cost,
            purchase_value=purchase_value,
            order_diagnostics=order_diagnostics,
        )
    horizon_days = len(actuals)
    avg_on_hand = totals["sum_on_hand"] / horizon_days if horizon_days else math.nan
    total_demand = totals["total_demand"]
    completed_cycles = len(cycle_stockout)
    return {
        "unique_id": unique_id,
        "cutoff": cutoff,
        "validation_window": int(scenario["validation_window"]),
        "policy": "probabilistic_sensitivity",
        "forecast_model": forecast_model,
        "interval_level": float(interval_level),
        "service_multiplier": float(multiplier),
        "replication": replication,
        "total_demand": total_demand,
        "fulfilled_demand": totals["fulfilled_demand"],
        "lost_units": totals["lost_units"],
        "fill_rate": (
            totals["fulfilled_demand"] / total_demand if total_demand > 0 else pd.NA
        ),
        "cycle_service_level": (
            sum(not had_stockout for had_stockout in cycle_stockout.values())
            / completed_cycles
            if completed_cycles
            else pd.NA
        ),
        "avg_on_hand": avg_on_hand,
        "total_ordered_units": totals["total_ordered_units"],
        "holding_cost": totals["holding_cost"],
        "stockout_cost": totals["stockout_cost"],
        "ordering_cost": totals["ordering_cost"],
        "total_operating_cost": totals["total_operating_cost"],
        "purchase_value": totals["purchase_value"],
        "lead_time_path_signature": lead_time_path_signature,
        "common_random_numbers": True,
        "conformal_coverage_claim": False,
        "final_holdout_used": False,
    }


def _summarize_policy_sensitivity(replication_results: pd.DataFrame) -> pd.DataFrame:
    group_columns = ["forecast_model", "interval_level", "service_multiplier"]
    records: list[dict[str, Any]] = []
    grouped = replication_results.groupby(group_columns, sort=True)
    for group_key, group in grouped:
        forecast_model, interval_level, multiplier = _group_key_values(group_key, 3)
        summary_group = (
            group.groupby(["unique_id", "cutoff"], sort=True)
            .agg(
                fill_rate_mean=("fill_rate", "mean"),
                cycle_service_level_mean=("cycle_service_level", "mean"),
                total_operating_cost_mean=("total_operating_cost", "mean"),
                avg_on_hand_mean=("avg_on_hand", "mean"),
            )
            .reset_index()
        )
        micro = _micro_metrics(group)
        fill_rates = pd.to_numeric(group["fill_rate"], errors="coerce")
        signatures = sorted(group["lead_time_path_signature"].astype(str).unique())
        records.append(
            {
                "policy": "probabilistic_sensitivity",
                "forecast_model": forecast_model,
                "interval_level": float(interval_level),
                "service_multiplier": float(multiplier),
                "macro_fill_rate": _mean(summary_group["fill_rate_mean"]),
                "macro_cycle_service_level": _mean(
                    summary_group["cycle_service_level_mean"]
                ),
                "macro_mean_operating_cost": _mean(
                    summary_group["total_operating_cost_mean"]
                ),
                "macro_mean_avg_inventory": _mean(summary_group["avg_on_hand_mean"]),
                "micro_fill_rate": micro["micro_fill_rate"],
                "total_lost_units": micro["micro_total_lost_units"],
                "total_operating_cost": micro["micro_total_operating_cost"],
                "total_holding_cost": micro["micro_total_holding_cost"],
                "total_stockout_cost": micro["micro_total_stockout_cost"],
                "total_ordering_cost": micro["micro_total_ordering_cost"],
                "total_ordered_units": micro["micro_total_ordered_units"],
                "total_purchase_value": micro["micro_total_purchase_value"],
                "replication_fill_rate_attainment_rate": _threshold_rate(
                    fill_rates,
                    SERVICE_TARGET_DEFAULT,
                ),
                "fill_rate_p05": _quantile(fill_rates, 0.05),
                "fill_rate_median": _quantile(fill_rates, 0.50),
                "fill_rate_p95": _quantile(fill_rates, 0.95),
                "is_point_forecast_endpoint": float(multiplier) == 0.0,
                "is_upper_interval_endpoint": float(multiplier) == 1.0,
                "common_random_numbers": True,
                "lead_time_path_signature": signatures[0],
                "lead_time_path_signature_count": len(signatures),
                "conformal_coverage_claim": False,
                "final_holdout_used": False,
            }
        )
    return pd.DataFrame(records).sort_values(
        ["forecast_model", "interval_level", "service_multiplier"],
        ignore_index=True,
    )


def _pareto_frontier(
    metrics: pd.DataFrame,
    *,
    frontier_name: str,
    x_metric_name: str,
    y_metric_name: str,
    x_minimize: bool,
    y_minimize: bool,
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    candidates = metrics[
        ["policy", "forecast_model", x_metric_name, y_metric_name]
    ].dropna()
    for _, row in candidates.iterrows():
        dominator = _dominator(
            candidate=row,
            candidates=candidates,
            x_metric_name=x_metric_name,
            y_metric_name=y_metric_name,
            x_minimize=x_minimize,
            y_minimize=y_minimize,
        )
        records.append(
            {
                "frontier_name": frontier_name,
                "policy": row["policy"],
                "forecast_model": row["forecast_model"],
                "x_metric_name": x_metric_name,
                "x_metric_value": float(row[x_metric_name]),
                "x_objective": "minimize" if x_minimize else "maximize",
                "y_metric_name": y_metric_name,
                "y_metric_value": float(row[y_metric_name]),
                "y_objective": "minimize" if y_minimize else "maximize",
                "is_pareto_efficient": dominator is None,
                "dominated_by_policy": None
                if dominator is None
                else str(dominator["policy"]),
                "dominated_by_forecast_model": None
                if dominator is None
                else str(dominator["forecast_model"]),
            }
        )
    return pd.DataFrame(records)


def _dominator(
    *,
    candidate: pd.Series,
    candidates: pd.DataFrame,
    x_metric_name: str,
    y_metric_name: str,
    x_minimize: bool,
    y_minimize: bool,
) -> pd.Series | None:
    for _, other in candidates.sort_values(["policy", "forecast_model"]).iterrows():
        if (
            str(other["policy"]) == str(candidate["policy"])
            and str(other["forecast_model"]) == str(candidate["forecast_model"])
            and float(other[x_metric_name]) == float(candidate[x_metric_name])
            and float(other[y_metric_name]) == float(candidate[y_metric_name])
        ):
            continue
        x_ok = _is_at_least_as_good(
            other[x_metric_name],
            candidate[x_metric_name],
            x_minimize,
        )
        y_ok = _is_at_least_as_good(
            other[y_metric_name],
            candidate[y_metric_name],
            y_minimize,
        )
        x_strict = _is_strictly_better(
            other[x_metric_name],
            candidate[x_metric_name],
            x_minimize,
        )
        y_strict = _is_strictly_better(
            other[y_metric_name],
            candidate[y_metric_name],
            y_minimize,
        )
        if x_ok and y_ok and (x_strict or y_strict):
            return other
    return None


def _macro_metrics(summary_group: pd.DataFrame) -> dict[str, Any]:
    return {
        "series_cutoff_count": int(len(summary_group)),
        "macro_mean_series_fill_rate": _mean(summary_group["fill_rate_mean"]),
        "macro_mean_series_cycle_service_level": _mean(
            summary_group["cycle_service_level_mean"]
        ),
        "macro_mean_series_operating_cost": _mean(
            summary_group["total_operating_cost_mean"]
        ),
        "macro_mean_series_avg_inventory": _mean(summary_group["avg_on_hand_mean"]),
    }


def _micro_metrics(replication_group: pd.DataFrame) -> dict[str, Any]:
    total_demand = _sum(replication_group["total_demand"])
    fulfilled = _sum(replication_group["fulfilled_demand"])
    return {
        "replication_count": int(len(replication_group)),
        "micro_total_demand": total_demand,
        "micro_total_fulfilled_demand": fulfilled,
        "micro_fill_rate": fulfilled / total_demand if total_demand > 0 else pd.NA,
        "micro_total_lost_units": _sum(replication_group["lost_units"]),
        "micro_total_operating_cost": _sum(replication_group["total_operating_cost"]),
        "micro_total_holding_cost": _sum(replication_group["holding_cost"]),
        "micro_total_stockout_cost": _sum(replication_group["stockout_cost"]),
        "micro_total_ordering_cost": _sum(replication_group["ordering_cost"]),
        "micro_total_ordered_units": _sum(replication_group["total_ordered_units"]),
        "micro_total_purchase_value": _sum(replication_group["purchase_value"]),
    }


def _segment_lookup(probabilistic_forecasts: pd.DataFrame) -> pd.DataFrame:
    required = {"unique_id", "cutoff", "demand_volume_segment", "is_intermittent"}
    missing = required - set(probabilistic_forecasts.columns)
    if missing:
        raise InventoryAnalysisError(
            f"probabilistic forecasts missing segment columns: {sorted(missing)}"
        )
    forecasts = _normalize_forecasts(probabilistic_forecasts)
    consistency = forecasts.groupby(["unique_id", "cutoff"]).agg(
        segment_count=("demand_volume_segment", "nunique"),
        intermittent_count=("is_intermittent", "nunique"),
    )
    if (
        (consistency["segment_count"] != 1) | (consistency["intermittent_count"] != 1)
    ).any():
        raise InventoryAnalysisError(
            "demand segment or intermittent labels vary within series/cutoff"
        )
    return (
        forecasts.groupby(["unique_id", "cutoff"], as_index=False, sort=True)
        .agg(
            demand_volume_segment=("demand_volume_segment", "first"),
            is_intermittent=("is_intermittent", "first"),
        )
        .copy()
    )


def _dimension_record(
    aggregation_level: str,
    group_columns: tuple[str, ...],
    key_values: tuple[Any, ...],
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "aggregation_level": aggregation_level,
        "policy": None,
        "forecast_model": None,
        "cutoff": pd.NaT,
        "demand_volume_segment": None,
        "is_intermittent": None,
    }
    for column, value in zip(group_columns, key_values, strict=True):
        record[column] = value
    return record


def _actual_demand_lookup(
    forecasts: pd.DataFrame,
) -> dict[tuple[str, str], pd.DataFrame]:
    first_model = sorted(forecasts["model"].astype(str).unique())[0]
    actuals = forecasts.loc[forecasts["model"].astype(str) == first_model].copy()
    return {
        (str(unique_id), _date_label(pd.Timestamp(cutoff))): group[
            ["ds", "y"]
        ].sort_values("ds")
        for (unique_id, cutoff), group in actuals.groupby(
            ["unique_id", "cutoff"],
            sort=True,
        )
    }


def _forecast_lookup(
    forecasts: pd.DataFrame,
) -> dict[tuple[str, str, str], pd.DataFrame]:
    return {
        (
            str(unique_id),
            _date_label(pd.Timestamp(cutoff)),
            str(model),
        ): group.sort_values("ds")
        for (unique_id, cutoff, model), group in forecasts.groupby(
            ["unique_id", "cutoff", "model"],
            sort=True,
        )
    }


def _lead_time_lookup(
    lead_time_draws: pd.DataFrame,
) -> dict[tuple[str, str, int, int], int]:
    draws = _normalize_cutoff(lead_time_draws)
    return {
        (
            str(row["unique_id"]),
            _date_label(pd.Timestamp(row["cutoff"])),
            int(row["replication"]),
            int(row["review_event_index"]),
        ): int(row["lead_time_days"])
        for row in draws.to_dict(orient="records")
    }


def _initial_open_orders(
    scenario: dict[str, Any],
    actuals: pd.DataFrame,
) -> list[_OpenOrder]:
    quantity = int(scenario["initial_units_on_order"])
    if quantity <= 0:
        return []
    first_date = pd.Timestamp(actuals["ds"].iloc[0])
    initial_lead_time = max(1, int(round(float(scenario["lead_time_mean_days"]) / 2)))
    return [
        _OpenOrder(
            quantity=quantity,
            arrival_date=first_date + pd.to_timedelta(initial_lead_time, unit="D"),
        )
    ]


def _receive_arrivals(open_orders: list[_OpenOrder], date: pd.Timestamp) -> int:
    arrivals = [order for order in open_orders if order.arrival_date <= date]
    open_orders[:] = [order for order in open_orders if order.arrival_date > date]
    return int(sum(order.quantity for order in arrivals))


def _units_on_order(open_orders: list[_OpenOrder]) -> int:
    return int(sum(order.quantity for order in open_orders))


def _empty_totals() -> dict[str, float]:
    return {
        "total_demand": 0.0,
        "fulfilled_demand": 0.0,
        "lost_units": 0.0,
        "sum_on_hand": 0.0,
        "total_ordered_units": 0.0,
        "holding_cost": 0.0,
        "stockout_cost": 0.0,
        "ordering_cost": 0.0,
        "total_operating_cost": 0.0,
        "purchase_value": 0.0,
    }


def _update_totals(
    totals: dict[str, float],
    *,
    demand: int,
    fulfilled: int,
    lost_units: int,
    ending_on_hand: int,
    holding_cost: float,
    stockout_cost: float,
    ordering_cost: float,
    operating_cost: float,
    purchase_value: float,
    order_diagnostics: dict[str, Any],
) -> dict[str, float]:
    updated = dict(totals)
    updated["total_demand"] += demand
    updated["fulfilled_demand"] += fulfilled
    updated["lost_units"] += lost_units
    updated["sum_on_hand"] += ending_on_hand
    updated["total_ordered_units"] += float(order_diagnostics["final_order_quantity"])
    updated["holding_cost"] += holding_cost
    updated["stockout_cost"] += stockout_cost
    updated["ordering_cost"] += ordering_cost
    updated["total_operating_cost"] += operating_cost
    updated["purchase_value"] += purchase_value
    return updated


def _zero_order_diagnostics() -> dict[str, Any]:
    return {"final_order_quantity": 0}


def _distribution(values: pd.Series) -> dict[str, float | int | None]:
    defined = pd.to_numeric(values, errors="coerce").dropna()
    if defined.empty:
        return {
            "count": 0,
            "min": None,
            "p05": None,
            "median": None,
            "mean": None,
            "p95": None,
            "max": None,
        }
    return {
        "count": int(len(defined)),
        "min": float(defined.min()),
        "p05": float(defined.quantile(0.05)),
        "median": float(defined.median()),
        "mean": float(defined.mean()),
        "p95": float(defined.quantile(0.95)),
        "max": float(defined.max()),
    }


def _pareto_payload(pareto: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    payload: dict[str, list[dict[str, Any]]] = {}
    efficient = pareto.loc[pareto["is_pareto_efficient"]].copy()
    for frontier_name, group in efficient.groupby("frontier_name", sort=True):
        payload[str(frontier_name)] = _records(
            group[["policy", "forecast_model", "x_metric_value", "y_metric_value"]]
        )
    return payload


def _sensitivity_payload(policy_sensitivity: pd.DataFrame) -> dict[str, Any]:
    best_cost = policy_sensitivity.sort_values(
        [
            "total_operating_cost",
            "forecast_model",
            "interval_level",
            "service_multiplier",
        ]
    ).iloc[0]
    best_fill = policy_sensitivity.sort_values(
        ["micro_fill_rate", "total_operating_cost"],
        ascending=[False, True],
    ).iloc[0]
    return {
        "lowest_total_operating_cost": _record(best_cost),
        "highest_micro_fill_rate": _record(best_fill),
        "multiplier_count": int(policy_sensitivity["service_multiplier"].nunique()),
        "interval_levels": sorted(
            policy_sensitivity["interval_level"].unique().tolist()
        ),
        "conformal_coverage_claim": False,
    }


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [_record(row) for _, row in frame.iterrows()]


def _record(row: pd.Series) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in row.to_dict().items():
        if isinstance(value, pd.Timestamp):
            result[key] = value.date().isoformat()
        elif pd.isna(value):
            result[key] = None
        else:
            result[key] = value
    return result


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    if pd.isna(value):
        return None
    return value


def _validate_interval_columns(
    forecasts: pd.DataFrame,
    interval_levels: tuple[float, ...],
) -> None:
    missing = [
        f"upper_{_interval_label(level)}"
        for level in interval_levels
        if f"upper_{_interval_label(level)}" not in forecasts.columns
    ]
    if missing:
        raise InventoryAnalysisError(f"missing sensitivity interval columns: {missing}")


def _validate_no_missing_segments(frame: pd.DataFrame, name: str) -> None:
    if (
        frame["demand_volume_segment"].isna().any()
        or frame["is_intermittent"].isna().any()
    ):
        raise InventoryAnalysisError(f"{name} missing joined segment labels")


def _normalize_forecasts(forecasts: pd.DataFrame) -> pd.DataFrame:
    normalized = forecasts.copy()
    normalized["cutoff"] = pd.to_datetime(normalized["cutoff"], errors="raise")
    normalized["ds"] = pd.to_datetime(normalized["ds"], errors="raise")
    return normalized


def _normalize_cutoff(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = frame.copy()
    normalized["cutoff"] = pd.to_datetime(normalized["cutoff"], errors="raise")
    return normalized


def _group_key_values(group_key: object, group_count: int) -> tuple[Any, ...]:
    if group_count == 1:
        return group_key if isinstance(group_key, tuple) else (group_key,)
    if isinstance(group_key, tuple):
        return group_key
    return (group_key,)


def _threshold_rate(values: pd.Series, threshold: float) -> float:
    defined = pd.to_numeric(values, errors="coerce").dropna()
    if defined.empty:
        return math.nan
    return float((defined >= threshold).mean())


def _quantile(values: pd.Series, probability: float) -> float | None:
    defined = pd.to_numeric(values, errors="coerce").dropna()
    if defined.empty:
        return None
    return float(defined.quantile(probability))


def _mean(values: pd.Series) -> float | None:
    defined = pd.to_numeric(values, errors="coerce").dropna()
    if defined.empty:
        return None
    return float(defined.mean())


def _sum(values: pd.Series) -> float:
    return float(pd.to_numeric(values, errors="coerce").fillna(0).sum())


def _is_at_least_as_good(other: object, candidate: object, minimize: bool) -> bool:
    other_value = _as_float(other)
    candidate_value = _as_float(candidate)
    return (
        other_value <= candidate_value if minimize else other_value >= candidate_value
    )


def _is_strictly_better(other: object, candidate: object, minimize: bool) -> bool:
    other_value = _as_float(other)
    candidate_value = _as_float(candidate)
    return other_value < candidate_value if minimize else other_value > candidate_value


def _as_float(value: object) -> float:
    if isinstance(value, int | float):
        return float(value)
    return float(cast(Any, value))


def _interval_label(level: float) -> str:
    return str(int(round(level * 100)))


def _date_label(value: pd.Timestamp) -> str:
    return cast(str, value.date().isoformat())


def _validate_artifact_path(path: Path) -> None:
    parts = path.resolve().parts
    if any(
        parts[index : index + 2] in (("data", "raw"), ("data", "processed"))
        for index in range(max(len(parts) - 1, 0))
    ):
        raise InventoryAnalysisError(
            f"inventory analysis artifacts must not be written under data: {path}"
        )


def _relative_to_project(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(project_root().resolve()))
    except ValueError:
        return path.name
