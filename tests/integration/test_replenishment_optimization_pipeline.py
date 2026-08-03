from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from stockpilot.config import StockPilotConfig
from stockpilot.evaluation.candidate_backtesting import candidate_artifact_paths
from stockpilot.pipelines.run_inventory_policy_analysis import (
    run_inventory_policy_analysis_pipeline,
)
from stockpilot.pipelines.run_inventory_simulation import (
    run_inventory_simulation_pipeline,
)
from stockpilot.pipelines.run_replenishment_optimization import (
    run_replenishment_optimization_pipeline,
)
from stockpilot.uncertainty.artifacts import probabilistic_artifact_paths


def test_replenishment_optimization_pipeline_is_deterministic_and_constrained(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    artifact_root = tmp_path / "artifacts"
    _write_source_artifacts(config, artifact_root)
    inventory = run_inventory_simulation_pipeline(
        config,
        "integration.yaml",
        artifact_root=artifact_root,
    )
    run_inventory_policy_analysis_pipeline(
        config,
        "integration.yaml",
        artifact_root=artifact_root,
    )
    immutable_before = _checksums(
        tmp_path / "data" / "processed",
        artifact_root / "forecasts",
        artifact_root / "evaluations",
        artifact_root / "inventory",
    )

    first = run_replenishment_optimization_pipeline(
        config,
        "integration.yaml",
        artifact_root=artifact_root,
    )
    second = run_replenishment_optimization_pipeline(
        config,
        "integration.yaml",
        artifact_root=artifact_root,
    )
    immutable_after = _checksums(
        tmp_path / "data" / "processed",
        artifact_root / "forecasts",
        artifact_root / "evaluations",
        artifact_root / "inventory",
    )

    assert immutable_after == immutable_before
    assert first.manifest["ortools_version"] == "9.15.6755"
    assert first.manifest["solver_settings"]["num_search_workers"] == 1
    assert first.manifest["solver_settings"]["random_seed"] == 42
    assert first.manifest["final_holdout_untouched"]
    assert not first.frames.decisions["optimizer_input_actual_demand_used"].any()
    assert not first.frames.optimized_daily_trace["final_holdout_used"].any()
    assert _all_paths_relative(first.manifest["output_paths"])

    expected = first.manifest["expected_row_counts"]
    actual = first.manifest["actual_row_counts"]
    assert actual["portfolio_constraints"] == expected["portfolio_constraints"] == 12
    assert actual["optimization_decisions"] == expected["optimization_decisions"] == 72
    assert (
        actual["optimization_run_summary"] == expected["optimization_run_summary"] == 36
    )
    assert (
        actual["optimized_inventory_replication_metrics"]
        == expected["optimized_inventory_replication_metrics"]
        == 36
    )
    assert (
        actual["optimized_inventory_summary"]
        == expected["optimized_inventory_summary"]
        == 18
    )
    assert (
        actual["optimized_inventory_daily_trace"]
        == expected["optimized_inventory_daily_trace"]
        == 72
    )

    run_summary = first.frames.run_summary
    decisions = first.frames.decisions
    assert (run_summary["sku_count"] == 2).all()
    group_sizes = decisions.groupby(
        [
            "store_id",
            "cutoff",
            "replication",
            "review_event_index",
            "source_policy",
            "source_forecast_model",
            "constraint_scenario",
        ],
        sort=True,
    ).size()
    assert (group_sizes == 2).all()
    assert (
        decisions["optimized_order_quantity"]
        == decisions["pack_count"] * decisions["case_pack_size"]
    ).all()
    assert (decisions["optimized_order_quantity"] >= 0).all()
    assert (
        decisions["optimized_order_quantity"]
        <= decisions["supplier_capacity_per_order"]
    ).all()
    active = decisions["order_active"] == 1
    assert (
        decisions.loc[active, "optimized_order_quantity"]
        >= decisions.loc[active, "minimum_order_quantity"]
    ).all()
    assert (decisions.loc[~active, "optimized_order_quantity"] == 0).all()
    assert (run_summary["budget_used"] <= run_summary["review_budget"] + 1e-9).all()
    assert (run_summary["unit_capacity_used"] <= run_summary["unit_capacity"]).all()

    shared_constraints = run_summary.groupby(
        [
            "store_id",
            "cutoff",
            "replication",
            "review_event_index",
            "constraint_scenario",
        ],
        sort=True,
    ).agg(
        review_budget_versions=("review_budget", "nunique"),
        capacity_versions=("unit_capacity", "nunique"),
    )
    assert (shared_constraints["review_budget_versions"] == 1).all()
    assert (shared_constraints["capacity_versions"] == 1).all()

    _assert_common_demand_paths(
        optimized=first.frames.optimized_replication_metrics,
        unconstrained=inventory.replication_metrics,
    )
    _assert_common_lead_time_paths(
        decisions=decisions,
        lead_time_draws=inventory.lead_time_draws,
    )
    assert (first.frames.optimized_daily_trace["ending_on_hand"] >= 0).all()
    assert (
        first.frames.optimized_daily_trace["event_order"]
        == (
            "receive_arrivals -> portfolio_optimize_on_review -> "
            "realize_demand -> calculate_end_of_day_costs"
        )
    ).all()

    pd.testing.assert_frame_equal(
        first.frames.portfolio_constraints,
        second.frames.portfolio_constraints,
    )
    pd.testing.assert_frame_equal(first.frames.decisions, second.frames.decisions)
    pd.testing.assert_series_equal(
        first.frames.run_summary["solver_status"],
        second.frames.run_summary["solver_status"],
        check_names=False,
    )
    pd.testing.assert_series_equal(
        first.frames.run_summary["objective_value"],
        second.frames.run_summary["objective_value"],
        check_names=False,
    )
    pd.testing.assert_frame_equal(
        first.frames.optimized_replication_metrics,
        second.frames.optimized_replication_metrics,
    )
    assert first.manifest["actual_row_counts"] == second.manifest["actual_row_counts"]

    reloaded_decisions = pd.read_parquet(first.artifact_paths.decisions)
    reloaded_manifest = json.loads(
        first.artifact_paths.manifest.read_text(encoding="utf-8")
    )
    pd.testing.assert_frame_equal(reloaded_decisions, decisions)
    assert reloaded_manifest["actual_row_counts"] == actual


def _assert_common_demand_paths(
    *,
    optimized: pd.DataFrame,
    unconstrained: pd.DataFrame,
) -> None:
    left = optimized.rename(
        columns={
            "source_policy": "policy",
            "source_forecast_model": "forecast_model",
            "total_demand": "optimized_total_demand",
        }
    )
    merged = left.merge(
        unconstrained[
            [
                "unique_id",
                "cutoff",
                "policy",
                "forecast_model",
                "replication",
                "total_demand",
            ]
        ],
        on=["unique_id", "cutoff", "policy", "forecast_model", "replication"],
        how="left",
        validate="many_to_one",
    )
    assert merged["total_demand"].notna().all()
    assert (merged["optimized_total_demand"] == merged["total_demand"]).all()


def _assert_common_lead_time_paths(
    *,
    decisions: pd.DataFrame,
    lead_time_draws: pd.DataFrame,
) -> None:
    merged = decisions.merge(
        lead_time_draws[
            [
                "unique_id",
                "cutoff",
                "replication",
                "review_event_index",
                "lead_time_days",
            ]
        ],
        on=["unique_id", "cutoff", "replication", "review_event_index"],
        how="left",
        suffixes=("_decision", "_draw"),
        validate="many_to_one",
    )
    assert merged["lead_time_days_draw"].notna().all()
    assert (merged["lead_time_days_decision"] == merged["lead_time_days_draw"]).all()


def _checksums(*roots: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(item for item in root.rglob("*") if item.is_file()):
            hashes[str(path.relative_to(root.parent))] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    return hashes


def _all_paths_relative(paths: dict[str, str]) -> bool:
    return all(not Path(path).is_absolute() for path in paths.values())


def _write_source_artifacts(
    config: StockPilotConfig,
    artifact_root: Path,
) -> None:
    processed_dir = Path(config.dataset.processed_output_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    _observations().to_parquet(
        processed_dir / "optimization_integration_observations.parquet",
        index=False,
    )
    _series_metadata().to_parquet(
        processed_dir / "optimization_integration_series_metadata.parquet",
        index=False,
    )
    candidate_paths = candidate_artifact_paths(
        config.dataset.output_filename_prefix,
        artifact_root=artifact_root,
    )
    probabilistic_paths = probabilistic_artifact_paths(
        config.dataset.output_filename_prefix,
        artifact_root=artifact_root,
    )
    for path in (
        candidate_paths.forecasts,
        candidate_paths.metrics_parquet,
        probabilistic_paths.forecasts,
        probabilistic_paths.interval_metrics_parquet,
        probabilistic_paths.manifest,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
    _forecast_rows(include_intervals=False).to_parquet(
        candidate_paths.forecasts,
        index=False,
    )
    _candidate_metrics().to_parquet(candidate_paths.metrics_parquet, index=False)
    _forecast_rows(include_intervals=True).to_parquet(
        probabilistic_paths.forecasts,
        index=False,
    )
    _interval_metrics().to_parquet(
        probabilistic_paths.interval_metrics_parquet,
        index=False,
    )
    probabilistic_paths.manifest.write_text(
        (
            '{"final_holdout_start":"2020-01-13",'
            '"final_holdout_end":"2020-01-16",'
            '"final_holdout_untouched":true}'
        ),
        encoding="utf-8",
    )


def _config(tmp_path: Path) -> StockPilotConfig:
    return StockPilotConfig.model_validate(
        {
            "random_seed": 42,
            "dataset": {
                "raw_calendar_path": "data/raw/calendar.csv",
                "raw_price_path": "data/raw/sell_prices.csv",
                "raw_sales_path": "data/raw/sales_train_evaluation.csv",
                "processed_output_dir": str(tmp_path / "data" / "processed"),
                "max_series": 2,
                "sampling_strategy": "first",
                "output_filename_prefix": "optimization_integration",
                "raw_files": [
                    "calendar.csv",
                    "sell_prices.csv",
                    "sales_train_evaluation.csv",
                ],
            },
            "forecasting": {
                "horizon": 4,
                "seasonal_naive_periods": [2],
                "prediction_interval_levels": [0.80, 0.95],
                "price_feature_scenario": "carried_forward",
                "autoets_enabled": True,
                "lightgbm_enabled": True,
            },
            "validation": {
                "rolling_windows": 1,
                "rolling_step_size": 4,
                "final_holdout_days": 4,
            },
            "uncertainty": {
                "enabled": True,
                "method": "symmetric_split_conformal",
                "nominal_levels": [0.80, 0.95],
                "calibration_windows": 1,
                "calibration_horizon": 4,
                "calibration_step_size": 4,
                "residual_grouping": ["model", "horizon_step"],
                "minimum_residual_count": 1,
                "insufficient_residual_policy": "model_pooled_fallback",
                "lower_bound": 0,
                "quantile_method": "higher",
            },
            "synthetic_logistics": {
                "enabled": False,
                "scenario_name": "integration",
                "scenario_version": "integration-v1",
                "service_mode": "lost_sales",
                "synthetic_lead_time_mean_days": 2,
                "synthetic_lead_time_std_days": 1,
                "synthetic_initial_on_hand_inventory_days": 1,
                "synthetic_units_on_order_days": 0,
                "synthetic_backorders_units": 0,
                "synthetic_holding_cost_per_unit_day": 0.01,
                "synthetic_stockout_cost_per_unit": 1,
                "synthetic_fixed_order_cost": 5,
                "synthetic_purchase_cost_multiplier": 0.5,
                "synthetic_minimum_order_quantity": 1,
                "synthetic_case_pack_size": 1,
                "synthetic_supplier_capacity_units": 100,
                "synthetic_purchasing_budget": 100,
                "synthetic_warehouse_capacity_units": 100,
            },
            "inventory": {
                "enabled": True,
                "review_period_days": 2,
                "default_service_mode": "lost_sales",
                "policies": [
                    "historical_average",
                    "point_forecast",
                    "probabilistic_forecast",
                ],
            },
            "inventory_simulation": {
                "enabled": True,
                "service_mode": "lost_sales",
                "review_period_days": 2,
                "historical_lookback_days": 4,
                "target_service_level": 0.95,
                "probabilistic_interval_level": 0.95,
                "simulation_replications": 2,
                "simulation_horizon_days": 4,
                "event_order": [
                    "receive_arrivals",
                    "review_and_order",
                    "realize_demand",
                    "calculate_end_of_day_costs",
                ],
                "common_random_numbers": True,
                "include_purchase_cost_in_primary_total": False,
                "representative_trace_replication": 0,
                "lead_time_mean_days_min": 1,
                "lead_time_mean_days_max": 2,
                "lead_time_std_days_min": 0.5,
                "lead_time_std_days_max": 1,
                "holding_cost_per_unit_day_min": 0.01,
                "holding_cost_per_unit_day_max": 0.01,
                "stockout_cost_per_unit_min": 1,
                "stockout_cost_per_unit_max": 5,
                "fixed_order_cost_min": 0,
                "fixed_order_cost_max": 0,
                "purchase_cost_multiplier_min": 0.5,
                "purchase_cost_multiplier_max": 0.5,
                "case_pack_size_choices": [1, 2],
                "minimum_order_quantity_multiplier_choices": [1],
                "supplier_capacity_multiplier_min": 1,
                "supplier_capacity_multiplier_max": 2,
            },
            "optimization": {
                "enabled": True,
                "solver": "cp_sat",
                "source_policy_models": [
                    {
                        "policy": "historical_average",
                        "forecast_model": "historical_benchmark",
                    },
                    {
                        "policy": "point_forecast",
                        "forecast_model": "lightgbm_global",
                    },
                    {
                        "policy": "probabilistic_forecast",
                        "forecast_model": "lightgbm_global",
                    },
                ],
                "constraint_scenarios": {
                    "nonbinding": {
                        "review_budget_ratio": 2.0,
                        "receiving_capacity_ratio": 2.0,
                    },
                    "balanced": {
                        "review_budget_ratio": 0.80,
                        "receiving_capacity_ratio": 0.80,
                    },
                    "tight": {
                        "review_budget_ratio": 0.55,
                        "receiving_capacity_ratio": 0.60,
                    },
                },
                "minimum_review_budget": 1.0,
                "minimum_receiving_capacity_units": 1,
                "cost_scale": 10000,
                "solver_time_limit_seconds": 1.0,
                "solver_workers": 1,
                "purchase_value_objective_weight": 0.0,
                "excess_inventory_penalty_enabled": True,
                "urgency_weight_enabled": True,
            },
            "application": {
                "title": "Integration",
                "status": "integration",
                "required_raw_files": [
                    "calendar.csv",
                    "sell_prices.csv",
                    "sales_train_evaluation.csv",
                ],
                "load_full_raw_data": False,
            },
        }
    )


def _observations() -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for unique_id, y_values, price in (
        ("item_1__store_1", [1, 2, 1, 3, 2, 1, 2, 4, 2, 0, 5, 1], 10.0),
        ("item_2__store_1", [3, 1, 4, 2, 3, 2, 3, 5, 4, 4, 0, 2], 8.0),
    ):
        for date, y in zip(
            pd.date_range("2020-01-01", periods=12, freq="D"),
            y_values,
            strict=True,
        ):
            item_id = unique_id.split("__")[0]
            records.append(
                {
                    "unique_id": unique_id,
                    "ds": date,
                    "y": y,
                    "item_id": item_id,
                    "dept_id": "dept_1",
                    "cat_id": "cat_1",
                    "store_id": "store_1",
                    "state_id": "ST",
                    "sell_price": price,
                    "is_price_available": True,
                }
            )
    return pd.DataFrame(records)


def _series_metadata() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unique_id": ["item_1__store_1", "item_2__store_1"],
            "item_id": ["item_1", "item_2"],
            "dept_id": ["dept_1", "dept_1"],
            "cat_id": ["cat_1", "cat_1"],
            "store_id": ["store_1", "store_1"],
            "state_id": ["ST", "ST"],
            "mean_daily_demand": [2.0, 3.0],
        }
    )


def _forecast_rows(*, include_intervals: bool) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    models = [
        "last_value",
        "seasonal_naive_7",
        "seasonal_naive_28",
        "autoets_7",
        "lightgbm_global",
    ]
    series = (
        ("item_1__store_1", "item_1", [2, 0, 5, 1], 2.0),
        ("item_2__store_1", "item_2", [4, 4, 0, 2], 3.0),
    )
    for unique_id, item_id, actuals, prediction in series:
        for model in models:
            for step, date in enumerate(
                pd.date_range("2020-01-09", periods=4, freq="D"),
                start=1,
            ):
                row: dict[str, object] = {
                    "unique_id": unique_id,
                    "ds": date,
                    "cutoff": pd.Timestamp("2020-01-08"),
                    "validation_window": 1,
                    "horizon_step": step,
                    "model": model,
                    "prediction": prediction,
                    "y": actuals[step - 1],
                    "item_id": item_id,
                    "dept_id": "dept_1",
                    "cat_id": "cat_1",
                    "store_id": "store_1",
                    "state_id": "ST",
                    "demand_volume_segment": "medium",
                    "is_intermittent": False,
                }
                if include_intervals:
                    row.update(
                        {
                            "upper_80": prediction + 1.0,
                            "upper_95": prediction + 2.0,
                        }
                    )
                records.append(row)
    return pd.DataFrame(records)


def _candidate_metrics() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "aggregation_level": ["overall"],
            "model": ["last_value"],
            "wape": [0.5],
            "observation_count": [8],
        }
    )


def _interval_metrics() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "aggregation_level": ["overall"],
            "model": ["last_value"],
            "nominal_level": [0.95],
            "empirical_coverage": [1.0],
        }
    )
