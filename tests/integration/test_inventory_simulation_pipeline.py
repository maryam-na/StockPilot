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
from stockpilot.uncertainty.artifacts import probabilistic_artifact_paths


def test_inventory_simulation_pipeline_writes_expected_artifacts(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    artifact_root = tmp_path / "artifacts"
    _write_source_artifacts(config, artifact_root)

    result = run_inventory_simulation_pipeline(
        config,
        "integration.yaml",
        artifact_root=artifact_root,
    )
    first_scenarios = pd.read_parquet(result.artifact_paths.logistics_scenarios)
    first_lead_times = pd.read_parquet(result.artifact_paths.lead_time_draws)
    second = run_inventory_simulation_pipeline(
        config,
        "integration.yaml",
        artifact_root=artifact_root,
    )
    second_scenarios = pd.read_parquet(second.artifact_paths.logistics_scenarios)
    second_lead_times = pd.read_parquet(second.artifact_paths.lead_time_draws)

    assert result.manifest["actual_row_counts"]["replication_metrics"] == 22
    assert result.manifest["actual_row_counts"]["summary"] == 11
    assert result.manifest["actual_row_counts"]["daily_trace"] == 44
    assert result.manifest["actual_row_counts"]["replenishment_recommendations"] == 22
    assert result.manifest["final_holdout_untouched"]
    assert result.manifest["common_random_numbers_confirmed"]
    assert not result.manifest["optimization_implemented"]
    assert all(
        not Path(path).is_absolute()
        for path in result.manifest["output_paths"].values()
    )
    pd.testing.assert_frame_equal(first_scenarios, second_scenarios)
    pd.testing.assert_frame_equal(first_lead_times, second_lead_times)

    analysis = run_inventory_policy_analysis_pipeline(
        config,
        "integration.yaml",
        artifact_root=artifact_root,
    )

    assert analysis.artifact_paths.micro_macro_metrics.exists()
    assert analysis.artifact_paths.service_target_analysis.exists()
    assert analysis.artifact_paths.pareto_frontier.exists()
    assert analysis.artifact_paths.policy_sensitivity.exists()
    assert analysis.artifact_paths.policy_analysis.exists()
    assert len(analysis.analysis.service_target_analysis) == 11
    assert analysis.policy_analysis["final_holdout_untouched"]
    assert not analysis.policy_analysis["or_tools_implemented"]


def _write_source_artifacts(
    config: StockPilotConfig,
    artifact_root: Path,
) -> None:
    processed_dir = Path(config.dataset.processed_output_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    _observations().to_parquet(
        processed_dir / "integration_inventory_observations.parquet",
        index=False,
    )
    _series_metadata().to_parquet(
        processed_dir / "integration_inventory_series_metadata.parquet",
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
                "max_series": 1,
                "sampling_strategy": "first",
                "output_filename_prefix": "integration_inventory",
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
                "stockout_cost_per_unit_max": 1,
                "fixed_order_cost_min": 5,
                "fixed_order_cost_max": 5,
                "purchase_cost_multiplier_min": 0.5,
                "purchase_cost_multiplier_max": 0.5,
                "case_pack_size_choices": [1],
                "minimum_order_quantity_multiplier_choices": [1],
                "supplier_capacity_multiplier_min": 2,
                "supplier_capacity_multiplier_max": 2,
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
    return pd.DataFrame(
        {
            "unique_id": "item_1__store_1",
            "ds": pd.date_range("2020-01-01", periods=12, freq="D"),
            "y": [1, 2, 1, 3, 2, 1, 2, 4, 2, 0, 5, 1],
            "item_id": "item_1",
            "dept_id": "dept_1",
            "cat_id": "cat_1",
            "store_id": "store_1",
            "state_id": "ST",
            "sell_price": 10.0,
            "is_price_available": True,
        }
    )


def _series_metadata() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unique_id": ["item_1__store_1"],
            "item_id": ["item_1"],
            "dept_id": ["dept_1"],
            "cat_id": ["cat_1"],
            "store_id": ["store_1"],
            "state_id": ["ST"],
            "mean_daily_demand": [2.0],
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
    for model in models:
        for step, date in enumerate(
            pd.date_range("2020-01-09", periods=4, freq="D"),
            start=1,
        ):
            row: dict[str, object] = {
                "unique_id": "item_1__store_1",
                "ds": date,
                "cutoff": pd.Timestamp("2020-01-08"),
                "validation_window": 1,
                "horizon_step": step,
                "model": model,
                "prediction": 2.0,
                "y": [2, 0, 5, 1][step - 1],
                "item_id": "item_1",
                "dept_id": "dept_1",
                "cat_id": "cat_1",
                "store_id": "store_1",
                "state_id": "ST",
                "demand_volume_segment": "medium",
                "is_intermittent": False,
            }
            if include_intervals:
                row.update({"upper_80": 4.0, "upper_95": 6.0})
            records.append(row)
    return pd.DataFrame(records)


def _candidate_metrics() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "aggregation_level": ["overall"],
            "model": ["last_value"],
            "wape": [0.5],
            "observation_count": [4],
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
