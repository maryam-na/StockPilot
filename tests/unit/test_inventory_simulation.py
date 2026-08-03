import json
from pathlib import Path

import pandas as pd
import pytest

from stockpilot.config import StockPilotConfig
from stockpilot.inventory.artifacts import write_inventory_artifacts
from stockpilot.inventory.comparison import build_inventory_comparison
from stockpilot.inventory.metrics import summarize_replication_metrics
from stockpilot.inventory.models import FORECAST_MODELS
from stockpilot.inventory.ordering import order_quantity_diagnostics
from stockpilot.inventory.policies import calculate_order_up_to_level
from stockpilot.inventory.simulator import run_lost_sales_simulation
from stockpilot.logistics.scenarios import (
    build_lead_time_draws,
    build_logistics_scenarios,
)
from stockpilot.logistics.seeds import stable_seed
from stockpilot.logistics.validation import (
    InventoryInputError,
    validate_inventory_source_artifacts,
)


def test_stable_seed_is_deterministic_and_not_python_hash() -> None:
    first = stable_seed(42, "series_a", "2020-01-08")
    second = stable_seed(42, "series_a", "2020-01-08")
    different = stable_seed(42, "series_b", "2020-01-08")

    assert first == second
    assert first != different
    assert 0 <= first < 2**32


def test_order_quantity_diagnostics_apply_moq_case_pack_and_capacity() -> None:
    diagnostics = order_quantity_diagnostics(
        7.2,
        minimum_order_quantity=10,
        case_pack_size=6,
        supplier_capacity_per_order=20,
    )

    assert diagnostics["nonnegative_order_quantity"] == 8
    assert diagnostics["moq_adjusted_order_quantity"] == 10
    assert diagnostics["case_pack_adjusted_order_quantity"] == 12
    assert diagnostics["final_order_quantity"] == 12
    assert diagnostics["capacity_constrained_units"] == 0

    capped = order_quantity_diagnostics(
        28,
        minimum_order_quantity=10,
        case_pack_size=6,
        supplier_capacity_per_order=20,
    )
    assert capped["case_pack_adjusted_order_quantity"] == 30
    assert capped["final_order_quantity"] == 20
    assert capped["capacity_constrained_units"] == 10


def test_validate_inventory_inputs_rejects_final_holdout_leakage() -> None:
    config = _small_config()
    observations = _observations()
    candidate = _forecast_rows(include_intervals=False)
    probabilistic = _forecast_rows(include_intervals=True)
    candidate.loc[0, "ds"] = pd.Timestamp("2020-01-13")
    probabilistic.loc[0, "ds"] = pd.Timestamp("2020-01-13")

    with pytest.raises(InventoryInputError, match="holdout"):
        validate_inventory_source_artifacts(
            observations=observations,
            series_metadata=_series_metadata(observations),
            candidate_forecasts=candidate,
            probabilistic_forecasts=probabilistic,
            candidate_metrics=_candidate_metrics(),
            interval_metrics=_interval_metrics(),
            interval_manifest=_interval_manifest(),
            config=config,
        )


def test_scenarios_use_pre_cutoff_history_and_lead_times_are_common() -> None:
    config = _small_config()
    observations = _observations()
    forecasts = _forecast_rows(include_intervals=True)
    scenarios = build_logistics_scenarios(observations, forecasts, config)
    lead_time_draws = build_lead_time_draws(scenarios, config)
    repeated_scenarios = build_logistics_scenarios(observations, forecasts, config)
    repeated_draws = build_lead_time_draws(repeated_scenarios, config)

    pd.testing.assert_frame_equal(scenarios, repeated_scenarios)
    pd.testing.assert_frame_equal(lead_time_draws, repeated_draws)
    assert scenarios["initial_backorders"].eq(0).all()
    assert scenarios["initial_on_hand"].ge(0).all()
    assert scenarios["initial_on_hand"].lt(100).all()
    assert lead_time_draws["lead_time_days"].ge(1).all()
    assert lead_time_draws.columns.intersection(["policy", "forecast_model"]).empty


def test_probabilistic_policy_records_truncation_and_joint_interval_warning() -> None:
    config = _small_config()
    observations = _observations()
    forecasts = _forecast_rows(include_intervals=True)
    scenario = build_logistics_scenarios(observations, forecasts, config).iloc[0]
    model_forecasts = forecasts.loc[forecasts["model"] == "last_value"].copy()
    result = calculate_order_up_to_level(
        policy="probabilistic_forecast",
        forecast_model="last_value",
        review_date=pd.Timestamp("2020-01-11"),
        scenario=scenario.to_dict(),
        forecasts=model_forecasts,
        config=config,
    )

    assert result["forecast_truncated"]
    assert result["forecast_missing_days"] > 0
    assert result["prediction_interval_joint_calibration_warning"] is not None


def test_lost_sales_simulation_conserves_units_and_summarizes_metrics() -> None:
    config = _small_config()
    observations = _observations()
    forecasts = _forecast_rows(include_intervals=True)
    scenarios = build_logistics_scenarios(observations, forecasts, config)
    lead_time_draws = build_lead_time_draws(scenarios, config)
    simulation = run_lost_sales_simulation(
        scenarios=scenarios,
        lead_time_draws=lead_time_draws,
        probabilistic_forecasts=forecasts,
        config=config,
    )
    summary = summarize_replication_metrics(simulation.replication_metrics)

    assert len(simulation.replication_metrics) == 22
    assert len(summary) == 11
    assert len(simulation.daily_trace) == 44
    assert len(simulation.replenishment_recommendations) == 22
    trace = simulation.daily_trace
    assert (trace["fulfilled_demand"] + trace["lost_units"]).equals(trace["demand"])
    assert (
        trace["starting_on_hand"] + trace["arrival_units"] - trace["fulfilled_demand"]
    ).equals(trace["ending_on_hand"])
    lead_times_by_review = simulation.replenishment_recommendations.groupby(
        ["unique_id", "cutoff", "review_date"]
    )["lead_time_days"].nunique()
    assert lead_times_by_review.eq(1).all()
    assert summary["fill_rate_mean"].between(0, 1).all()
    assert summary["cycle_service_level_mean"].between(0, 1).all()


def test_zero_demand_fill_rate_and_turnover_are_undefined() -> None:
    config = _small_config()
    observations = _observations()
    observations["y"] = 0
    forecasts = _forecast_rows(include_intervals=True)
    forecasts["y"] = 0
    forecasts["prediction"] = 0.0
    forecasts["upper_80"] = 0.0
    forecasts["upper_95"] = 0.0
    scenarios = build_logistics_scenarios(observations, forecasts, config)
    scenarios["initial_on_hand"] = 0
    lead_time_draws = build_lead_time_draws(scenarios, config)
    simulation = run_lost_sales_simulation(
        scenarios=scenarios,
        lead_time_draws=lead_time_draws,
        probabilistic_forecasts=forecasts,
        config=config,
    )

    assert simulation.replication_metrics["total_demand"].eq(0).all()
    assert simulation.replication_metrics["fill_rate"].isna().all()
    assert simulation.replication_metrics["inventory_turnover"].isna().all()


def test_inventory_artifact_writer_records_manifest_without_absolute_paths(
    tmp_path: Path,
) -> None:
    config = _small_config(prefix="artifact_unit")
    observations = _observations()
    forecasts = _forecast_rows(include_intervals=True)
    scenarios = build_logistics_scenarios(observations, forecasts, config)
    lead_time_draws = build_lead_time_draws(scenarios, config)
    simulation = run_lost_sales_simulation(
        scenarios=scenarios,
        lead_time_draws=lead_time_draws,
        probabilistic_forecasts=forecasts,
        config=config,
    )
    summary = summarize_replication_metrics(simulation.replication_metrics)
    comparison = build_inventory_comparison(summary)
    paths, manifest = write_inventory_artifacts(
        scenarios=scenarios,
        lead_time_draws=lead_time_draws,
        replication_metrics=simulation.replication_metrics,
        summary=summary,
        daily_trace=simulation.daily_trace,
        replenishment_recommendations=simulation.replenishment_recommendations,
        comparison=comparison,
        interval_manifest=_interval_manifest(),
        config=config,
        config_path="unit.yaml",
        artifact_root=tmp_path / "artifacts",
    )

    assert paths.manifest.exists()
    assert manifest["actual_row_counts"]["replication_metrics"] == 22
    assert manifest["actual_row_counts"]["summary"] == 11
    assert manifest["final_holdout_untouched"]
    assert not manifest["optimization_implemented"]
    assert all(
        not Path(path).is_absolute() for path in manifest["output_paths"].values()
    )
    comparison_payload = json.loads(paths.comparison.read_text(encoding="utf-8"))
    assert comparison_payload["benchmark_policy"] == "historical_average"


def _small_config(prefix: str = "unit_inventory") -> StockPilotConfig:
    return StockPilotConfig.model_validate(
        {
            "random_seed": 42,
            "dataset": {
                "raw_calendar_path": "data/raw/calendar.csv",
                "raw_price_path": "data/raw/sell_prices.csv",
                "raw_sales_path": "data/raw/sales_train_evaluation.csv",
                "processed_output_dir": "data/processed",
                "max_series": 1,
                "sampling_strategy": "first",
                "output_filename_prefix": prefix,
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
                "scenario_name": "unit",
                "scenario_version": "unit-v1",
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
                "title": "Unit",
                "status": "unit",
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
    dates = pd.date_range("2020-01-01", periods=13, freq="D")
    demand = [1, 2, 1, 3, 2, 1, 2, 4, 999, 999, 999, 999, 999]
    return pd.DataFrame(
        {
            "unique_id": "item_1__store_1",
            "ds": dates,
            "y": demand,
            "item_id": "item_1",
            "dept_id": "dept_1",
            "cat_id": "cat_1",
            "store_id": "store_1",
            "state_id": "ST",
            "sell_price": 10.0,
            "is_price_available": True,
        }
    )


def _series_metadata(observations: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unique_id": ["item_1__store_1"],
            "item_id": ["item_1"],
            "dept_id": ["dept_1"],
            "cat_id": ["cat_1"],
            "store_id": ["store_1"],
            "state_id": ["ST"],
            "mean_daily_demand": [float(observations["y"].mean())],
        }
    )


def _forecast_rows(*, include_intervals: bool) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    actuals = [2, 0, 5, 1]
    for model in FORECAST_MODELS:
        for horizon_step, (date, actual) in enumerate(
            zip(pd.date_range("2020-01-09", periods=4, freq="D"), actuals, strict=True),
            start=1,
        ):
            record: dict[str, object] = {
                "unique_id": "item_1__store_1",
                "ds": date,
                "cutoff": pd.Timestamp("2020-01-08"),
                "validation_window": 1,
                "horizon_step": horizon_step,
                "model": model,
                "prediction": 2.0,
                "y": actual,
                "item_id": "item_1",
                "dept_id": "dept_1",
                "cat_id": "cat_1",
                "store_id": "store_1",
                "state_id": "ST",
            }
            if include_intervals:
                record.update(
                    {
                        "lower_80": 0.0,
                        "upper_80": 4.0,
                        "lower_95": 0.0,
                        "upper_95": 6.0,
                    }
                )
            records.append(record)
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


def _interval_manifest() -> dict[str, object]:
    return {
        "final_holdout_start": "2020-01-13",
        "final_holdout_end": "2020-01-16",
        "final_holdout_untouched": True,
    }
