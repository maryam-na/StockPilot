from pathlib import Path

import pandas as pd
import pytest

from stockpilot.config import StockPilotConfig
from stockpilot.inventory.analysis import (
    InventoryAnalysisError,
    compute_micro_macro_metrics,
    compute_pareto_frontiers,
    compute_policy_sensitivity,
    compute_service_target_analysis,
    inventory_analysis_artifact_paths,
    sensitivity_order_up_to,
    validate_final_holdout_exclusion,
)
from stockpilot.inventory.sensitivity_summary import (
    build_sensitivity_summary,
    lowest_cost_by_model_and_target,
    macro_micro_fill_rate_flags,
    marginal_cost_per_fill_rate_point,
    multiobjective_pareto,
    overall_lowest_cost_at_target,
)


def test_micro_fill_rate_is_calculated_from_components() -> None:
    summary = _macro_micro_summary()
    replications = _macro_micro_replications()
    metrics = compute_micro_macro_metrics(replications, summary)

    overall = metrics.loc[metrics["aggregation_level"] == "policy_model"].iloc[0]

    assert overall["micro_total_demand"] == 100
    assert overall["micro_total_fulfilled_demand"] == 90
    assert overall["micro_fill_rate"] == pytest.approx(0.9)


def test_macro_and_micro_fill_rates_are_distinct() -> None:
    summary = _macro_micro_summary()
    replications = _macro_micro_replications()
    metrics = compute_micro_macro_metrics(replications, summary)

    overall = metrics.loc[metrics["aggregation_level"] == "policy_model"].iloc[0]

    assert overall["macro_mean_series_fill_rate"] == pytest.approx(0.5)
    assert overall["micro_fill_rate"] == pytest.approx(0.9)


def test_service_target_attainment_percentages_are_component_rates() -> None:
    summary = _service_target_summary()
    replications = _service_target_replications()

    result = compute_service_target_analysis(
        replications,
        summary,
        target_service_level=0.95,
    ).iloc[0]

    assert result["series_cutoff_fill_rate_attainment_rate"] == pytest.approx(0.5)
    assert result["series_cutoff_fill_rate_attainment_percentage"] == pytest.approx(50)
    assert result["replication_fill_rate_attainment_rate"] == pytest.approx(0.25)
    assert result["replication_fill_rate_attainment_percentage"] == pytest.approx(25)


def test_pareto_dominance_identifies_dominated_combinations() -> None:
    micro_macro = _pareto_metrics(
        [
            ("cheap_good", "model_a", 10, 0.95, 100, 0.95, 5, 10),
            ("costly_worse", "model_b", 12, 0.90, 120, 0.90, 8, 12),
        ]
    )
    service_target = _pareto_service_target(micro_macro)

    result = compute_pareto_frontiers(micro_macro, service_target)
    macro_frontier = result.loc[
        result["frontier_name"] == "macro_fill_rate_vs_mean_operating_cost"
    ]
    dominated = macro_frontier.loc[macro_frontier["policy"] == "costly_worse"].iloc[0]

    assert not bool(dominated["is_pareto_efficient"])
    assert dominated["dominated_by_policy"] == "cheap_good"


def test_pareto_equal_metrics_remain_efficient() -> None:
    micro_macro = _pareto_metrics(
        [
            ("policy_a", "model_a", 10, 0.95, 100, 0.95, 5, 10),
            ("policy_b", "model_b", 10, 0.95, 100, 0.95, 5, 10),
        ]
    )
    service_target = _pareto_service_target(micro_macro)

    result = compute_pareto_frontiers(micro_macro, service_target)
    macro_frontier = result.loc[
        result["frontier_name"] == "macro_fill_rate_vs_mean_operating_cost"
    ]

    assert macro_frontier["is_pareto_efficient"].all()


def test_sensitivity_multiplier_endpoints() -> None:
    forecasts = pd.DataFrame(
        {
            "ds": pd.date_range("2020-01-01", periods=2, freq="D"),
            "prediction": [10.0, 10.0],
            "upper_80": [20.0, 30.0],
        }
    )

    point = sensitivity_order_up_to(
        forecasts=forecasts,
        review_date=pd.Timestamp("2020-01-01"),
        protection_period_days=2,
        interval_level=0.80,
        multiplier=0.0,
    )
    upper = sensitivity_order_up_to(
        forecasts=forecasts,
        review_date=pd.Timestamp("2020-01-01"),
        protection_period_days=2,
        interval_level=0.80,
        multiplier=1.0,
    )
    midpoint = sensitivity_order_up_to(
        forecasts=forecasts,
        review_date=pd.Timestamp("2020-01-01"),
        protection_period_days=2,
        interval_level=0.80,
        multiplier=0.5,
    )

    assert point["order_up_to_level"] == pytest.approx(20)
    assert upper["order_up_to_level"] == pytest.approx(50)
    assert midpoint["order_up_to_level"] == pytest.approx(35)


def test_sensitivity_uses_common_random_numbers() -> None:
    result = compute_policy_sensitivity(
        scenarios=_sensitivity_scenarios(),
        lead_time_draws=_sensitivity_lead_time_draws(),
        probabilistic_forecasts=_sensitivity_forecasts(),
        config=_small_config(),
        interval_levels=(0.80,),
        multipliers=(0.0, 1.0),
    )

    assert result["common_random_numbers"].all()
    assert result["lead_time_path_signature_count"].eq(1).all()
    assert result["lead_time_path_signature"].nunique() == 1


def test_sensitivity_results_are_deterministic() -> None:
    args = {
        "scenarios": _sensitivity_scenarios(),
        "lead_time_draws": _sensitivity_lead_time_draws(),
        "probabilistic_forecasts": _sensitivity_forecasts(),
        "config": _small_config(),
        "interval_levels": (0.80,),
        "multipliers": (0.0, 0.5, 1.0),
    }

    first = compute_policy_sensitivity(**args)
    second = compute_policy_sensitivity(**args)

    pd.testing.assert_frame_equal(first, second)


def test_final_holdout_exclusion_rejects_holdout_forecasts() -> None:
    forecasts = _sensitivity_forecasts()
    forecasts.loc[0, "ds"] = pd.Timestamp("2020-01-13")

    with pytest.raises(InventoryAnalysisError, match="final holdout"):
        validate_final_holdout_exclusion(
            replication_metrics=pd.DataFrame({"final_holdout_used": [False]}),
            probabilistic_forecasts=forecasts,
            inventory_manifest={
                "final_holdout_start": "2020-01-13",
                "final_holdout_end": "2020-01-16",
            },
        )


def test_analysis_artifact_paths_and_writer_stay_under_artifacts(
    tmp_path: Path,
) -> None:
    paths = inventory_analysis_artifact_paths(
        "unit",
        artifact_root=tmp_path / "artifacts",
    )

    assert "artifacts/inventory" in str(paths.micro_macro_metrics)


def test_sensitivity_summary_lowest_cost_by_model_targets() -> None:
    result = lowest_cost_by_model_and_target(
        _summary_sensitivity_rows(),
        target_thresholds=(0.90, 0.95, 0.97),
    )

    model_a_90 = _find_target(result, "model_a", 0.90)
    model_a_95 = _find_target(result, "model_a", 0.95)
    model_b_97 = _find_target(result, "model_b", 0.97)

    assert model_a_90["service_multiplier"] == pytest.approx(0.25)
    assert model_a_95["service_multiplier"] == pytest.approx(0.50)
    assert model_b_97["feasible"] is False


def test_sensitivity_summary_marginal_cost_per_fill_point() -> None:
    result = marginal_cost_per_fill_rate_point(_summary_sensitivity_rows())
    first_step = result[0]

    assert first_step["from_service_multiplier"] == pytest.approx(0.0)
    assert first_step["to_service_multiplier"] == pytest.approx(0.25)
    assert first_step["delta_fill_rate_percentage_points"] == pytest.approx(2.0)
    assert first_step[
        "marginal_operating_cost_per_fill_rate_percentage_point"
    ] == pytest.approx(5.0)


def test_sensitivity_summary_multiobjective_pareto() -> None:
    result = multiobjective_pareto(_summary_sensitivity_rows())

    dominated = {
        (
            row["forecast_model"],
            row["interval_level"],
            row["service_multiplier"],
        )
        for row in result["dominated_combinations"]
    }
    efficient = {
        (
            row["forecast_model"],
            row["interval_level"],
            row["service_multiplier"],
        )
        for row in result["efficient_combinations"]
    }

    assert ("model_b", 0.8, 0.0) in dominated
    assert ("model_a", 0.8, 0.25) in efficient
    assert ("model_b", 0.8, 0.5) in efficient


def test_sensitivity_summary_equal_metrics_remain_pareto_efficient() -> None:
    rows = pd.concat(
        [
            _summary_sensitivity_row(
                "model_a",
                interval_level=0.8,
                multiplier=0.0,
                micro_fill=0.95,
                macro_fill=0.95,
                cost=100,
                lost=10,
                purchase=50,
            ),
            _summary_sensitivity_row(
                "model_b",
                interval_level=0.8,
                multiplier=0.0,
                micro_fill=0.95,
                macro_fill=0.95,
                cost=100,
                lost=10,
                purchase=50,
            ),
        ],
        ignore_index=True,
    )

    result = multiobjective_pareto(rows)

    assert result["efficient_count"] == 2
    assert result["dominated_count"] == 0


def test_sensitivity_summary_overall_lowest_cost_at_95() -> None:
    result = overall_lowest_cost_at_target(_summary_sensitivity_rows(), target=0.95)

    assert result["feasible"] is True
    assert result["forecast_model"] == "model_b"
    assert result["service_multiplier"] == pytest.approx(0.5)
    assert result["total_operating_cost"] == pytest.approx(115)


def test_sensitivity_summary_macro_micro_material_flags() -> None:
    result = macro_micro_fill_rate_flags(
        _summary_sensitivity_rows(),
        material_difference_threshold=0.02,
    )

    assert result["material_difference_count"] == 3
    assert result["flagged_combinations"][0]["difference_percentage_points"] >= 2.0


def test_sensitivity_summary_builds_qualified_payload() -> None:
    result = build_sensitivity_summary(
        _summary_sensitivity_rows(),
        source_artifact_path=(
            "artifacts/inventory/m5_portfolio_policy_sensitivity.parquet"
        ),
        expected_combination_count=None,
    )

    assert result["combination_count"] == 6
    assert result["validations"]["final_holdout_used"] is False
    assert result["validations"]["any_conformal_coverage_claim"] is False
    assert "The final holdout was not used." in result["qualifications"]


def _macro_micro_summary() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unique_id": ["high_volume", "low_volume"],
            "cutoff": [pd.Timestamp("2020-01-08"), pd.Timestamp("2020-01-08")],
            "policy": ["policy_a", "policy_a"],
            "forecast_model": ["model_a", "model_a"],
            "demand_volume_segment": ["high", "low"],
            "is_intermittent": [False, True],
            "fill_rate_mean": [1.0, 0.0],
            "cycle_service_level_mean": [1.0, 0.0],
            "total_operating_cost_mean": [5.0, 15.0],
            "avg_on_hand_mean": [3.0, 1.0],
        }
    )


def _macro_micro_replications() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unique_id": ["high_volume", "low_volume"],
            "cutoff": [pd.Timestamp("2020-01-08"), pd.Timestamp("2020-01-08")],
            "policy": ["policy_a", "policy_a"],
            "forecast_model": ["model_a", "model_a"],
            "demand_volume_segment": ["high", "low"],
            "is_intermittent": [False, True],
            "total_demand": [90, 10],
            "fulfilled_demand": [90, 0],
            "lost_units": [0, 10],
            "fill_rate": [1.0, 0.0],
            "cycle_service_level": [1.0, 0.0],
            "holding_cost": [2.0, 1.0],
            "stockout_cost": [0.0, 10.0],
            "ordering_cost": [3.0, 4.0],
            "total_operating_cost": [5.0, 15.0],
            "total_ordered_units": [90, 0],
            "purchase_value": [45.0, 0.0],
            "avg_on_hand": [3.0, 1.0],
        }
    )


def _service_target_summary() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unique_id": ["series_a", "series_b"],
            "cutoff": [pd.Timestamp("2020-01-08"), pd.Timestamp("2020-01-08")],
            "policy": ["policy_a", "policy_a"],
            "forecast_model": ["model_a", "model_a"],
            "fill_rate_mean": [0.96, 0.94],
            "cycle_service_level_mean": [1.0, 0.5],
            "total_operating_cost_mean": [5.0, 6.0],
            "avg_on_hand_mean": [2.0, 3.0],
        }
    )


def _service_target_replications() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unique_id": ["series_a", "series_a", "series_b", "series_b"],
            "cutoff": pd.Timestamp("2020-01-08"),
            "policy": "policy_a",
            "forecast_model": "model_a",
            "total_demand": [10, 10, 10, 10],
            "fulfilled_demand": [10, 9, 9, 9],
            "lost_units": [0, 1, 1, 1],
            "fill_rate": [1.0, 0.9, 0.9, 0.9],
            "cycle_service_level": [1.0, 0.0, 0.0, 0.0],
            "holding_cost": [1.0, 1.0, 1.0, 1.0],
            "stockout_cost": [0.0, 1.0, 1.0, 1.0],
            "ordering_cost": [1.0, 1.0, 1.0, 1.0],
            "total_operating_cost": [2.0, 3.0, 3.0, 3.0],
            "total_ordered_units": [10, 9, 9, 9],
            "purchase_value": [5.0, 4.5, 4.5, 4.5],
        }
    )


def _summary_sensitivity_rows() -> pd.DataFrame:
    return pd.concat(
        [
            _summary_sensitivity_row(
                "model_a",
                interval_level=0.8,
                multiplier=0.0,
                micro_fill=0.89,
                macro_fill=0.91,
                cost=100,
                lost=30,
                purchase=50,
            ),
            _summary_sensitivity_row(
                "model_a",
                interval_level=0.8,
                multiplier=0.25,
                micro_fill=0.91,
                macro_fill=0.93,
                cost=110,
                lost=20,
                purchase=55,
            ),
            _summary_sensitivity_row(
                "model_a",
                interval_level=0.8,
                multiplier=0.5,
                micro_fill=0.95,
                macro_fill=0.96,
                cost=130,
                lost=10,
                purchase=70,
            ),
            _summary_sensitivity_row(
                "model_b",
                interval_level=0.8,
                multiplier=0.0,
                micro_fill=0.89,
                macro_fill=0.89,
                cost=120,
                lost=35,
                purchase=80,
            ),
            _summary_sensitivity_row(
                "model_b",
                interval_level=0.8,
                multiplier=0.25,
                micro_fill=0.92,
                macro_fill=0.93,
                cost=118,
                lost=25,
                purchase=75,
            ),
            _summary_sensitivity_row(
                "model_b",
                interval_level=0.8,
                multiplier=0.5,
                micro_fill=0.95,
                macro_fill=0.98,
                cost=115,
                lost=22,
                purchase=90,
            ),
        ],
        ignore_index=True,
    )


def _summary_sensitivity_row(
    forecast_model: str,
    *,
    interval_level: float,
    multiplier: float,
    micro_fill: float,
    macro_fill: float,
    cost: float,
    lost: float,
    purchase: float,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "policy": ["probabilistic_sensitivity"],
            "forecast_model": [forecast_model],
            "interval_level": [interval_level],
            "service_multiplier": [multiplier],
            "macro_fill_rate": [macro_fill],
            "macro_cycle_service_level": [macro_fill],
            "macro_mean_operating_cost": [cost],
            "macro_mean_avg_inventory": [5.0],
            "micro_fill_rate": [micro_fill],
            "total_lost_units": [lost],
            "total_operating_cost": [cost],
            "total_holding_cost": [10.0],
            "total_stockout_cost": [20.0],
            "total_ordering_cost": [30.0],
            "total_ordered_units": [100.0],
            "total_purchase_value": [purchase],
            "replication_fill_rate_attainment_rate": [0.5],
            "fill_rate_p05": [0.5],
            "fill_rate_median": [0.9],
            "fill_rate_p95": [1.0],
            "is_point_forecast_endpoint": [multiplier == 0.0],
            "is_upper_interval_endpoint": [multiplier == 1.0],
            "common_random_numbers": [True],
            "lead_time_path_signature": ["signature"],
            "lead_time_path_signature_count": [1],
            "conformal_coverage_claim": [False],
            "final_holdout_used": [False],
        }
    )


def _find_target(
    records: list[dict[str, object]],
    forecast_model: str,
    target: float,
) -> dict[str, object]:
    for record in records:
        if record["forecast_model"] == forecast_model and record[
            "target_micro_fill_rate"
        ] == pytest.approx(target):
            return record
    raise AssertionError(f"Missing target record: {forecast_model} {target}")


def _pareto_metrics(
    rows: list[tuple[str, str, float, float, float, float, float, float]],
) -> pd.DataFrame:
    records = []
    for (
        policy,
        model,
        macro_cost,
        macro_fill,
        total_cost,
        micro_fill,
        lost,
        avg,
    ) in rows:
        records.append(
            {
                "aggregation_level": "policy_model",
                "policy": policy,
                "forecast_model": model,
                "cutoff": pd.NaT,
                "series_cutoff_count": 1,
                "macro_mean_series_fill_rate": macro_fill,
                "macro_mean_series_cycle_service_level": macro_fill,
                "macro_mean_series_operating_cost": macro_cost,
                "macro_mean_series_avg_inventory": avg,
                "replication_count": 1,
                "micro_total_demand": 100.0,
                "micro_total_fulfilled_demand": 100.0 * micro_fill,
                "micro_fill_rate": micro_fill,
                "micro_total_lost_units": lost,
                "micro_total_operating_cost": total_cost,
                "micro_total_holding_cost": macro_cost,
                "micro_total_stockout_cost": lost,
                "micro_total_ordering_cost": 1.0,
                "micro_total_ordered_units": 10.0,
                "micro_total_purchase_value": 20.0,
            }
        )
    return pd.DataFrame(records)


def _pareto_service_target(micro_macro: pd.DataFrame) -> pd.DataFrame:
    return micro_macro[
        [
            "policy",
            "forecast_model",
        ]
    ].assign(
        series_cutoff_fill_rate_attainment_rate=1.0,
        replication_fill_rate_attainment_rate=1.0,
    )


def _sensitivity_scenarios() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unique_id": ["series_a"],
            "cutoff": [pd.Timestamp("2020-01-08")],
            "validation_window": [1],
            "initial_on_hand": [0],
            "initial_units_on_order": [0],
            "lead_time_mean_days": [1.0],
            "protection_period_days": [2.0],
            "minimum_order_quantity": [1],
            "case_pack_size": [1],
            "supplier_capacity_per_order": [100],
            "fixed_order_cost": [1.0],
            "purchase_cost_per_unit": [2.0],
            "holding_cost_per_unit_day": [0.1],
            "stockout_cost_per_unit": [5.0],
        }
    )


def _sensitivity_lead_time_draws() -> pd.DataFrame:
    records = []
    for replication in range(2):
        for event_index in range(2):
            records.append(
                {
                    "unique_id": "series_a",
                    "cutoff": pd.Timestamp("2020-01-08"),
                    "replication": replication,
                    "review_event_index": event_index,
                    "lead_time_days": 1,
                }
            )
    return pd.DataFrame(records)


def _sensitivity_forecasts() -> pd.DataFrame:
    records: list[dict[str, object]] = []
    models = [
        "last_value",
        "seasonal_naive_7",
        "seasonal_naive_28",
        "autoets_7",
        "lightgbm_global",
    ]
    for model in models:
        for step, date in enumerate(pd.date_range("2020-01-09", periods=4), start=1):
            records.append(
                {
                    "unique_id": "series_a",
                    "cutoff": pd.Timestamp("2020-01-08"),
                    "validation_window": 1,
                    "horizon_step": step,
                    "ds": date,
                    "model": model,
                    "prediction": 1.0,
                    "upper_80": 3.0,
                    "upper_95": 4.0,
                    "y": [2, 0, 4, 1][step - 1],
                    "demand_volume_segment": "medium",
                    "is_intermittent": False,
                }
            )
    return pd.DataFrame(records)


def _small_config() -> StockPilotConfig:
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
                "output_filename_prefix": "unit_policy_analysis",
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
