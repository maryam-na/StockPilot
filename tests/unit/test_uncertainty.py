from pathlib import Path

import pandas as pd
import pytest

from stockpilot.config import (
    ApplicationConfig,
    DatasetConfig,
    ForecastingConfig,
    InventoryConfig,
    InventorySimulationConfig,
    StockPilotConfig,
    SyntheticLogisticsConfig,
    UncertaintyConfig,
    ValidationConfig,
)
from stockpilot.evaluation.windows import ValidationWindow
from stockpilot.uncertainty.calibration import (
    CALIBRATION_SUMMARY_COLUMNS,
    CalibrationError,
    build_calibration_summary,
    build_probabilistic_forecasts,
    generate_calibration_residuals,
    validation_windows_for_probabilistic_backtest,
)
from stockpilot.uncertainty.conformal import (
    add_symmetric_interval_columns,
    finite_sample_conformal_quantile,
)
from stockpilot.uncertainty.metrics import (
    INTERVAL_METRIC_COLUMNS,
    compute_all_interval_metrics,
    compute_interval_group_metrics,
)
from stockpilot.uncertainty.validation import calibration_windows_for_cutoff


def test_finite_sample_conformal_quantile_uses_observed_order_statistic() -> None:
    quantile = finite_sample_conformal_quantile(
        pd.Series([0.0, 1.0, 2.0, 3.0, 4.0]),
        nominal_level=0.8,
    )

    assert quantile.rank == 5
    assert quantile.quantile_probability == 1.0
    assert quantile.value == 4.0


def test_symmetric_intervals_are_ordered_and_preserve_raw_lower() -> None:
    forecasts = _candidate_rows(horizon=2)
    summary = _calibration_summary(q80=1.0, q95=2.0)

    intervals = add_symmetric_interval_columns(
        forecasts,
        summary,
        nominal_levels=(0.8, 0.95),
        lower_bound=0.0,
    )

    assert intervals["prediction"].tolist() == forecasts["prediction"].tolist()
    assert intervals["raw_lower_95"].iloc[0] == pytest.approx(-1.5)
    assert intervals["lower_95"].iloc[0] == 0.0
    assert bool(intervals["lower_bound_was_clipped_95"].iloc[0])
    assert (intervals["lower_80"] <= intervals["prediction"]).all()
    assert (intervals["prediction"] <= intervals["upper_80"]).all()
    assert (intervals["lower_95"] <= intervals["prediction"]).all()
    assert (intervals["prediction"] <= intervals["upper_95"]).all()
    assert (intervals["interval_width_95"] >= intervals["interval_width_80"]).all()


def test_calibration_windows_precede_evaluation_and_final_holdout() -> None:
    date_index = pd.date_range("2020-01-01", periods=30, freq="D")
    evaluation = ValidationWindow(
        validation_window=1,
        cutoff=pd.Timestamp("2020-01-20"),
        validation_start=pd.Timestamp("2020-01-21"),
        validation_end=pd.Timestamp("2020-01-22"),
        final_holdout_start=pd.Timestamp("2020-01-28"),
        final_holdout_end=pd.Timestamp("2020-01-30"),
        horizon=2,
    )
    windows = calibration_windows_for_cutoff(
        date_index,
        evaluation,
        UncertaintyConfig(
            nominal_levels=(0.8, 0.95),
            calibration_windows=2,
            calibration_horizon=2,
            calibration_step_size=2,
            minimum_residual_count=2,
        ),
        max_required_history=1,
    )

    assert [window.cutoff for window in windows] == [
        pd.Timestamp("2020-01-15"),
        pd.Timestamp("2020-01-17"),
    ]
    assert all(window.calibration_end < evaluation.cutoff for window in windows)
    assert all(
        window.calibration_end < evaluation.final_holdout_start for window in windows
    )


def test_calibration_summary_uses_horizon_grouping_and_model_fallback() -> None:
    config = _config(minimum_residual_count=3)
    candidate = _candidate_rows(horizon=2)
    residuals = _residual_rows(
        horizon_one_count=3,
        horizon_two_count=1,
        extra_model_rows=2,
    )

    summary = build_calibration_summary(candidate, residuals, config)
    h1 = summary.loc[
        (summary["horizon_step"] == 1) & (summary["nominal_level"] == 0.8)
    ].iloc[0]
    h2 = summary.loc[
        (summary["horizon_step"] == 2) & (summary["nominal_level"] == 0.8)
    ].iloc[0]

    assert list(summary.columns) == list(CALIBRATION_SUMMARY_COLUMNS)
    assert h1["residual_scope"] == "model_horizon_step"
    assert not bool(h1["fallback_used"])
    assert h1["residual_count"] == 5
    assert h2["residual_scope"] == "model_all_horizon_steps"
    assert bool(h2["fallback_used"])
    assert h2["available_residual_count"] == 1
    assert h2["residual_count"] == 6


def test_insufficient_model_pooled_residuals_fail() -> None:
    with pytest.raises(CalibrationError, match="insufficient pooled residuals"):
        build_calibration_summary(
            _candidate_rows(horizon=2),
            _residual_rows(horizon_one_count=1, horizon_two_count=1),
            _config(minimum_residual_count=5),
        )


def test_probabilistic_forecasts_keep_point_predictions_unchanged() -> None:
    candidate = _candidate_rows(horizon=2)
    intervals = build_probabilistic_forecasts(
        candidate,
        _calibration_summary(q80=1.0, q95=2.0),
        _config(minimum_residual_count=1),
    )

    pd.testing.assert_series_equal(
        candidate["prediction"],
        intervals["prediction"],
        check_names=False,
    )


def test_validation_actual_changes_do_not_change_interval_bounds() -> None:
    candidate = _candidate_rows(horizon=2)
    changed = candidate.copy()
    changed["y"] = [999, 999]
    summary = _calibration_summary(q80=1.0, q95=2.0)

    first = build_probabilistic_forecasts(candidate, summary, _config(1))
    second = build_probabilistic_forecasts(changed, summary, _config(1))

    pd.testing.assert_frame_equal(
        first[["raw_lower_80", "lower_80", "upper_80", "raw_lower_95", "upper_95"]],
        second[["raw_lower_80", "lower_80", "upper_80", "raw_lower_95", "upper_95"]],
    )


def test_final_holdout_actual_changes_do_not_change_calibration_residuals() -> None:
    panel = _small_panel(periods=20)
    config = _config(minimum_residual_count=1)
    windows = validation_windows_for_probabilistic_backtest(panel, config)
    perturbed = panel.copy()
    perturbed.loc[perturbed["ds"] >= windows[0].final_holdout_start, "y"] = 999

    first = generate_calibration_residuals(panel, config, windows)
    second = generate_calibration_residuals(perturbed, config, windows)

    columns = [
        "evaluation_cutoff",
        "calibration_cutoff",
        "ds",
        "model",
        "horizon_step",
        "prediction",
        "y",
        "absolute_residual",
    ]
    pd.testing.assert_frame_equal(first.residuals[columns], second.residuals[columns])


def test_interval_metrics_cover_coverage_gap_width_score_misses_and_clipping() -> None:
    rows = pd.DataFrame(
        {
            "model": ["m"] * 3,
            "validation_window": [1, 1, 1],
            "cutoff": [pd.Timestamp("2020-01-01")] * 3,
            "horizon_step": [1, 2, 3],
            "unique_id": ["a", "a", "a"],
            "store_id": ["CA_1"] * 3,
            "dept_id": ["D"] * 3,
            "cat_id": ["C"] * 3,
            "demand_volume_segment": ["medium"] * 3,
            "is_intermittent": [False] * 3,
            "y": [5.0, 1.0, 10.0],
            "raw_lower_80": [-1.0, 2.0, 0.0],
            "lower_80": [4.0, 2.0, 0.0],
            "upper_80": [6.0, 4.0, 8.0],
            "interval_width_80": [2.0, 2.0, 8.0],
            "lower_bound_was_clipped_80": [True, False, False],
        }
    )

    metrics = compute_interval_group_metrics(rows, 0.8, "overall", ("model",))
    record = metrics.iloc[0]

    assert record["empirical_coverage"] == pytest.approx(1 / 3)
    assert record["coverage_gap"] == pytest.approx((1 / 3) - 0.8)
    assert record["mean_interval_width"] == pytest.approx(4.0)
    assert record["median_interval_width"] == pytest.approx(2.0)
    assert record["interval_score"] == pytest.approx(14.0)
    assert record["lower_miss_rate"] == pytest.approx(1 / 3)
    assert record["upper_miss_rate"] == pytest.approx(1 / 3)
    assert record["lower_bound_clipping_rate"] == pytest.approx(1 / 3)


def test_interval_metrics_schema() -> None:
    candidate = _candidate_rows(horizon=2)
    probabilistic = build_probabilistic_forecasts(
        candidate,
        _calibration_summary(q80=1.0, q95=2.0),
        _config(1),
    )
    metrics = compute_all_interval_metrics(probabilistic, (0.8, 0.95))

    assert list(metrics.columns) == list(INTERVAL_METRIC_COLUMNS)
    assert {"overall", "horizon_step", "intermittent_status"} <= set(
        metrics["aggregation_level"]
    )


def test_interval_artifact_loaders_read_precomputed_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from stockpilot.ui.artifact_loader import (
        load_calibration_summary,
        load_interval_diagnostics,
        load_interval_metrics_parquet,
        load_interval_metrics_summary,
        load_probabilistic_manifest,
    )

    artifact_root = tmp_path / "artifacts"
    eval_dir = artifact_root / "evaluations"
    eval_dir.mkdir(parents=True)
    pd.DataFrame({"model": ["m"], "nominal_level": [0.8]}).to_parquet(
        eval_dir / "m5_demo_interval_metrics.parquet",
        index=False,
    )
    pd.DataFrame({"model": ["m"], "horizon_step": [1]}).to_parquet(
        eval_dir / "m5_demo_calibration_summary.parquet",
        index=False,
    )
    (eval_dir / "m5_demo_interval_metrics.json").write_text(
        '{"overall": []}',
        encoding="utf-8",
    )
    (eval_dir / "m5_demo_interval_manifest.json").write_text(
        '{"output_paths": {}}',
        encoding="utf-8",
    )
    (eval_dir / "m5_demo_interval_diagnostics.json").write_text(
        '{"fallback_counts": {}}',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "stockpilot.ui.artifact_loader.artifacts_dir",
        lambda: artifact_root,
    )

    assert load_interval_metrics_summary() == {"overall": []}
    assert load_probabilistic_manifest() == {"output_paths": {}}
    assert load_interval_diagnostics() == {"fallback_counts": {}}
    assert load_interval_metrics_parquet() is not None
    assert load_calibration_summary() is not None


def _candidate_rows(horizon: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unique_id": ["item_a__CA_1"] * horizon,
            "ds": pd.date_range("2020-01-11", periods=horizon, freq="D"),
            "cutoff": [pd.Timestamp("2020-01-10")] * horizon,
            "validation_window": [1] * horizon,
            "horizon_step": list(range(1, horizon + 1)),
            "model": ["last_value"] * horizon,
            "prediction": [0.5, 4.0][:horizon],
            "y": [0.0, 5.0][:horizon],
            "item_id": ["item_a"] * horizon,
            "dept_id": ["HOBBIES_1"] * horizon,
            "cat_id": ["HOBBIES"] * horizon,
            "store_id": ["CA_1"] * horizon,
            "state_id": ["CA"] * horizon,
            "sell_price": [2.0] * horizon,
            "is_price_available": [True] * horizon,
            "demand_volume_segment": ["medium"] * horizon,
            "is_intermittent": [False] * horizon,
        }
    )


def _calibration_summary(q80: float, q95: float) -> pd.DataFrame:
    records = []
    for horizon_step in (1, 2):
        for nominal_level, quantile in ((0.8, q80), (0.95, q95)):
            records.append(
                {
                    "evaluation_cutoff": pd.Timestamp("2020-01-10"),
                    "first_evaluation_target_date": pd.Timestamp("2020-01-11"),
                    "earliest_calibration_target_date": pd.Timestamp("2020-01-01"),
                    "latest_calibration_target_date": pd.Timestamp("2020-01-08"),
                    "model": "last_value",
                    "horizon_step": horizon_step,
                    "nominal_level": nominal_level,
                    "alpha": 1.0 - nominal_level,
                    "residual_count": 4,
                    "available_residual_count": 4,
                    "minimum_residual_count": 1,
                    "residual_scope": "model_horizon_step",
                    "conformal_quantile": quantile,
                    "fallback_used": False,
                    "calibration_window_count": 2,
                    "calibration_cutoffs": ["2019-12-30", "2020-01-01"],
                    "fallback_hierarchy": [
                        "model_horizon_step",
                        "model_all_horizon_steps",
                        "fail_if_model_pool_insufficient",
                    ],
                    "quantile_rank": 4,
                    "quantile_probability": 1.0,
                    "quantile_method": "higher",
                }
            )
    return pd.DataFrame(records)


def _residual_rows(
    horizon_one_count: int,
    horizon_two_count: int,
    extra_model_rows: int = 0,
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for horizon_step, count in ((1, horizon_one_count), (2, horizon_two_count)):
        for index in range(count):
            records.append(_residual_record(horizon_step, index))
    for index in range(extra_model_rows):
        records.append(_residual_record(1, 100 + index))
    return pd.DataFrame(records)


def _residual_record(horizon_step: int, index: int) -> dict[str, object]:
    return {
        "evaluation_cutoff": pd.Timestamp("2020-01-10"),
        "first_evaluation_target_date": pd.Timestamp("2020-01-11"),
        "calibration_window": 1,
        "calibration_cutoff": pd.Timestamp("2020-01-01"),
        "calibration_start": pd.Timestamp("2020-01-02"),
        "calibration_end": pd.Timestamp("2020-01-08"),
        "unique_id": f"item_{index}__CA_1",
        "ds": pd.Timestamp("2020-01-02") + pd.Timedelta(days=int(horizon_step) - 1),
        "cutoff": pd.Timestamp("2020-01-01"),
        "validation_window": 1,
        "horizon_step": horizon_step,
        "model": "last_value",
        "prediction": 1.0,
        "y": 1.0 + index,
        "absolute_residual": float(index + 1),
    }


def _small_panel(periods: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for index, date in enumerate(pd.date_range("2020-01-01", periods=periods)):
        rows.append(
            {
                "unique_id": "item_a__CA_1",
                "ds": date,
                "y": index % 3,
                "d": f"d_{index + 1}",
                "item_id": "item_a",
                "dept_id": "HOBBIES_1",
                "cat_id": "HOBBIES",
                "store_id": "CA_1",
                "state_id": "CA",
                "wm_yr_wk": 1000 + index // 7,
                "weekday": date.day_name(),
                "wday": int(date.dayofweek + 1),
                "month": int(date.month),
                "year": int(date.year),
                "event_name_1": "",
                "event_type_1": "",
                "event_name_2": "",
                "event_type_2": "",
                "snap": 0,
                "sell_price": 2.0,
                "is_price_available": True,
            }
        )
    return pd.DataFrame(rows)


def _config(minimum_residual_count: int) -> StockPilotConfig:
    return StockPilotConfig(
        random_seed=42,
        dataset=DatasetConfig(
            raw_calendar_path="data/raw/calendar.csv",
            raw_price_path="data/raw/sell_prices.csv",
            raw_sales_path="data/raw/sales_train_evaluation.csv",
            processed_output_dir="data/processed",
            store_ids=("CA_1",),
            department_ids=None,
            category_ids=None,
            max_series=1,
            sampling_strategy="first",
            output_filename_prefix="unit_uncertainty",
        ),
        forecasting=ForecastingConfig(
            horizon=2,
            seasonal_naive_periods=(2,),
            prediction_interval_levels=(0.8, 0.95),
            price_feature_scenario="carried_forward",
        ),
        validation=ValidationConfig(
            rolling_windows=1,
            rolling_step_size=2,
            final_holdout_days=2,
        ),
        uncertainty=UncertaintyConfig(
            nominal_levels=(0.8, 0.95),
            calibration_windows=2,
            calibration_horizon=2,
            calibration_step_size=2,
            minimum_residual_count=minimum_residual_count,
        ),
        synthetic_logistics=SyntheticLogisticsConfig(
            enabled=False,
            scenario_name="synthetic_placeholder",
            scenario_version="synthetic-placeholder-v1",
            service_mode="lost_sales",
            synthetic_lead_time_mean_days=7.0,
            synthetic_lead_time_std_days=2.0,
            synthetic_initial_on_hand_inventory_days=14.0,
            synthetic_units_on_order_days=0.0,
            synthetic_backorders_units=0,
            synthetic_holding_cost_per_unit_day=0.01,
            synthetic_stockout_cost_per_unit=1.0,
            synthetic_fixed_order_cost=25.0,
            synthetic_purchase_cost_multiplier=0.6,
            synthetic_minimum_order_quantity=1,
            synthetic_case_pack_size=1,
            synthetic_supplier_capacity_units=1000,
            synthetic_purchasing_budget=5000.0,
            synthetic_warehouse_capacity_units=10000,
        ),
        inventory=InventoryConfig(
            enabled=False,
            review_period_days=7,
            default_service_mode="lost_sales",
            policies=(
                "historical_average",
                "point_forecast",
                "probabilistic_forecast",
            ),
        ),
        inventory_simulation=InventorySimulationConfig(
            enabled=False,
            review_period_days=1,
            simulation_horizon_days=2,
            probabilistic_interval_level=0.95,
        ),
        application=ApplicationConfig(
            title="Unit",
            status="test",
            required_raw_files=(
                "calendar.csv",
                "sell_prices.csv",
                "sales_train_evaluation.csv",
            ),
            load_full_raw_data=False,
        ),
    )
