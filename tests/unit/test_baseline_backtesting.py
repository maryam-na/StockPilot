import json
import math
from pathlib import Path

import pandas as pd
import pytest

from stockpilot.config import (
    ApplicationConfig,
    DatasetConfig,
    ForecastingConfig,
    InventoryConfig,
    StockPilotConfig,
    SyntheticLogisticsConfig,
    ValidationConfig,
)
from stockpilot.evaluation.artifacts import (
    build_backtest_manifest,
    write_backtest_artifacts,
)
from stockpilot.evaluation.backtesting import (
    BACKTEST_FORECAST_COLUMNS,
    BacktestValidationError,
    run_backtest,
    validate_prepared_panel,
)
from stockpilot.evaluation.metrics import compute_all_metrics, compute_group_metrics
from stockpilot.evaluation.segmentation import classify_training_segments
from stockpilot.evaluation.windows import (
    ValidationWindowError,
    calculate_rolling_windows,
)
from stockpilot.forecasting.baselines import (
    LastValueBaseline,
    SeasonalNaiveBaseline,
    baseline_models,
)
from stockpilot.ui.artifact_loader import (
    artifact_paths_are_project_relative,
    load_baseline_metrics_summary,
)


def test_last_value_forecast() -> None:
    history = _simple_history(35)
    cutoff = pd.Timestamp("2020-02-04")

    forecast = LastValueBaseline().predict(history, cutoff, horizon=3)

    assert forecast["prediction"].tolist() == [34.0, 34.0, 34.0]


def test_seasonal_naive_7_forecast() -> None:
    history = _simple_history(35)
    cutoff = pd.Timestamp("2020-02-04")

    forecast = SeasonalNaiveBaseline(7).predict(history, cutoff, horizon=8)

    assert forecast["prediction"].tolist() == [
        28.0,
        29.0,
        30.0,
        31.0,
        32.0,
        33.0,
        34.0,
        28.0,
    ]


def test_seasonal_naive_28_forecast() -> None:
    history = _simple_history(35)
    cutoff = pd.Timestamp("2020-02-04")

    forecast = SeasonalNaiveBaseline(28).predict(history, cutoff, horizon=3)

    assert forecast["prediction"].tolist() == [7.0, 8.0, 9.0]


def test_seasonal_forecasts_do_not_consume_validation_actuals() -> None:
    history = _simple_history(35)
    future = pd.DataFrame(
        {
            "unique_id": ["sku__store"] * 3,
            "ds": pd.date_range("2020-02-05", periods=3, freq="D"),
            "y": [999, 999, 999],
        }
    )
    full_panel = pd.concat([history, future], ignore_index=True)

    forecast = SeasonalNaiveBaseline(7).predict(
        full_panel,
        pd.Timestamp("2020-02-04"),
        horizon=3,
    )

    assert forecast["prediction"].tolist() == [28.0, 29.0, 30.0]


def test_forecast_dates_begin_after_cutoff() -> None:
    cutoff = pd.Timestamp("2020-02-04")
    forecast = LastValueBaseline().predict(_simple_history(35), cutoff, horizon=3)

    assert forecast["ds"].min() == cutoff + pd.Timedelta(days=1)
    assert (forecast["ds"] > cutoff).all()


def test_correct_horizon_step_numbering() -> None:
    forecast = LastValueBaseline().predict(
        _simple_history(35),
        pd.Timestamp("2020-02-04"),
        horizon=4,
    )

    assert forecast["horizon_step"].tolist() == [1, 2, 3, 4]


def test_nonnegative_forecasts() -> None:
    history = _simple_history(3)
    history.loc[2, "y"] = -4

    forecast = LastValueBaseline().predict(
        history,
        pd.Timestamp("2020-01-03"),
        horizon=1,
    )

    assert forecast["prediction"].iloc[0] == 0.0


def test_mae_with_manual_example() -> None:
    metrics = compute_group_metrics(_metric_rows(), "overall", ("model",))

    assert metrics.iloc[0]["mae"] == pytest.approx(1.0)


def test_rmse_with_manual_example() -> None:
    metrics = compute_group_metrics(_metric_rows(), "overall", ("model",))

    assert metrics.iloc[0]["rmse"] == pytest.approx(math.sqrt(5 / 3))


def test_wape_with_manual_example() -> None:
    metrics = compute_group_metrics(_metric_rows(), "overall", ("model",))

    assert metrics.iloc[0]["wape"] == pytest.approx(0.5)


def test_wape_zero_denominator() -> None:
    rows = _metric_rows(y=(0, 0), prediction=(1, 2), sell_price=(1.0, 2.0))

    metrics = compute_group_metrics(rows, "overall", ("model",))

    assert math.isnan(metrics.iloc[0]["wape"])
    assert bool(metrics.iloc[0]["undefined_wape"])


def test_bias_sign_convention() -> None:
    rows = _metric_rows(y=(1, 1), prediction=(2, 2), sell_price=(1.0, 1.0))

    metrics = compute_group_metrics(rows, "overall", ("model",))

    assert metrics.iloc[0]["forecast_bias"] == pytest.approx(1.0)


def test_bias_zero_denominator() -> None:
    rows = _metric_rows(y=(0, 0), prediction=(0, 3), sell_price=(1.0, 1.0))

    metrics = compute_group_metrics(rows, "overall", ("model",))

    assert math.isnan(metrics.iloc[0]["forecast_bias"])
    assert bool(metrics.iloc[0]["undefined_bias"])


def test_revenue_weighted_wape() -> None:
    metrics = compute_group_metrics(_metric_rows(), "overall", ("model",))

    assert metrics.iloc[0]["revenue_weighted_wape"] == pytest.approx(0.4)


def test_missing_price_exclusion_from_revenue_weighted_wape() -> None:
    metrics = compute_group_metrics(_metric_rows(), "overall", ("model",))

    assert metrics.iloc[0]["revenue_weighted_wape_included_count"] == 2
    assert metrics.iloc[0]["revenue_weighted_wape_excluded_count"] == 1


def test_rolling_window_cutoff_calculation() -> None:
    panel = _panel()
    config = _config()
    dates = panel["ds"].drop_duplicates()

    windows = calculate_rolling_windows(
        dates,
        config.forecasting,
        config.validation,
        max_required_history=28,
    )

    assert [window.cutoff for window in windows] == [
        pd.Timestamp(dates.iloc[35]),
        pd.Timestamp(dates.iloc[63]),
    ]


def test_final_holdout_exclusion() -> None:
    panel = _panel()
    result = run_backtest(panel, _config(), baseline_models((7, 28)))

    assert result.final_holdout_start == pd.Timestamp(
        panel["ds"].drop_duplicates().iloc[92]
    )
    assert result.forecasts["ds"].max() < result.final_holdout_start


def test_insufficient_history_error() -> None:
    config = _config()

    with pytest.raises(ValidationWindowError, match="insufficient history"):
        calculate_rolling_windows(
            _panel(periods=80)["ds"].drop_duplicates(),
            config.forecasting,
            config.validation,
            max_required_history=28,
        )


def test_unbalanced_panel_error() -> None:
    panel = _panel().drop(index=0).reset_index(drop=True)

    with pytest.raises(BacktestValidationError, match="unbalanced"):
        validate_prepared_panel(panel)


def test_duplicate_date_error() -> None:
    panel = pd.concat([_panel(), _panel().iloc[[0]]], ignore_index=True)

    with pytest.raises(BacktestValidationError, match="duplicate"):
        validate_prepared_panel(panel)


def test_training_only_demand_segmentation() -> None:
    panel = _panel()
    cutoff = pd.Timestamp(panel["ds"].drop_duplicates().iloc[35])
    future_mask = (panel["unique_id"] == "item_b__CA_1") & (panel["ds"] > cutoff)
    panel.loc[future_mask, "y"] = 999

    segments = classify_training_segments(panel, cutoff)
    item_b = segments.loc[segments["unique_id"] == "item_b__CA_1"].iloc[0]

    assert item_b["demand_volume_segment"] == "zero"


def test_zero_demand_segment() -> None:
    segments = classify_training_segments(_panel(), pd.Timestamp("2020-02-05"))
    zero_row = segments.loc[segments["unique_id"] == "item_b__CA_1"].iloc[0]

    assert zero_row["demand_volume_segment"] == "zero"


def test_intermittent_demand_classification_from_training_data() -> None:
    segments = classify_training_segments(_panel(), pd.Timestamp("2020-02-05"))
    intermittent = segments.loc[segments["unique_id"] == "item_c__CA_1"].iloc[0]

    assert bool(intermittent["is_intermittent"])


def test_aggregate_wape_calculated_from_aggregated_components() -> None:
    rows = _metric_rows(
        y=(100, 1),
        prediction=(90, 0),
        sell_price=(1.0, 1.0),
        unique_id=("large__CA_1", "small__CA_1"),
    )

    metrics = compute_all_metrics(rows)
    overall = metrics.loc[metrics["aggregation_level"] == "overall"].iloc[0]

    assert overall["wape"] == pytest.approx(11 / 101)


def test_expected_forecast_row_count() -> None:
    result = run_backtest(_panel(), _config(), baseline_models((7, 28)))

    assert result.expected_forecast_row_count == 4 * 2 * 28 * 3
    assert len(result.forecasts) == result.expected_forecast_row_count


def test_artifact_schemas(tmp_path: Path) -> None:
    result = run_backtest(_panel(), _config(), baseline_models((7, 28)))
    artifact_paths = write_backtest_artifacts(
        result,
        _config(),
        "unit.yaml",
        artifact_root=tmp_path / "artifacts",
    )

    forecasts = pd.read_parquet(artifact_paths.forecasts)
    metrics = pd.read_parquet(artifact_paths.metrics_parquet)
    segments = pd.read_parquet(artifact_paths.series_segments)

    assert list(forecasts.columns) == list(BACKTEST_FORECAST_COLUMNS)
    assert "aggregation_level" in metrics.columns
    assert {"overall", "validation_window", "demand_volume_segment"} <= set(
        metrics["aggregation_level"]
    )
    assert {"demand_volume_segment", "is_intermittent"} <= set(segments.columns)


def test_manifest_final_holdout_confirmation(tmp_path: Path) -> None:
    result = run_backtest(_panel(), _config(), baseline_models((7, 28)))
    paths = write_backtest_artifacts(
        result,
        _config(),
        "unit.yaml",
        artifact_root=tmp_path / "artifacts",
    )
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))

    assert manifest["final_holdout_untouched"]
    assert manifest["synthetic_logistics_variables_used"] is False
    assert manifest["actual_forecast_row_count"] == 4 * 2 * 28 * 3


def test_manifest_paths_are_not_absolute(tmp_path: Path) -> None:
    result = run_backtest(_panel(), _config(), baseline_models((7, 28)))
    paths = write_backtest_artifacts(
        result,
        _config(),
        "unit.yaml",
        artifact_root=tmp_path / "artifacts",
    )
    manifest = build_backtest_manifest(result, _config(), "unit.yaml", paths)

    assert artifact_paths_are_project_relative(manifest["output_paths"])


def test_streamlit_data_adapter_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact_root = tmp_path / "artifacts"
    metrics_dir = artifact_root / "evaluations"
    metrics_dir.mkdir(parents=True)
    (metrics_dir / "m5_demo_baseline_metrics.json").write_text(
        json.dumps({"overall": [{"model": "last_value", "wape": 0.25}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "stockpilot.ui.artifact_loader.artifacts_dir",
        lambda: artifact_root,
    )

    summary = load_baseline_metrics_summary()

    assert summary == {"overall": [{"model": "last_value", "wape": 0.25}]}


def _simple_history(periods: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unique_id": ["sku__store"] * periods,
            "ds": pd.date_range("2020-01-01", periods=periods, freq="D"),
            "y": list(range(periods)),
        }
    )


def _metric_rows(
    y: tuple[int, ...] = (1, 2, 3),
    prediction: tuple[int, ...] = (1, 1, 5),
    sell_price: tuple[float | None, ...] = (10.0, None, 5.0),
    unique_id: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    if unique_id is None:
        unique_id = tuple("item_a__CA_1" for _ in y)
    rows = pd.DataFrame(
        {
            "unique_id": unique_id,
            "ds": pd.date_range("2020-01-01", periods=len(y), freq="D"),
            "cutoff": [pd.Timestamp("2019-12-31")] * len(y),
            "validation_window": [1] * len(y),
            "horizon_step": list(range(1, len(y) + 1)),
            "model": ["last_value"] * len(y),
            "prediction": prediction,
            "y": y,
            "item_id": ["item_a"] * len(y),
            "dept_id": ["HOBBIES_1"] * len(y),
            "cat_id": ["HOBBIES"] * len(y),
            "store_id": ["CA_1"] * len(y),
            "state_id": ["CA"] * len(y),
            "sell_price": sell_price,
            "is_price_available": [value is not None for value in sell_price],
            "demand_volume_segment": ["medium"] * len(y),
            "is_intermittent": [False] * len(y),
        }
    )
    return rows


def _panel(periods: int = 120) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=periods, freq="D")
    series = (
        ("item_a__CA_1", "item_a", "HOBBIES_1", "HOBBIES", _positive_pattern),
        ("item_b__CA_1", "item_b", "HOBBIES_1", "HOBBIES", _zero_pattern),
        ("item_c__CA_1", "item_c", "FOODS_1", "FOODS", _intermittent_pattern),
        ("item_d__CA_1", "item_d", "FOODS_2", "FOODS", _higher_pattern),
    )
    rows: list[dict[str, object]] = []
    for unique_id, item_id, dept_id, cat_id, pattern in series:
        for index, date in enumerate(dates):
            price = None if unique_id == "item_d__CA_1" and index % 5 == 0 else 2.0
            rows.append(
                {
                    "unique_id": unique_id,
                    "ds": date,
                    "y": pattern(index),
                    "d": f"d_{index + 1}",
                    "item_id": item_id,
                    "dept_id": dept_id,
                    "cat_id": cat_id,
                    "store_id": "CA_1",
                    "state_id": "CA",
                    "wm_yr_wk": 1000 + (index // 7),
                    "weekday": date.day_name(),
                    "wday": int(date.dayofweek + 1),
                    "month": int(date.month),
                    "year": int(date.year),
                    "event_name_1": "",
                    "event_type_1": "",
                    "event_name_2": "",
                    "event_type_2": "",
                    "snap": 0,
                    "sell_price": price,
                    "is_price_available": price is not None,
                }
            )
    return pd.DataFrame(rows)


def _positive_pattern(index: int) -> int:
    return (index % 14) + 1


def _zero_pattern(index: int) -> int:
    return 0


def _intermittent_pattern(index: int) -> int:
    return 1 if index % 10 == 0 else 0


def _higher_pattern(index: int) -> int:
    return 8 + (index % 7)


def _config() -> StockPilotConfig:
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
            max_series=4,
            sampling_strategy="first",
            output_filename_prefix="unit",
        ),
        forecasting=ForecastingConfig(
            horizon=28,
            seasonal_naive_periods=(7, 28),
            prediction_interval_levels=(0.8, 0.95),
            price_feature_scenario="carried_forward",
        ),
        validation=ValidationConfig(
            rolling_windows=2,
            rolling_step_size=28,
            final_holdout_days=28,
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
