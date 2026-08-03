import json
from pathlib import Path

import pandas as pd

from stockpilot.config import (
    ApplicationConfig,
    DatasetConfig,
    ForecastingConfig,
    InventoryConfig,
    StockPilotConfig,
    SyntheticLogisticsConfig,
    ValidationConfig,
)
from stockpilot.data.io import output_paths
from stockpilot.pipelines.run_baseline_backtest import run_baseline_backtest_pipeline


def test_complete_baseline_backtest_pipeline_with_synthetic_panel(
    tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "data" / "raw"
    processed_dir = tmp_path / "data" / "processed"
    artifact_root = tmp_path / "artifacts"
    raw_dir.mkdir(parents=True)
    processed_dir.mkdir(parents=True)
    _write_placeholder_raw_files(raw_dir)
    config = _config(raw_dir, processed_dir)
    paths = output_paths(config.dataset)
    panel = _panel()
    panel.to_parquet(paths.observations, index=False)
    paths.series_metadata.write_text("placeholder", encoding="utf-8")
    paths.data_quality.write_text("{}", encoding="utf-8")
    paths.manifest.write_text(
        json.dumps({"generated_timestamp": "2026-08-02T00:00:00Z"}),
        encoding="utf-8",
    )
    protected_before = _protected_metadata(raw_dir, processed_dir)

    first = run_baseline_backtest_pipeline(
        config,
        "integration.yaml",
        artifact_root=artifact_root,
    )
    second = run_baseline_backtest_pipeline(
        config,
        "integration.yaml",
        artifact_root=artifact_root,
    )

    cutoffs = [window.cutoff for window in first.backtest.windows]
    assert cutoffs == [pd.Timestamp("2020-02-05"), pd.Timestamp("2020-03-04")]
    assert first.backtest.final_holdout_start == pd.Timestamp("2020-04-02")
    assert first.backtest.final_holdout_end == pd.Timestamp("2020-04-29")
    assert first.backtest.forecasts["ds"].max() < first.backtest.final_holdout_start
    assert first.backtest.expected_forecast_row_count == 4 * 2 * 28 * 3
    assert len(first.backtest.forecasts) == first.backtest.expected_forecast_row_count

    first_cutoff = first.backtest.windows[0].cutoff
    expected_last_value = panel.loc[
        (panel["unique_id"] == "item_a__CA_1") & (panel["ds"] == first_cutoff),
        "y",
    ].iloc[0]
    forecast_row = first.backtest.forecasts.loc[
        (first.backtest.forecasts["unique_id"] == "item_a__CA_1")
        & (first.backtest.forecasts["model"] == "last_value")
        & (first.backtest.forecasts["cutoff"] == first_cutoff)
        & (first.backtest.forecasts["horizon_step"] == 1)
    ].iloc[0]
    assert forecast_row["prediction"] == float(expected_last_value)

    forecasts = pd.read_parquet(first.artifact_paths.forecasts)
    metrics = pd.read_parquet(first.artifact_paths.metrics_parquet)
    manifest = json.loads(first.artifact_paths.manifest.read_text(encoding="utf-8"))
    assert len(forecasts) == first.backtest.expected_forecast_row_count
    assert set(metrics["aggregation_level"]) >= {"overall", "validation_window"}
    assert manifest["source_prepared_manifest_timestamp"] == "2026-08-02T00:00:00Z"
    assert manifest["final_holdout_untouched"]
    assert manifest["actual_forecast_row_count"] == 4 * 2 * 28 * 3

    pd.testing.assert_frame_equal(first.backtest.forecasts, second.backtest.forecasts)
    pd.testing.assert_frame_equal(first.backtest.metrics, second.backtest.metrics)
    assert (
        first.backtest.expected_forecast_row_count
        == second.backtest.expected_forecast_row_count
    )
    assert _protected_metadata(raw_dir, processed_dir) == protected_before


def _write_placeholder_raw_files(raw_dir: Path) -> None:
    for filename in (
        "calendar.csv",
        "sell_prices.csv",
        "sales_train_evaluation.csv",
    ):
        (raw_dir / filename).write_text("placeholder\n", encoding="utf-8")


def _protected_metadata(
    raw_dir: Path,
    processed_dir: Path,
) -> dict[str, tuple[int, int]]:
    return {
        str(path.relative_to(raw_dir.parent.parent)): (
            path.stat().st_size,
            path.stat().st_mtime_ns,
        )
        for root in (raw_dir, processed_dir)
        for path in sorted(root.iterdir())
        if path.is_file()
    }


def _panel(periods: int = 120) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=periods, freq="D")
    rows: list[dict[str, object]] = []
    for unique_id, item_id in (
        ("item_a__CA_1", "item_a"),
        ("item_b__CA_1", "item_b"),
        ("item_c__CA_1", "item_c"),
        ("item_d__CA_1", "item_d"),
    ):
        for index, date in enumerate(dates):
            price = None if unique_id == "item_d__CA_1" and index % 5 == 0 else 2.0
            rows.append(
                {
                    "unique_id": unique_id,
                    "ds": date,
                    "y": _demand(unique_id, index),
                    "d": f"d_{index + 1}",
                    "item_id": item_id,
                    "dept_id": "HOBBIES_1",
                    "cat_id": "HOBBIES",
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


def _demand(unique_id: str, index: int) -> int:
    if unique_id == "item_b__CA_1":
        return 0
    if unique_id == "item_c__CA_1":
        return 1 if index % 10 == 0 else 0
    if unique_id == "item_d__CA_1":
        return 8 + (index % 7)
    return (index % 14) + 1


def _config(raw_dir: Path, processed_dir: Path) -> StockPilotConfig:
    return StockPilotConfig(
        random_seed=42,
        dataset=DatasetConfig(
            raw_calendar_path=str(raw_dir / "calendar.csv"),
            raw_price_path=str(raw_dir / "sell_prices.csv"),
            raw_sales_path=str(raw_dir / "sales_train_evaluation.csv"),
            processed_output_dir=str(processed_dir),
            store_ids=("CA_1",),
            department_ids=None,
            category_ids=None,
            max_series=4,
            sampling_strategy="first",
            output_filename_prefix="integration",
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
            title="Integration",
            status="test",
            required_raw_files=(
                "calendar.csv",
                "sell_prices.csv",
                "sales_train_evaluation.csv",
            ),
            load_full_raw_data=False,
        ),
    )
