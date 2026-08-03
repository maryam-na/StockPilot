import hashlib
import json
from pathlib import Path

import pandas as pd

from stockpilot.config import (
    ApplicationConfig,
    DatasetConfig,
    ForecastingConfig,
    InventoryConfig,
    LightGBMParameters,
    StockPilotConfig,
    SyntheticLogisticsConfig,
    UncertaintyConfig,
    ValidationConfig,
)
from stockpilot.data.io import output_paths
from stockpilot.evaluation.candidate_backtesting import candidate_artifact_paths
from stockpilot.pipelines.run_candidate_backtest import run_candidate_backtest_pipeline
from stockpilot.pipelines.run_probabilistic_backtest import (
    run_probabilistic_backtest_pipeline,
)
from stockpilot.uncertainty.metrics import INTERVAL_METRIC_COLUMNS


def test_complete_probabilistic_backtest_pipeline_with_synthetic_panel(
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

    candidate = run_candidate_backtest_pipeline(
        config,
        "integration.yaml",
        artifact_root=artifact_root,
    )
    candidate_paths = candidate_artifact_paths("integration", artifact_root)
    candidate_hashes_before = _file_hashes(
        (
            candidate_paths.forecasts,
            candidate_paths.metrics_parquet,
            candidate_paths.metrics_json,
            candidate_paths.manifest,
            candidate_paths.diagnostics,
            candidate_paths.feature_contract,
            candidate_paths.feature_importance,
        )
    )
    protected_before = _protected_metadata(raw_dir, processed_dir)

    first = run_probabilistic_backtest_pipeline(
        config,
        "integration.yaml",
        artifact_root=artifact_root,
    )
    second = run_probabilistic_backtest_pipeline(
        config,
        "integration.yaml",
        artifact_root=artifact_root,
    )

    assert _protected_metadata(raw_dir, processed_dir) == protected_before
    assert _file_hashes(tuple(candidate_hashes_before)) == candidate_hashes_before
    assert first.manifest["final_holdout_untouched"]
    assert not first.manifest["final_holdout_used_for_calibration"]
    assert not first.manifest["inventory_simulation_implemented"]
    assert not first.manifest["optimization_implemented"]
    assert first.manifest["actual_forecast_row_count"] == 4 * 2 * 28 * 5
    assert len(first.probabilistic_forecasts) == 4 * 2 * 28 * 5
    assert list(first.interval_metrics.columns) == list(INTERVAL_METRIC_COLUMNS)

    assert [window.cutoff for window in candidate.backtest.windows] == [
        pd.Timestamp("2020-04-25"),
        pd.Timestamp("2020-05-23"),
    ]
    assert candidate.backtest.final_holdout_start == pd.Timestamp("2020-06-21")
    assert candidate.backtest.final_holdout_end == pd.Timestamp("2020-07-18")
    assert (
        first.probabilistic_forecasts["ds"].max()
        < candidate.backtest.final_holdout_start
    )
    assert (
        first.calibration.residuals["ds"]
        < first.calibration.residuals["evaluation_cutoff"]
    ).all()
    assert (
        first.calibration.residuals["ds"] < candidate.backtest.final_holdout_start
    ).all()
    assert first.manifest["calibration_cutoffs_by_evaluation_cutoff"] == {
        "2020-04-25": ["2020-02-28", "2020-03-27"],
        "2020-05-23": ["2020-03-27", "2020-04-24"],
    }

    probabilistic = pd.read_parquet(first.artifact_paths.forecasts)
    metrics = pd.read_parquet(first.artifact_paths.interval_metrics_parquet)
    calibration_summary = pd.read_parquet(first.artifact_paths.calibration_summary)
    diagnostics = json.loads(first.artifact_paths.diagnostics.read_text())
    manifest = json.loads(first.artifact_paths.manifest.read_text())
    assert len(probabilistic) == len(first.probabilistic_forecasts)
    assert len(metrics) == len(first.interval_metrics)
    assert len(calibration_summary) == len(first.calibration_summary)
    assert diagnostics["fallback_counts"]
    assert manifest["input_candidate_artifact"].endswith(
        "integration_candidate_backtest.parquet"
    )

    candidate_forecasts = pd.read_parquet(candidate_paths.forecasts)
    key_columns = ["unique_id", "ds", "cutoff", "horizon_step", "model"]
    point_before = candidate_forecasts.sort_values(key_columns).reset_index(drop=True)
    point_after = first.probabilistic_forecasts.sort_values(key_columns).reset_index(
        drop=True
    )
    pd.testing.assert_series_equal(
        point_before["prediction"],
        point_after["prediction"],
        check_names=False,
    )
    assert (point_after["lower_80"] <= point_after["prediction"]).all()
    assert (point_after["prediction"] <= point_after["upper_80"]).all()
    assert (point_after["lower_95"] <= point_after["prediction"]).all()
    assert (point_after["prediction"] <= point_after["upper_95"]).all()
    assert (point_after["interval_width_95"] >= point_after["interval_width_80"]).all()

    pd.testing.assert_frame_equal(
        first.probabilistic_forecasts.sort_index(axis=1),
        second.probabilistic_forecasts.sort_index(axis=1),
    )
    pd.testing.assert_frame_equal(
        first.calibration_summary.sort_index(axis=1),
        second.calibration_summary.sort_index(axis=1),
    )
    pd.testing.assert_frame_equal(
        first.interval_metrics.sort_index(axis=1),
        second.interval_metrics.sort_index(axis=1),
    )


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


def _file_hashes(paths: tuple[Path, ...]) -> dict[Path, str]:
    return {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def _panel(periods: int = 200) -> pd.DataFrame:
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
                    "event_name_1": "SportEvent" if index % 21 == 0 else "",
                    "event_type_1": "Sporting" if index % 21 == 0 else "",
                    "event_name_2": "",
                    "event_type_2": "",
                    "snap": int(index % 10 in {0, 1}),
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
            autoets_enabled=True,
            autoets_season_length=7,
            lightgbm_enabled=True,
            lightgbm_parameters=LightGBMParameters(
                objective="poisson",
                learning_rate=0.05,
                n_estimators=300,
                num_leaves=31,
                max_depth=-1,
                min_child_samples=20,
                subsample=0.9,
                colsample_bytree=0.9,
                reg_alpha=0.0,
                reg_lambda=0.1,
                random_state=42,
                verbosity=-1,
            ),
            number_of_threads=2,
        ),
        validation=ValidationConfig(
            rolling_windows=2,
            rolling_step_size=28,
            final_holdout_days=28,
        ),
        uncertainty=UncertaintyConfig(
            nominal_levels=(0.8, 0.95),
            calibration_windows=2,
            calibration_horizon=28,
            calibration_step_size=28,
            minimum_residual_count=8,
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
