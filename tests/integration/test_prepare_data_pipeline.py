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
from stockpilot.data.quality import compute_raw_file_integrity
from stockpilot.data.schemas import RawInputPaths
from stockpilot.paths import EXPECTED_RAW_FILENAMES
from stockpilot.pipelines.prepare_data import prepare_data


def test_complete_preparation_pipeline_with_miniature_fixtures(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw"
    processed_dir = tmp_path / "data" / "processed"
    raw_dir.mkdir(parents=True)
    _write_fixture_csvs(raw_dir)
    before = _raw_metadata(raw_dir)
    integrity_before = compute_raw_file_integrity(_raw_paths(raw_dir))
    config = _config(raw_dir, processed_dir)

    result = prepare_data(config, "integration.yaml")

    assert _raw_metadata(raw_dir) == before
    assert compute_raw_file_integrity(_raw_paths(raw_dir)) == integrity_before
    assert result.data_quality["selected_series_count"] == 2
    assert result.data_quality["observation_count"] == 6
    assert result.data_quality["first_date"] == "2011-01-29"
    assert result.data_quality["last_date"] == "2011-01-31"
    assert result.output_paths.observations.exists()
    assert result.output_paths.series_metadata.exists()
    assert result.output_paths.data_quality.exists()
    assert result.output_paths.manifest.exists()

    observations = pd.read_parquet(result.output_paths.observations)
    metadata = pd.read_parquet(result.output_paths.series_metadata)
    quality = json.loads(result.output_paths.data_quality.read_text(encoding="utf-8"))
    manifest = json.loads(result.output_paths.manifest.read_text(encoding="utf-8"))

    assert len(observations) == 6
    assert len(metadata) == 2
    assert observations["unique_id"].tolist() == sorted(
        observations["unique_id"].tolist()
    )
    assert observations["is_price_available"].dtype == bool
    assert quality["missing_price_count"] == 2
    assert quality["missing_price_rate"] == 2 / 6
    assert quality["missing_price_percentage"] == (2 / 6) * 100
    assert manifest["data_quality_metrics"]["missing_price_rate"] == 2 / 6
    assert manifest["raw_input_integrity"]["calendar"]["sha256"]
    assert manifest["output_row_counts"]["observations"] == 6
    assert "raw_input_paths" in manifest
    assert all(
        not Path(path).is_absolute() for path in manifest["raw_input_paths"].values()
    )


def _write_fixture_csvs(raw_dir: Path) -> None:
    pd.DataFrame(
        {
            "date": ["2011-01-29", "2011-01-30", "2011-01-31"],
            "wm_yr_wk": [11101, 11101, 11102],
            "weekday": ["Saturday", "Sunday", "Monday"],
            "wday": [1, 2, 3],
            "month": [1, 1, 1],
            "year": [2011, 2011, 2011],
            "d": ["d_1", "d_2", "d_3"],
            "event_name_1": ["", "", ""],
            "event_type_1": ["", "", ""],
            "event_name_2": ["", "", ""],
            "event_type_2": ["", "", ""],
            "snap_CA": [0, 1, 0],
            "snap_TX": [1, 0, 1],
            "snap_WI": [0, 0, 1],
        }
    ).to_csv(raw_dir / "calendar.csv", index=False)
    pd.DataFrame(
        {
            "store_id": ["CA_1", "CA_1"],
            "item_id": ["item_a", "item_b"],
            "wm_yr_wk": [11101, 11101],
            "sell_price": [2.0, 3.0],
        }
    ).to_csv(raw_dir / "sell_prices.csv", index=False)
    pd.DataFrame(
        {
            "id": [
                "item_a_CA_1_evaluation",
                "item_b_CA_1_evaluation",
                "item_c_TX_1_evaluation",
            ],
            "item_id": ["item_a", "item_b", "item_c"],
            "dept_id": ["HOBBIES_1", "HOBBIES_1", "FOODS_1"],
            "cat_id": ["HOBBIES", "HOBBIES", "FOODS"],
            "store_id": ["CA_1", "CA_1", "TX_1"],
            "state_id": ["CA", "CA", "TX"],
            "d_1": [1, 0, 2],
            "d_2": [0, 1, 0],
            "d_3": [3, 0, 1],
        }
    ).to_csv(raw_dir / "sales_train_evaluation.csv", index=False)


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
            max_series=2,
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
            required_raw_files=EXPECTED_RAW_FILENAMES,
            load_full_raw_data=False,
        ),
    )


def _raw_metadata(raw_dir: Path) -> dict[str, tuple[int, int]]:
    return {
        path.name: (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(raw_dir.glob("*.csv"))
    }


def _raw_paths(raw_dir: Path) -> RawInputPaths:
    return RawInputPaths(
        calendar=raw_dir / "calendar.csv",
        prices=raw_dir / "sell_prices.csv",
        sales=raw_dir / "sales_train_evaluation.csv",
    )
