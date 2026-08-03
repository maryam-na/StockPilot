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
from stockpilot.data.io import output_paths, write_outputs
from stockpilot.data.joins import join_calendar, join_prices
from stockpilot.data.quality import (
    build_data_quality_summary,
    build_manifest,
    build_series_metadata,
    compute_raw_file_integrity,
    format_percentage,
    verify_raw_file_integrity_unchanged,
)
from stockpilot.data.reshape import reshape_sales_long
from stockpilot.data.sampling import (
    create_unique_id,
    sampling_report_from_selection,
    select_series,
)
from stockpilot.data.schemas import (
    CANONICAL_OBSERVATION_COLUMNS,
    DataQualityError,
    RawInputPaths,
    SamplingError,
    SchemaValidationError,
)
from stockpilot.data.validation import (
    detect_daily_columns,
    validate_calendar,
    validate_prices,
    validate_required_columns,
    validate_required_files,
)
from stockpilot.paths import EXPECTED_RAW_FILENAMES


def test_required_column_validation() -> None:
    with pytest.raises(SchemaValidationError, match="missing required"):
        validate_required_columns(["d"], ["date", "d"], "calendar.csv")


def test_missing_raw_file(tmp_path: Path) -> None:
    raw_paths = RawInputPaths(
        calendar=tmp_path / "missing_calendar.csv",
        prices=tmp_path / "missing_prices.csv",
        sales=tmp_path / "missing_sales.csv",
    )

    with pytest.raises(SchemaValidationError, match="Missing required raw"):
        validate_required_files(raw_paths)


def test_malformed_d_column_name() -> None:
    with pytest.raises(SchemaValidationError, match="Malformed daily"):
        detect_daily_columns(["id", "d_1", "d_bad"])


def test_missing_d_number_in_contiguous_sequence() -> None:
    with pytest.raises(SchemaValidationError, match="missing d number"):
        detect_daily_columns(["id", "d_1", "d_3"])


def test_duplicate_calendar_d_value() -> None:
    calendar = _calendar_df()
    duplicated = pd.concat([calendar, calendar.iloc[[0]]], ignore_index=True)

    with pytest.raises(DataQualityError, match="duplicate d"):
        validate_calendar(duplicated)


def test_duplicate_price_key() -> None:
    prices = pd.concat([_prices_df(), _prices_df().iloc[[0]]], ignore_index=True)

    with pytest.raises(DataQualityError, match="duplicate price key"):
        validate_prices(prices)


def test_negative_demand() -> None:
    sales = _sales_df().copy()
    sales.loc[0, "d_1"] = -1

    with pytest.raises(DataQualityError, match="negative"):
        reshape_sales_long(sales.head(1), ["d_1", "d_2", "d_3"])


def test_invalid_state_id() -> None:
    sales = _sales_df().head(1).copy()
    sales["state_id"] = "XX"
    long_sales = reshape_sales_long(sales, ["d_1", "d_2", "d_3"])
    calendar = validate_calendar(_calendar_df())

    with pytest.raises(DataQualityError, match="Unsupported state_id"):
        join_calendar(long_sales, calendar)


def test_deterministic_first_sampling() -> None:
    selected = select_series(_identifier_df(), _dataset_config(max_series=2), 42)

    assert selected["id"].tolist() == [
        "item_a_CA_1_evaluation",
        "item_b_CA_1_evaluation",
    ]


def test_deterministic_random_sampling() -> None:
    config = _dataset_config(max_series=2, sampling_strategy="random")

    first = select_series(_identifier_df(), config, 42)
    second = select_series(_identifier_df(), config, 42)

    assert first["unique_id"].tolist() == second["unique_id"].tolist()


def test_deterministic_stratified_sampling_balances_stores() -> None:
    config = _dataset_config(
        max_series=60,
        sampling_strategy="stratified",
        store_ids=("CA_1", "TX_1", "WI_1"),
    )

    first = select_series(_stratified_identifier_df(), config, 42)
    second = select_series(_stratified_identifier_df(), config, 42)

    assert first["unique_id"].tolist() == second["unique_id"].tolist()
    assert len(first) == 60
    assert first["unique_id"].is_unique
    assert first.groupby("store_id").size().to_dict() == {
        "CA_1": 20,
        "TX_1": 20,
        "WI_1": 20,
    }


def test_stratified_sampling_includes_available_categories_and_departments() -> None:
    metadata = _stratified_identifier_df()
    config = _dataset_config(
        max_series=60,
        sampling_strategy="stratified",
        store_ids=("CA_1", "TX_1", "WI_1"),
    )

    selected = select_series(metadata, config, 42)

    assert set(selected["cat_id"]) == set(metadata["cat_id"])
    assert set(selected["dept_id"]) == set(metadata["dept_id"])


def test_stratified_sampling_redistributes_undersized_strata() -> None:
    metadata = _undersized_strata_identifier_df()
    config = _dataset_config(
        max_series=12,
        sampling_strategy="stratified",
        store_ids=("CA_1",),
    )

    selected = select_series(metadata, config, 42)
    report = sampling_report_from_selection(selected)
    selected_by_stratum = {
        (row["store_id"], row["cat_id"], row["dept_id"]): row["selected_series_count"]
        for row in report["by_stratum"]
    }

    assert len(selected) == 12
    assert selected["unique_id"].is_unique
    assert selected_by_stratum[("CA_1", "FOODS", "FOODS_1")] == 1
    assert selected_by_stratum[("CA_1", "HOBBIES", "HOBBIES_1")] == 1
    assert sum(selected_by_stratum.values()) == 12


def test_stratified_sampling_fails_when_request_exceeds_available() -> None:
    config = _dataset_config(max_series=10, sampling_strategy="stratified")

    with pytest.raises(SamplingError, match="requested=10, available=4"):
        select_series(_identifier_df(), config, 42)


def test_filtering_by_store() -> None:
    config = _dataset_config(max_series=10, store_ids=("TX_1",))

    selected = select_series(_identifier_df(), config, 42)

    assert selected["store_id"].unique().tolist() == ["TX_1"]


def test_filtering_by_department() -> None:
    config = _dataset_config(max_series=10, department_ids=("FOODS_1",))

    selected = select_series(_identifier_df(), config, 42)

    assert selected["dept_id"].unique().tolist() == ["FOODS_1"]


def test_zero_result_filter_error() -> None:
    config = _dataset_config(max_series=10, category_ids=("MISSING",))

    with pytest.raises(SamplingError, match="zero eligible"):
        select_series(_identifier_df(), config, 42)


def test_wide_to_long_conversion() -> None:
    long_sales = reshape_sales_long(_sales_df().head(2), ["d_1", "d_2", "d_3"])

    assert len(long_sales) == 6
    assert set(long_sales["d"]) == {"d_1", "d_2", "d_3"}


def test_stable_unique_id_creation() -> None:
    unique_ids = create_unique_id(_sales_df())

    assert unique_ids.iloc[0] == "item_a__CA_1"
    assert unique_ids.is_unique


def test_calendar_join() -> None:
    observations = _observations_with_calendar()

    assert "ds" in observations.columns
    assert observations["wm_yr_wk"].notna().all()


def test_state_specific_snap_mapping() -> None:
    observations = _observations_with_calendar()
    ca_day_two = observations[
        (observations["unique_id"] == "item_a__CA_1") & (observations["d"] == "d_2")
    ].iloc[0]
    tx_day_one = observations[
        (observations["unique_id"] == "item_c__TX_1") & (observations["d"] == "d_1")
    ].iloc[0]

    assert ca_day_two["snap"] == 1
    assert tx_day_one["snap"] == 1


def test_price_join() -> None:
    observations = join_prices(_observations_with_calendar(), _prices_df())

    priced = observations[
        (observations["unique_id"] == "item_a__CA_1") & (observations["d"] == "d_1")
    ].iloc[0]
    assert priced["sell_price"] == 2.0
    assert bool(priced["is_price_available"])


def test_missing_price_preservation() -> None:
    observations = join_prices(_observations_with_calendar(), _prices_df())

    missing = observations[
        (observations["unique_id"] == "item_b__CA_1") & (observations["d"] == "d_3")
    ].iloc[0]
    assert pd.isna(missing["sell_price"])
    assert not bool(missing["is_price_available"])


def test_data_quality_summary() -> None:
    observations = join_prices(_observations_with_calendar(), _prices_df())
    metadata = build_series_metadata(observations)
    quality = build_data_quality_summary(
        observations,
        metadata,
        _raw_input_paths(Path("data/raw")),
        ["d_1", "d_2", "d_3"],
        {"observations": "data/processed/test_observations.parquet"},
        "unit",
        42,
    )

    assert quality["selected_series_count"] == 4
    assert quality["observation_count"] == 12
    assert quality["missing_price_count"] == 6
    assert quality["missing_price_rate"] == 0.5
    assert quality["missing_price_percentage"] == 50.0
    assert all(
        0 <= value <= 1 for value in quality["missing_price_rate_by_series"].values()
    )
    assert all(
        0 <= value <= 100
        for value in quality["missing_price_percentage_by_series"].values()
    )
    assert all(
        0 <= value <= 1 for value in quality["missing_price_rate_by_store"].values()
    )
    assert all(
        0 <= value <= 100
        for value in quality["missing_price_percentage_by_store"].values()
    )
    assert "item_d__CA_1" in quality["series_with_entirely_zero_demand"]


def test_human_readable_percentage_formatting() -> None:
    assert format_percentage(0.14335394126738796) == "14.34%"


def test_manifest_generation(tmp_path: Path) -> None:
    observations = join_prices(_observations_with_calendar(), _prices_df())
    metadata = build_series_metadata(observations)
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    _write_fixture_csvs(raw_dir)
    manifest = build_manifest(
        _stockpilot_config(raw_dir, tmp_path / "data" / "processed"),
        _raw_input_paths(raw_dir),
        {"observations": "data/processed/test_observations.parquet"},
        observations,
        metadata,
        {"missing_price_count": 6, "missing_price_rate": 0.5},
    )

    assert manifest["deterministic_seed"] == 42
    assert manifest["raw_input_statement"] == "Raw files are original M5 inputs."
    assert "synthetic logistics variables" in manifest["synthetic_logistics_statement"]
    assert manifest["data_quality_metrics"]["missing_price_rate"] == 0.5
    for raw_metadata in manifest["raw_input_integrity"].values():
        assert not Path(raw_metadata["relative_path"]).is_absolute()
        assert raw_metadata["byte_size"] > 0
        assert len(raw_metadata["sha256"]) == 64


def test_raw_file_checksum_metadata_is_stable(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    _write_fixture_csvs(raw_dir)
    before = compute_raw_file_integrity(_raw_input_paths(raw_dir))
    after = compute_raw_file_integrity(_raw_input_paths(raw_dir))

    verify_raw_file_integrity_unchanged(before, after)
    assert before == after


def test_parquet_output_schema(tmp_path: Path) -> None:
    processed_dir = tmp_path / "data" / "processed"
    observations = join_prices(_observations_with_calendar(), _prices_df())
    metadata = build_series_metadata(observations)
    config = _stockpilot_config(tmp_path / "data" / "raw", processed_dir)
    paths = output_paths(config.dataset)
    quality = {"ok": True}
    manifest = {"ok": True}

    write_outputs(observations, metadata, quality, manifest, paths)
    read_back = pd.read_parquet(paths.observations)

    assert list(read_back.columns) == list(CANONICAL_OBSERVATION_COLUMNS)


def test_rejection_of_invalid_configuration() -> None:
    with pytest.raises(ValueError, match="greater than 0"):
        _dataset_config(max_series=0)


def test_raw_directory_remains_unchanged(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    _write_fixture_csvs(raw_dir)
    before = _raw_metadata(raw_dir)
    observations = join_prices(_observations_with_calendar(), _prices_df())
    metadata = build_series_metadata(observations)
    config = _stockpilot_config(raw_dir, tmp_path / "data" / "processed")
    paths = output_paths(config.dataset)

    write_outputs(observations, metadata, {"ok": True}, {"ok": True}, paths)

    assert _raw_metadata(raw_dir) == before


def test_output_directory_writes_only_under_data_processed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="data/processed"):
        _stockpilot_config(tmp_path / "data" / "raw", tmp_path / "outside")


def _calendar_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2011-01-29", "2011-01-30", "2011-01-31"],
            "wm_yr_wk": [11101, 11101, 11102],
            "weekday": ["Saturday", "Sunday", "Monday"],
            "wday": [1, 2, 3],
            "month": [1, 1, 1],
            "year": [2011, 2011, 2011],
            "d": ["d_1", "d_2", "d_3"],
            "event_name_1": ["", "Event", ""],
            "event_type_1": ["", "Sporting", ""],
            "event_name_2": ["", "", ""],
            "event_type_2": ["", "", ""],
            "snap_CA": [0, 1, 0],
            "snap_TX": [1, 0, 1],
            "snap_WI": [0, 0, 1],
        }
    )


def _sales_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [
                "item_a_CA_1_evaluation",
                "item_b_CA_1_evaluation",
                "item_c_TX_1_evaluation",
                "item_d_CA_1_evaluation",
            ],
            "item_id": ["item_a", "item_b", "item_c", "item_d"],
            "dept_id": ["HOBBIES_1", "HOBBIES_1", "FOODS_1", "HOBBIES_2"],
            "cat_id": ["HOBBIES", "HOBBIES", "FOODS", "HOBBIES"],
            "store_id": ["CA_1", "CA_1", "TX_1", "CA_1"],
            "state_id": ["CA", "CA", "TX", "CA"],
            "d_1": [1, 0, 2, 0],
            "d_2": [0, 1, 0, 0],
            "d_3": [3, 0, 1, 0],
        }
    )


def _identifier_df() -> pd.DataFrame:
    identifiers = _sales_df()[
        ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    ]
    identifiers = identifiers.copy()
    identifiers["source_row_number"] = range(len(identifiers))
    return identifiers


def _stratified_identifier_df() -> pd.DataFrame:
    records: list[dict[str, object]] = []
    source_row_number = 0
    strata = (
        ("FOODS", "FOODS_1"),
        ("FOODS", "FOODS_2"),
        ("HOBBIES", "HOBBIES_1"),
        ("HOUSEHOLD", "HOUSEHOLD_1"),
    )
    for store_id, state_id in (("CA_1", "CA"), ("TX_1", "TX"), ("WI_1", "WI")):
        for cat_id, dept_id in strata:
            for item_index in range(12):
                item_id = f"{dept_id}_{item_index:03d}"
                records.append(
                    {
                        "id": f"{item_id}_{store_id}_evaluation",
                        "item_id": item_id,
                        "dept_id": dept_id,
                        "cat_id": cat_id,
                        "store_id": store_id,
                        "state_id": state_id,
                        "source_row_number": source_row_number,
                    }
                )
                source_row_number += 1
    return pd.DataFrame(records)


def _undersized_strata_identifier_df() -> pd.DataFrame:
    records: list[dict[str, object]] = []
    source_row_number = 0
    strata = (
        ("FOODS", "FOODS_1", 1),
        ("HOBBIES", "HOBBIES_1", 1),
        ("HOUSEHOLD", "HOUSEHOLD_1", 10),
        ("HOUSEHOLD", "HOUSEHOLD_2", 10),
    )
    for cat_id, dept_id, count in strata:
        for item_index in range(count):
            item_id = f"{dept_id}_{item_index:03d}"
            records.append(
                {
                    "id": f"{item_id}_CA_1_evaluation",
                    "item_id": item_id,
                    "dept_id": dept_id,
                    "cat_id": cat_id,
                    "store_id": "CA_1",
                    "state_id": "CA",
                    "source_row_number": source_row_number,
                }
            )
            source_row_number += 1
    return pd.DataFrame(records)


def _prices_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "store_id": ["CA_1", "CA_1", "TX_1"],
            "item_id": ["item_a", "item_b", "item_c"],
            "wm_yr_wk": [11101, 11101, 11101],
            "sell_price": [2.0, 3.0, 4.0],
        }
    )


def _observations_with_calendar() -> pd.DataFrame:
    long_sales = reshape_sales_long(_sales_df(), ["d_1", "d_2", "d_3"])
    return join_calendar(long_sales, validate_calendar(_calendar_df()))


def _dataset_config(
    max_series: int,
    sampling_strategy: str = "first",
    store_ids: tuple[str, ...] | None = None,
    department_ids: tuple[str, ...] | None = None,
    category_ids: tuple[str, ...] | None = None,
) -> DatasetConfig:
    return DatasetConfig(
        raw_calendar_path="data/raw/calendar.csv",
        raw_price_path="data/raw/sell_prices.csv",
        raw_sales_path="data/raw/sales_train_evaluation.csv",
        processed_output_dir="data/processed",
        store_ids=store_ids,
        department_ids=department_ids,
        category_ids=category_ids,
        max_series=max_series,
        sampling_strategy=sampling_strategy,
        output_filename_prefix="unit",
    )


def _stockpilot_config(raw_dir: Path, processed_dir: Path) -> StockPilotConfig:
    return StockPilotConfig(
        random_seed=42,
        dataset=DatasetConfig(
            raw_calendar_path=str(raw_dir / "calendar.csv"),
            raw_price_path=str(raw_dir / "sell_prices.csv"),
            raw_sales_path=str(raw_dir / "sales_train_evaluation.csv"),
            processed_output_dir=str(processed_dir),
            store_ids=None,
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
            required_raw_files=EXPECTED_RAW_FILENAMES,
            load_full_raw_data=False,
        ),
    )


def _raw_input_paths(raw_dir: Path) -> RawInputPaths:
    return RawInputPaths(
        calendar=raw_dir / "calendar.csv",
        prices=raw_dir / "sell_prices.csv",
        sales=raw_dir / "sales_train_evaluation.csv",
    )


def _write_fixture_csvs(raw_dir: Path) -> None:
    _calendar_df().to_csv(raw_dir / "calendar.csv", index=False)
    _prices_df().to_csv(raw_dir / "sell_prices.csv", index=False)
    _sales_df().to_csv(raw_dir / "sales_train_evaluation.csv", index=False)


def _raw_metadata(raw_dir: Path) -> dict[str, tuple[int, int]]:
    return {
        path.name: (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(raw_dir.glob("*.csv"))
    }
