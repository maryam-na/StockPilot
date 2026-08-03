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
    LightGBMParameters,
    RollingTransformConfig,
    StockPilotConfig,
    SyntheticLogisticsConfig,
    ValidationConfig,
    load_config,
)
from stockpilot.evaluation.candidate_backtesting import (
    run_candidate_backtest,
    write_candidate_artifacts,
)
from stockpilot.forecasting.covariates import (
    FeatureGenerationError,
    build_lightgbm_feature_frames,
    build_target_feature_table,
)
from stockpilot.forecasting.diagnostics import DIAGNOSTIC_COLUMNS
from stockpilot.forecasting.mlforecast_model import (
    LightGBMGlobalModel,
    validate_lightgbm_parameters,
)
from stockpilot.forecasting.statistical import (
    AutoETSForecastError,
    AutoETSModel,
    finalize_autoets_forecast,
)
from stockpilot.ui.artifact_loader import load_candidate_metrics_summary


def test_autoets_produces_required_schema_and_dates() -> None:
    panel = _panel(periods=70, series=("item_a",))
    cutoff = pd.Timestamp("2020-02-29")

    forecast = AutoETSModel(season_length=7).predict(panel, cutoff, horizon=5)

    assert {
        "unique_id",
        "ds",
        "cutoff",
        "horizon_step",
        "model",
        "prediction",
        "raw_prediction",
        "prediction_was_clipped",
    } <= set(forecast.columns)
    assert forecast["ds"].tolist() == list(pd.date_range("2020-03-01", periods=5))
    assert forecast["model"].unique().tolist() == ["autoets_7"]
    assert (forecast["prediction"] >= 0).all()


def test_autoets_uses_only_history_through_cutoff() -> None:
    panel = _panel(periods=70, series=("item_a",))
    cutoff = pd.Timestamp("2020-02-29")
    perturbed = panel.copy()
    perturbed.loc[perturbed["ds"] > cutoff, "y"] = 999

    first = AutoETSModel(season_length=7).predict(panel, cutoff, horizon=5)
    second = AutoETSModel(season_length=7).predict(perturbed, cutoff, horizon=5)

    pd.testing.assert_series_equal(
        first["prediction"],
        second["prediction"],
        check_names=False,
    )


def test_autoets_negative_clipping_is_recorded() -> None:
    raw = pd.DataFrame(
        {
            "unique_id": ["item_a__CA_1", "item_a__CA_1"],
            "ds": pd.date_range("2020-03-01", periods=2),
            "autoets_7": [-1.5, 2.0],
        }
    )

    forecast = finalize_autoets_forecast(
        raw_forecast=raw,
        unique_id="item_a__CA_1",
        cutoff=pd.Timestamp("2020-02-29"),
        future_dates=pd.date_range("2020-03-01", periods=2),
        model_name="autoets_7",
        nonnegative_clipping=True,
    )

    assert forecast["raw_prediction"].tolist() == [-1.5, 2.0]
    assert forecast["prediction"].tolist() == [0.0, 2.0]
    assert forecast["prediction_was_clipped"].tolist() == [True, False]


def test_autoets_failure_reporting() -> None:
    history = _panel(periods=5, series=("item_a",))
    model = AutoETSModel(season_length=7)

    with pytest.raises(AutoETSForecastError, match="failed for series"):
        model.predict(history, pd.Timestamp("2020-01-05"), horizon=2)

    diagnostics = model.last_diagnostics
    assert diagnostics["failed_series_count"] == 1
    assert diagnostics["failure_details"][0]["unique_id"] == "item_a__CA_1"


def test_lag_and_rolling_features_exclude_target_day() -> None:
    history = pd.DataFrame(
        {
            "unique_id": ["sku"] * 6,
            "ds": pd.date_range("2020-01-01", periods=6),
            "y": [1, 2, 3, 4, 5, 100],
        }
    )

    features = build_target_feature_table(
        history,
        lags=(1,),
        rolling_transforms=(
            RollingTransformConfig(lag=1, statistic="mean", window=3),
            RollingTransformConfig(lag=1, statistic="std", window=3),
        ),
    )
    row = features.loc[features["ds"] == pd.Timestamp("2020-01-05")].iloc[0]

    assert row["lag1"] == 4
    assert row["rolling_mean_lag1_window_size3"] == pytest.approx(3.0)
    assert row["rolling_std_lag1_window_size3"] == pytest.approx(
        pd.Series([2, 3, 4]).std()
    )


def test_lightgbm_forecast_schema_and_fixed_parameters() -> None:
    panel = _panel()
    cutoff = pd.Timestamp("2020-03-10")
    model = LightGBMGlobalModel(panel, _forecasting_config(), random_seed=42)

    forecast = model.predict(panel.loc[panel["ds"] <= cutoff], cutoff, horizon=5)
    params = validate_lightgbm_parameters(
        _forecasting_config().lightgbm_parameters,
        random_seed=42,
        n_jobs=2,
    )

    assert {"forecast_sell_price", "price_was_available_at_cutoff"} <= set(
        forecast.columns
    )
    assert forecast["model"].unique().tolist() == ["lightgbm_global"]
    assert forecast["ds"].min() == pd.Timestamp("2020-03-11")
    assert params["objective"] == "poisson"
    assert params["n_estimators"] == 300


def test_lightgbm_recursive_forecast_ignores_future_targets() -> None:
    panel = _panel()
    cutoff = pd.Timestamp("2020-03-10")
    perturbed = panel.copy()
    perturbed.loc[perturbed["ds"] > cutoff, "y"] = 999

    first = LightGBMGlobalModel(panel, _forecasting_config(), 42).predict(
        panel.loc[panel["ds"] <= cutoff],
        cutoff,
        horizon=5,
    )
    second = LightGBMGlobalModel(perturbed, _forecasting_config(), 42).predict(
        perturbed.loc[perturbed["ds"] <= cutoff],
        cutoff,
        horizon=5,
    )

    pd.testing.assert_series_equal(
        first["prediction"],
        second["prediction"],
        check_names=False,
    )


def test_future_actual_price_changes_do_not_change_lightgbm_predictions() -> None:
    panel = _panel()
    cutoff = pd.Timestamp("2020-03-10")
    perturbed = panel.copy()
    perturbed.loc[perturbed["ds"] > cutoff, "sell_price"] = 99.0

    first = LightGBMGlobalModel(panel, _forecasting_config(), 42).predict(
        panel.loc[panel["ds"] <= cutoff],
        cutoff,
        horizon=5,
    )
    second = LightGBMGlobalModel(perturbed, _forecasting_config(), 42).predict(
        perturbed.loc[perturbed["ds"] <= cutoff],
        cutoff,
        horizon=5,
    )

    pd.testing.assert_series_equal(
        first["prediction"],
        second["prediction"],
        check_names=False,
    )
    pd.testing.assert_series_equal(
        first["forecast_sell_price"],
        second["forecast_sell_price"],
        check_names=False,
    )


def test_carried_forward_price_uses_last_pre_cutoff_price() -> None:
    panel = _panel()
    cutoff = pd.Timestamp("2020-03-10")

    frames = build_lightgbm_feature_frames(
        panel,
        panel.loc[panel["ds"] <= cutoff],
        cutoff,
        horizon=3,
        config=_forecasting_config(),
    )
    item_a = frames.future.loc[frames.future["unique_id"] == "item_a__CA_1"]

    assert item_a["forecast_sell_price"].tolist() == [2.0, 2.0, 2.0]
    assert item_a["days_since_last_known_price"].tolist() == [1, 2, 3]


def test_series_without_pre_cutoff_price_remains_missing() -> None:
    panel = _panel()
    cutoff = pd.Timestamp("2020-03-10")

    frames = build_lightgbm_feature_frames(
        panel,
        panel.loc[panel["ds"] <= cutoff],
        cutoff,
        horizon=3,
        config=_forecasting_config(),
    )
    item_b = frames.future.loc[frames.future["unique_id"] == "item_b__CA_1"]

    assert item_b["forecast_sell_price"].isna().all()
    assert not item_b["price_was_available_at_cutoff"].any()
    assert item_b["forecast_sell_price_missing"].tolist() == [1, 1, 1]


def test_calendar_and_event_features_are_generated_consistently() -> None:
    panel = _panel()
    cutoff = pd.Timestamp("2020-03-10")

    frames = build_lightgbm_feature_frames(
        panel,
        panel.loc[panel["ds"] <= cutoff],
        cutoff,
        horizon=3,
        config=_forecasting_config(),
    )
    first_future = frames.future.iloc[0]

    assert first_future["day_of_week"] == 2
    assert first_future["day_of_month"] == 11
    assert first_future["month"] == 3
    assert first_future["is_weekend"] == 0
    assert "event_type_1_code" in frames.dynamic_features
    assert frames.encoder_mapping["event_type_1"]["Sporting"] >= 2


def test_static_metadata_must_remain_constant() -> None:
    panel = _panel()
    cutoff = pd.Timestamp("2020-03-10")
    changed = panel.copy()
    changed.loc[
        (changed["unique_id"] == "item_a__CA_1") & (changed["ds"] > cutoff),
        "dept_id",
    ] = "CHANGED"

    with pytest.raises(FeatureGenerationError, match="static metadata changed"):
        build_lightgbm_feature_frames(
            changed,
            changed.loc[changed["ds"] <= cutoff],
            cutoff,
            horizon=3,
            config=_forecasting_config(),
        )


def test_current_demo_expected_candidate_row_count_is_5600() -> None:
    config = load_config("configs/demo.yaml")
    model_count = (
        3
        + int(config.forecasting.autoets_enabled)
        + int(config.forecasting.lightgbm_enabled)
    )

    assert config.dataset.max_series == 20
    assert config.validation.rolling_windows == 2
    assert config.forecasting.horizon == 28
    assert config.dataset.max_series * 2 * 28 * model_count == 5600


def test_feature_contract_and_candidate_artifact_schemas(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel = _panel(periods=120, series=("item_a", "item_c"))
    config = _stockpilot_config(tmp_path / "data" / "raw", tmp_path / "data/processed")
    backtest, importance = run_candidate_backtest(panel, config)
    written = write_candidate_artifacts(
        backtest,
        importance,
        config,
        "unit.yaml",
        artifact_root=tmp_path / "artifacts",
    )
    monkeypatch.setattr(
        "stockpilot.ui.artifact_loader.artifacts_dir",
        lambda: tmp_path / "artifacts",
    )

    contract = json.loads(written.artifact_paths.feature_contract.read_text())
    diagnostics = json.loads(written.artifact_paths.diagnostics.read_text())
    importance_rows = json.loads(written.artifact_paths.feature_importance.read_text())
    summary = load_candidate_metrics_summary(prefix="unit")

    assert {"entries", "forbidden_forecasting_inputs"} <= set(contract)
    assert {"feature_name", "availability_rule", "used_by_lightgbm"} <= set(
        contract["entries"][0]
    )
    assert set(DIAGNOSTIC_COLUMNS) <= set(diagnostics[0])
    assert {"feature", "gain_importance", "split_importance"} <= set(importance_rows[0])
    assert summary is not None
    assert len(backtest.forecasts) == 2 * 2 * 28 * 5


def _panel(
    periods: int = 100,
    series: tuple[str, ...] = ("item_a", "item_b", "item_c"),
) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=periods, freq="D")
    rows: list[dict[str, object]] = []
    for item_id in series:
        for index, date in enumerate(dates):
            rows.append(
                {
                    "unique_id": f"{item_id}__CA_1",
                    "ds": date,
                    "y": _demand(item_id, index),
                    "d": f"d_{index + 1}",
                    "item_id": item_id,
                    "dept_id": "HOBBIES_1" if item_id != "item_c" else "FOODS_1",
                    "cat_id": "HOBBIES" if item_id != "item_c" else "FOODS",
                    "store_id": "CA_1",
                    "state_id": "CA",
                    "wm_yr_wk": 1000 + index // 7,
                    "weekday": date.day_name(),
                    "wday": int(date.dayofweek + 1),
                    "month": int(date.month),
                    "year": int(date.year),
                    "event_name_1": "SportEvent" if index % 21 == 0 else "",
                    "event_type_1": "Sporting" if index % 21 == 0 else "",
                    "event_name_2": "",
                    "event_type_2": "",
                    "snap": int(index % 10 in {0, 1}),
                    "sell_price": _price(item_id, index),
                    "is_price_available": not math.isnan(_price(item_id, index)),
                }
            )
    return pd.DataFrame(rows)


def _demand(item_id: str, index: int) -> int:
    if item_id == "item_b":
        return 1 if index % 14 == 0 else 0
    if item_id == "item_c":
        return 6 + (index % 7)
    return 1 + (index % 7)


def _price(item_id: str, index: int) -> float:
    if item_id == "item_b":
        return math.nan
    if item_id == "item_c" and index % 9 == 0:
        return math.nan
    return 2.0 if item_id == "item_a" else 3.0


def _forecasting_config() -> ForecastingConfig:
    return ForecastingConfig(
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
    )


def _stockpilot_config(raw_dir: Path, processed_dir: Path) -> StockPilotConfig:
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
            output_filename_prefix="unit",
        ),
        forecasting=_forecasting_config(),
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
