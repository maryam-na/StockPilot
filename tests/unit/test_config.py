from pathlib import Path

import pandas as pd
import pytest

from stockpilot.config import ConfigFileNotFoundError, ConfigLoadError, load_config
from stockpilot.data.io import output_paths
from stockpilot.evaluation.candidate_backtesting import candidate_artifact_paths
from stockpilot.evaluation.windows import calculate_rolling_windows
from stockpilot.inventory.artifacts import (
    expected_inventory_row_counts,
    inventory_artifact_paths,
)
from stockpilot.optimization.artifacts import (
    expected_optimization_row_counts,
    optimization_artifact_paths,
)
from stockpilot.uncertainty.artifacts import probabilistic_artifact_paths


def test_load_base_yaml() -> None:
    config = load_config("base.yaml")

    assert config.random_seed == 42
    assert config.dataset.max_series == 300
    assert config.forecasting.horizon == 28
    assert config.validation.rolling_windows == 4
    assert config.forecasting.prediction_interval_levels == (0.80, 0.95)
    assert config.forecasting.autoets_enabled
    assert config.forecasting.autoets_season_length == 7
    assert config.forecasting.lightgbm_enabled
    assert config.forecasting.lightgbm_parameters.objective == "poisson"
    assert config.forecasting.lightgbm_parameters.n_estimators == 300
    assert config.forecasting.lag_features == (1, 7, 14, 28)
    assert config.uncertainty.enabled
    assert config.uncertainty.method == "symmetric_split_conformal"
    assert config.uncertainty.nominal_levels == (0.80, 0.95)
    assert config.uncertainty.calibration_windows == 4
    assert config.uncertainty.minimum_residual_count == 30
    assert config.inventory_simulation.enabled
    assert config.inventory_simulation.service_mode == "lost_sales"
    assert config.inventory_simulation.simulation_replications == 50
    assert config.inventory_simulation.simulation_horizon_days == 28


def test_load_demo_yaml() -> None:
    config = load_config("configs/demo.yaml")

    assert config.random_seed == 42
    assert config.dataset.max_series == 20
    assert config.forecasting.horizon == 28
    assert config.validation.rolling_windows == 2
    assert config.forecasting.autoets_enabled
    assert config.forecasting.lightgbm_enabled
    assert config.forecasting.price_feature_scenario == "carried_forward"
    assert config.uncertainty.calibration_horizon == 28
    assert config.uncertainty.insufficient_residual_policy == "model_pooled_fallback"
    assert config.inventory_simulation.review_period_days == 7
    assert config.inventory_simulation.probabilistic_interval_level == 0.95
    assert config.optimization.enabled
    assert config.optimization.solver == "cp_sat"
    assert config.optimization.solver_workers == 1
    assert len(config.optimization.source_policy_models) == 3
    assert set(config.optimization.constraint_scenarios) == {
        "nonbinding",
        "balanced",
        "tight",
    }


def test_load_portfolio_yaml() -> None:
    config = load_config("configs/portfolio.yaml")

    assert config.random_seed == 42
    assert config.dataset.store_ids == ("CA_1", "TX_1", "WI_1")
    assert config.dataset.max_series == 300
    assert config.dataset.sampling_strategy == "stratified"
    assert config.dataset.output_filename_prefix == "m5_portfolio"
    assert config.validation.rolling_windows == 4
    assert config.forecasting.horizon == 28
    assert config.inventory_simulation.simulation_replications == 20
    assert config.inventory_simulation.review_period_days == 7
    assert config.optimization.solver_workers == 1
    assert len(config.optimization.source_policy_models) == 3
    assert set(config.optimization.constraint_scenarios) == {
        "nonbinding",
        "balanced",
        "tight",
    }


def test_demo_configuration_remains_unchanged() -> None:
    config = load_config("configs/demo.yaml")

    assert config.dataset.store_ids == ("CA_1",)
    assert config.dataset.max_series == 20
    assert config.dataset.sampling_strategy == "first"
    assert config.dataset.output_filename_prefix == "m5_demo"


def test_portfolio_artifact_paths_use_portfolio_prefix() -> None:
    config = load_config("configs/portfolio.yaml")
    prepared = output_paths(config.dataset)
    candidate = candidate_artifact_paths(config.dataset.output_filename_prefix)
    probabilistic = probabilistic_artifact_paths(config.dataset.output_filename_prefix)
    inventory = inventory_artifact_paths(config.dataset.output_filename_prefix)
    optimization = optimization_artifact_paths(config.dataset.output_filename_prefix)

    assert prepared.observations.name == "m5_portfolio_observations.parquet"
    assert candidate.forecasts.name == "m5_portfolio_candidate_backtest.parquet"
    assert probabilistic.forecasts.name == "m5_portfolio_probabilistic_backtest.parquet"
    assert inventory.summary.name == "m5_portfolio_inventory_summary.parquet"
    assert optimization.decisions.name == "m5_portfolio_optimization_decisions.parquet"


def test_portfolio_expected_row_count_formulas() -> None:
    config = load_config("configs/portfolio.yaml")
    model_count = (
        3
        + int(config.forecasting.autoets_enabled)
        + int(config.forecasting.lightgbm_enabled)
    )

    assert (
        config.dataset.max_series
        * config.validation.rolling_windows
        * config.forecasting.horizon
        * model_count
        == 168000
    )

    cutoffs = pd.date_range("2020-01-01", periods=4, freq="28D")
    scenarios = pd.DataFrame(
        {
            "unique_id": [
                f"sku_{series:03d}__{store_id}"
                for cutoff in cutoffs
                for store_id in ("CA_1", "TX_1", "WI_1")
                for series in range(100)
            ],
            "cutoff": [
                cutoff
                for cutoff in cutoffs
                for _store_id in ("CA_1", "TX_1", "WI_1")
                for _series in range(100)
            ],
        }
    )
    inventory_expected = expected_inventory_row_counts(
        scenarios=scenarios,
        config=config,
    )
    assert inventory_expected["replication_metrics"] == 264000
    assert inventory_expected["summary"] == 13200
    assert inventory_expected["daily_trace"] == 369600

    portfolio_constraints = pd.DataFrame(
        {
            "store_id": [
                store_id for cutoff in cutoffs for store_id in ("CA_1", "TX_1", "WI_1")
            ],
            "cutoff": [cutoff for cutoff in cutoffs for _store_id in range(3)],
        }
    )
    decisions = scenarios[["unique_id", "cutoff"]].copy()
    optimization_expected = expected_optimization_row_counts(
        portfolio_constraints=portfolio_constraints,
        decisions=decisions,
        config=config,
    )
    assert optimization_expected["optimization_decisions"] == 864000
    assert optimization_expected["optimization_run_summary"] == 8640
    assert optimization_expected["optimized_inventory_replication_metrics"] == 216000
    assert optimization_expected["optimized_inventory_summary"] == 10800
    assert optimization_expected["optimized_inventory_daily_trace"] == 302400


def test_portfolio_validation_windows_exclude_final_holdout() -> None:
    config = load_config("configs/portfolio.yaml")
    windows = calculate_rolling_windows(
        pd.date_range("2011-01-29", periods=1941, freq="D"),
        config.forecasting,
        config.validation,
        max_required_history=28,
    )

    assert len(windows) == 4
    assert windows[-1].validation_end < windows[-1].final_holdout_start
    assert windows[-1].final_holdout_start == pd.Timestamp("2016-04-25")
    assert windows[-1].final_holdout_end == pd.Timestamp("2016-05-22")


def test_project_local_uv_cache_is_configured() -> None:
    gitignore = Path(".gitignore").read_text(encoding="utf-8")
    makefile = Path("Makefile").read_text(encoding="utf-8")

    assert ".uv-cache/" in gitignore
    assert "UV_CACHE_DIR ?= .uv-cache" in makefile
    assert "export UV_CACHE_DIR" in makefile


def test_reject_nondeterministic_optimization_worker_count(tmp_path: Path) -> None:
    invalid_config = tmp_path / "invalid_optimization_workers.yaml"
    invalid_config.write_text(
        _valid_config_yaml()
        + """
optimization:
  enabled: true
  solver: cp_sat
  solver_workers: 2
""",
        encoding="utf-8",
    )

    with pytest.raises(ConfigLoadError, match="solver_workers"):
        load_config(invalid_config)


def test_reject_unsupported_optimization_source_combination(tmp_path: Path) -> None:
    invalid_config = tmp_path / "invalid_optimization_source.yaml"
    invalid_config.write_text(
        _valid_config_yaml()
        + """
optimization:
  enabled: true
  solver: cp_sat
  source_policy_models:
    - policy: point_forecast
      forecast_model: imaginary_model
""",
        encoding="utf-8",
    )

    with pytest.raises(ConfigLoadError, match="source_policy_models"):
        load_config(invalid_config)


def test_reject_unsupported_inventory_simulation_service_mode(tmp_path: Path) -> None:
    invalid_config = tmp_path / "invalid_inventory_service_mode.yaml"
    invalid_config.write_text(
        _valid_config_yaml()
        + """
inventory_simulation:
  enabled: true
  service_mode: backorder
  simulation_horizon_days: 28
""",
        encoding="utf-8",
    )

    with pytest.raises(ConfigLoadError, match="service_mode"):
        load_config(invalid_config)


def test_reject_invalid_forecast_horizon(tmp_path: Path) -> None:
    invalid_config = tmp_path / "invalid_horizon.yaml"
    invalid_config.write_text(
        """
random_seed: 42
dataset:
  raw_calendar_path: data/raw/calendar.csv
  raw_price_path: data/raw/sell_prices.csv
  raw_sales_path: data/raw/sales_train_evaluation.csv
  processed_output_dir: data/processed
  store_ids: [CA_1]
  department_ids: null
  category_ids: null
  max_series: 20
  sampling_strategy: first
  output_filename_prefix: invalid_test
  raw_files:
    - calendar.csv
    - sell_prices.csv
    - sales_train_evaluation.csv
forecasting:
  horizon: 0
  seasonal_naive_periods: [7, 28]
  prediction_interval_levels: [0.80, 0.95]
  price_feature_scenario: carried_forward
validation:
  rolling_windows: 2
  rolling_step_size: 28
  final_holdout_days: 28
synthetic_logistics:
  enabled: false
  scenario_name: synthetic_placeholder_demo
  scenario_version: synthetic-placeholder-demo-v1
  service_mode: lost_sales
  synthetic_lead_time_mean_days: 7.0
  synthetic_lead_time_std_days: 2.0
  synthetic_initial_on_hand_inventory_days: 14.0
  synthetic_units_on_order_days: 0.0
  synthetic_backorders_units: 0
  synthetic_holding_cost_per_unit_day: 0.01
  synthetic_stockout_cost_per_unit: 1.00
  synthetic_fixed_order_cost: 25.00
  synthetic_purchase_cost_multiplier: 0.60
  synthetic_minimum_order_quantity: 1
  synthetic_case_pack_size: 1
  synthetic_supplier_capacity_units: 1000
  synthetic_purchasing_budget: 5000.00
  synthetic_warehouse_capacity_units: 10000
inventory:
  enabled: false
  review_period_days: 7
  default_service_mode: lost_sales
  policies:
    - historical_average
    - point_forecast
    - probabilistic_forecast
application:
  title: StockPilot Demo
  status: data_preparation_ready
  required_raw_files:
    - calendar.csv
    - sell_prices.csv
    - sales_train_evaluation.csv
  load_full_raw_data: false
""",
        encoding="utf-8",
    )

    with pytest.raises(ConfigLoadError, match="horizon"):
        load_config(invalid_config)


def test_reject_invalid_candidate_feature_settings(tmp_path: Path) -> None:
    invalid_config = tmp_path / "invalid_lag.yaml"
    invalid_config.write_text(
        _valid_config_yaml().replace(
            "lag_features: [1, 7, 14, 28]", "lag_features: [0]"
        ),
        encoding="utf-8",
    )

    with pytest.raises(ConfigLoadError, match="lag_features"):
        load_config(invalid_config)


def test_reject_invalid_lightgbm_estimator_count(tmp_path: Path) -> None:
    invalid_config = tmp_path / "invalid_estimators.yaml"
    invalid_config.write_text(
        _valid_config_yaml().replace("n_estimators: 300", "n_estimators: -1"),
        encoding="utf-8",
    )

    with pytest.raises(ConfigLoadError, match="n_estimators"):
        load_config(invalid_config)


def test_reject_invalid_uncertainty_levels(tmp_path: Path) -> None:
    invalid_config = tmp_path / "invalid_uncertainty.yaml"
    invalid_config.write_text(
        _valid_config_yaml()
        + """
uncertainty:
  enabled: true
  method: symmetric_split_conformal
  nominal_levels: [0.95, 0.80]
  calibration_windows: 4
  calibration_horizon: 28
  calibration_step_size: 28
  residual_grouping: [model, horizon_step]
  minimum_residual_count: 30
  insufficient_residual_policy: model_pooled_fallback
  lower_bound: 0
  quantile_method: higher
""",
        encoding="utf-8",
    )

    with pytest.raises(ConfigLoadError, match="nominal_levels"):
        load_config(invalid_config)


def test_reject_missing_configuration_file(tmp_path: Path) -> None:
    missing_config = tmp_path / "missing.yaml"

    with pytest.raises(ConfigFileNotFoundError):
        load_config(missing_config)


def _valid_config_yaml() -> str:
    return """
random_seed: 42
dataset:
  raw_calendar_path: data/raw/calendar.csv
  raw_price_path: data/raw/sell_prices.csv
  raw_sales_path: data/raw/sales_train_evaluation.csv
  processed_output_dir: data/processed
  store_ids: [CA_1]
  department_ids: null
  category_ids: null
  max_series: 20
  sampling_strategy: first
  output_filename_prefix: valid_test
  raw_files:
    - calendar.csv
    - sell_prices.csv
    - sales_train_evaluation.csv
forecasting:
  horizon: 28
  seasonal_naive_periods: [7, 28]
  prediction_interval_levels: [0.80, 0.95]
  price_feature_scenario: carried_forward
  autoets_enabled: true
  autoets_season_length: 7
  lightgbm_enabled: true
  lightgbm_parameters:
    objective: poisson
    learning_rate: 0.05
    n_estimators: 300
    num_leaves: 31
    max_depth: -1
    min_child_samples: 20
    subsample: 0.9
    colsample_bytree: 0.9
    reg_alpha: 0.0
    reg_lambda: 0.1
    random_state: 42
    verbosity: -1
  lag_features: [1, 7, 14, 28]
  rolling_transforms:
    - {lag: 1, statistic: mean, window: 7}
    - {lag: 1, statistic: mean, window: 28}
    - {lag: 1, statistic: std, window: 7}
    - {lag: 1, statistic: std, window: 28}
  date_features: [day_of_week, day_of_month, month, week_of_year, is_weekend]
  static_features: [item_id, dept_id, cat_id, store_id, state_id]
  known_in_advance_features:
    - snap
    - event_name_1_present
    - event_name_2_present
    - event_type_1
    - event_type_2
  nonnegative_clipping: true
  number_of_threads: 2
validation:
  rolling_windows: 2
  rolling_step_size: 28
  final_holdout_days: 28
synthetic_logistics:
  enabled: false
  scenario_name: synthetic_placeholder_demo
  scenario_version: synthetic-placeholder-demo-v1
  service_mode: lost_sales
  synthetic_lead_time_mean_days: 7.0
  synthetic_lead_time_std_days: 2.0
  synthetic_initial_on_hand_inventory_days: 14.0
  synthetic_units_on_order_days: 0.0
  synthetic_backorders_units: 0
  synthetic_holding_cost_per_unit_day: 0.01
  synthetic_stockout_cost_per_unit: 1.00
  synthetic_fixed_order_cost: 25.00
  synthetic_purchase_cost_multiplier: 0.60
  synthetic_minimum_order_quantity: 1
  synthetic_case_pack_size: 1
  synthetic_supplier_capacity_units: 1000
  synthetic_purchasing_budget: 5000.00
  synthetic_warehouse_capacity_units: 10000
inventory:
  enabled: false
  review_period_days: 7
  default_service_mode: lost_sales
  policies:
    - historical_average
    - point_forecast
    - probabilistic_forecast
application:
  title: StockPilot Demo
  status: data_preparation_ready
  required_raw_files:
    - calendar.csv
    - sell_prices.csv
    - sales_train_evaluation.csv
  load_full_raw_data: false
"""
