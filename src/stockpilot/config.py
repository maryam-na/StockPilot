"""Typed YAML configuration loading for StockPilot."""

from pathlib import Path
from typing import Any, Literal, Self, cast

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from stockpilot.paths import EXPECTED_RAW_FILENAMES, configs_dir, project_root

PriceFeatureScenario = Literal["carried_forward", "origin_known", "planned_price"]
LightGBMObjective = Literal["poisson"]
RollingTransformName = Literal["mean", "std"]
UncertaintyMethod = Literal["symmetric_split_conformal"]
ResidualGroupingName = Literal["model", "horizon_step"]
InsufficientResidualPolicy = Literal["model_pooled_fallback"]
QuantileMethod = Literal["higher"]
ServiceMode = Literal["lost_sales", "backorder"]
SamplingStrategy = Literal["first", "random", "stratified"]
PolicyName = Literal[
    "historical_average",
    "point_forecast",
    "probabilistic_forecast",
]
InventorySimulationServiceMode = Literal["lost_sales"]
OptimizationSolverName = Literal["cp_sat"]
InventoryEventName = Literal[
    "receive_arrivals",
    "review_and_order",
    "realize_demand",
    "calculate_end_of_day_costs",
]

_ALLOWED_OPTIMIZATION_SOURCE_COMBINATIONS: frozenset[tuple[str, str]] = frozenset(
    {
        ("historical_average", "historical_benchmark"),
        ("point_forecast", "last_value"),
        ("point_forecast", "seasonal_naive_7"),
        ("point_forecast", "seasonal_naive_28"),
        ("point_forecast", "autoets_7"),
        ("point_forecast", "lightgbm_global"),
        ("probabilistic_forecast", "last_value"),
        ("probabilistic_forecast", "seasonal_naive_7"),
        ("probabilistic_forecast", "seasonal_naive_28"),
        ("probabilistic_forecast", "autoets_7"),
        ("probabilistic_forecast", "lightgbm_global"),
    }
)


class ConfigFileNotFoundError(FileNotFoundError):
    """Raised when a requested YAML configuration file is missing."""


class ConfigLoadError(ValueError):
    """Raised when a YAML configuration file cannot be parsed or validated."""


class StrictModel(BaseModel):
    """Base model that forbids undeclared configuration keys."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class DatasetConfig(StrictModel):
    """Configuration for raw M5 dataset selection."""

    raw_calendar_path: str = "data/raw/calendar.csv"
    raw_price_path: str = "data/raw/sell_prices.csv"
    raw_sales_path: str = "data/raw/sales_train_evaluation.csv"
    processed_output_dir: str = "data/processed"
    store_ids: tuple[str, ...] | None = None
    department_ids: tuple[str, ...] | None = None
    category_ids: tuple[str, ...] | None = None
    max_series: int = Field(gt=0, le=500)
    sampling_strategy: SamplingStrategy = "first"
    output_filename_prefix: str
    raw_files: tuple[str, str, str] = EXPECTED_RAW_FILENAMES

    @field_validator("raw_calendar_path", "raw_price_path", "raw_sales_path")
    @classmethod
    def validate_raw_path_not_empty(cls, value: str) -> str:
        """Require explicit non-empty raw input paths."""
        if not value.strip():
            raise ValueError("raw input paths must not be empty")
        return value

    @field_validator("processed_output_dir")
    @classmethod
    def validate_processed_output_dir(cls, value: str) -> str:
        """Require generated data to be written under data/processed."""
        normalized = value.strip().rstrip("/")
        parts = Path(normalized).parts
        has_data_processed_segment = any(
            parts[index : index + 2] == ("data", "processed")
            for index in range(max(len(parts) - 1, 0))
        )
        if not has_data_processed_segment:
            raise ValueError("processed_output_dir must be under data/processed")
        return normalized

    @field_validator("output_filename_prefix")
    @classmethod
    def validate_output_filename_prefix(cls, value: str) -> str:
        """Require a filesystem-safe output filename prefix."""
        if not value.strip():
            raise ValueError("output_filename_prefix must not be empty")
        allowed = set(
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
        )
        if any(character not in allowed for character in value):
            raise ValueError(
                "output_filename_prefix may contain only letters, numbers, "
                "underscores, and hyphens"
            )
        return value

    @field_validator("raw_files")
    @classmethod
    def validate_expected_raw_files(
        cls,
        raw_files: tuple[str, str, str],
    ) -> tuple[str, str, str]:
        """Require the three approved immutable raw M5 filenames."""
        if raw_files != EXPECTED_RAW_FILENAMES:
            raise ValueError(
                "raw_files must match the approved M5 filenames: "
                f"{EXPECTED_RAW_FILENAMES}"
            )
        return raw_files


class LightGBMParameters(StrictModel):
    """Fixed LightGBM parameters for the first global-model candidate."""

    objective: LightGBMObjective = "poisson"
    learning_rate: float = Field(gt=0)
    n_estimators: int = Field(gt=0)
    num_leaves: int = Field(gt=1)
    max_depth: int = -1
    min_child_samples: int = Field(gt=0)
    subsample: float = Field(gt=0, le=1)
    colsample_bytree: float = Field(gt=0, le=1)
    reg_alpha: float = Field(ge=0)
    reg_lambda: float = Field(ge=0)
    random_state: int | None = None
    verbosity: int = -1


class RollingTransformConfig(StrictModel):
    """Configuration for a shifted rolling target transformation."""

    lag: int = Field(ge=1)
    statistic: RollingTransformName
    window: int = Field(ge=2)


class ForecastingConfig(StrictModel):
    """Configuration for forecasting and candidate model comparison."""

    horizon: int = Field(gt=0, le=365)
    seasonal_naive_periods: tuple[int, ...] = Field(min_length=1)
    prediction_interval_levels: tuple[float, ...] = Field(min_length=1)
    price_feature_scenario: PriceFeatureScenario = "carried_forward"
    autoets_enabled: bool = False
    autoets_season_length: int = Field(default=7, gt=0)
    lightgbm_enabled: bool = False
    lightgbm_parameters: LightGBMParameters = Field(
        default_factory=lambda: LightGBMParameters(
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
            random_state=None,
            verbosity=-1,
        )
    )
    lag_features: tuple[int, ...] = (1, 7, 14, 28)
    rolling_transforms: tuple[RollingTransformConfig, ...] = (
        RollingTransformConfig(lag=1, statistic="mean", window=7),
        RollingTransformConfig(lag=1, statistic="mean", window=28),
        RollingTransformConfig(lag=1, statistic="std", window=7),
        RollingTransformConfig(lag=1, statistic="std", window=28),
    )
    date_features: tuple[str, ...] = (
        "day_of_week",
        "day_of_month",
        "month",
        "week_of_year",
        "is_weekend",
    )
    static_features: tuple[str, ...] = (
        "item_id",
        "dept_id",
        "cat_id",
        "store_id",
        "state_id",
    )
    known_in_advance_features: tuple[str, ...] = (
        "snap",
        "event_name_1_present",
        "event_name_2_present",
        "event_type_1",
        "event_type_2",
    )
    nonnegative_clipping: bool = True
    number_of_threads: int = Field(default=2, gt=0, le=8)

    @field_validator("seasonal_naive_periods")
    @classmethod
    def validate_seasonal_periods(cls, periods: tuple[int, ...]) -> tuple[int, ...]:
        """Require positive seasonal-naive periods."""
        if any(period <= 0 for period in periods):
            raise ValueError("seasonal_naive_periods must all be positive")
        return periods

    @field_validator("prediction_interval_levels")
    @classmethod
    def validate_prediction_interval_levels(
        cls,
        levels: tuple[float, ...],
    ) -> tuple[float, ...]:
        """Require strictly increasing prediction interval levels in (0, 1)."""
        if any(level <= 0 or level >= 1 for level in levels):
            raise ValueError("prediction_interval_levels must be between 0 and 1")
        if tuple(sorted(levels)) != levels:
            raise ValueError("prediction_interval_levels must be sorted")
        return levels

    @field_validator("lag_features")
    @classmethod
    def validate_lags(cls, lags: tuple[int, ...]) -> tuple[int, ...]:
        """Require unique positive target lags."""
        if any(lag < 1 for lag in lags):
            raise ValueError("lag_features must be at least 1")
        if len(set(lags)) != len(lags):
            raise ValueError("lag_features must not contain duplicates")
        return lags

    @field_validator("date_features", "static_features", "known_in_advance_features")
    @classmethod
    def validate_feature_names(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        """Require non-empty unique feature names within each feature group."""
        if any(not name.strip() for name in names):
            raise ValueError("feature names must not be empty")
        if len(set(names)) != len(names):
            raise ValueError("feature names must not contain duplicates")
        return names

    @model_validator(mode="after")
    def validate_feature_contract_settings(self) -> Self:
        """Reject duplicate configured feature names across feature groups."""
        configured_features = (
            *self.date_features,
            *self.static_features,
            *self.known_in_advance_features,
        )
        if len(set(configured_features)) != len(configured_features):
            raise ValueError(
                "date, static, and known-in-advance feature names must be unique"
            )
        return self


class ValidationConfig(StrictModel):
    """Configuration for rolling-origin validation design."""

    rolling_windows: int = Field(gt=0, le=10)
    rolling_step_size: int = Field(gt=0, le=365)
    final_holdout_days: int = Field(gt=0, le=365)


class UncertaintyConfig(StrictModel):
    """Configuration for conformal prediction-interval calibration."""

    enabled: bool = True
    method: UncertaintyMethod = "symmetric_split_conformal"
    nominal_levels: tuple[float, ...] = (0.80, 0.95)
    calibration_windows: int = Field(default=4, gt=0, le=20)
    calibration_horizon: int = Field(default=28, gt=0, le=365)
    calibration_step_size: int = Field(default=28, gt=0, le=365)
    residual_grouping: tuple[ResidualGroupingName, ...] = ("model", "horizon_step")
    minimum_residual_count: int = Field(default=30, gt=0)
    insufficient_residual_policy: InsufficientResidualPolicy = "model_pooled_fallback"
    lower_bound: float = Field(default=0.0, ge=0.0)
    quantile_method: QuantileMethod = "higher"

    @field_validator("nominal_levels")
    @classmethod
    def validate_nominal_levels(cls, levels: tuple[float, ...]) -> tuple[float, ...]:
        """Require strictly increasing unique coverage levels in (0, 1)."""
        if not levels:
            raise ValueError("nominal_levels must not be empty")
        if any(level <= 0 or level >= 1 for level in levels):
            raise ValueError("nominal_levels must be strictly between 0 and 1")
        if tuple(sorted(levels)) != levels:
            raise ValueError("nominal_levels must be increasing")
        if len(set(levels)) != len(levels):
            raise ValueError("nominal_levels must be unique")
        return levels

    @field_validator("residual_grouping")
    @classmethod
    def validate_residual_grouping(
        cls,
        grouping: tuple[ResidualGroupingName, ...],
    ) -> tuple[ResidualGroupingName, ...]:
        """Require the implemented horizon-specific conformal grouping."""
        if grouping != ("model", "horizon_step"):
            raise ValueError(
                "residual_grouping must be exactly ['model', 'horizon_step']"
            )
        return grouping


class SyntheticLogisticsConfig(StrictModel):
    """Synthetic logistics placeholders for later inventory simulation."""

    enabled: bool = False
    scenario_name: str
    scenario_version: str
    service_mode: ServiceMode = "lost_sales"
    synthetic_lead_time_mean_days: float = Field(ge=0)
    synthetic_lead_time_std_days: float = Field(ge=0)
    synthetic_initial_on_hand_inventory_days: float = Field(ge=0)
    synthetic_units_on_order_days: float = Field(ge=0)
    synthetic_backorders_units: int = Field(ge=0)
    synthetic_holding_cost_per_unit_day: float = Field(ge=0)
    synthetic_stockout_cost_per_unit: float = Field(ge=0)
    synthetic_fixed_order_cost: float = Field(ge=0)
    synthetic_purchase_cost_multiplier: float = Field(gt=0)
    synthetic_minimum_order_quantity: int = Field(gt=0)
    synthetic_case_pack_size: int = Field(gt=0)
    synthetic_supplier_capacity_units: int = Field(gt=0)
    synthetic_purchasing_budget: float = Field(gt=0)
    synthetic_warehouse_capacity_units: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_service_mode_accounting(self) -> Self:
        """Prevent placeholder configs from mixing lost sales and backorders."""
        if self.service_mode == "lost_sales" and self.synthetic_backorders_units != 0:
            raise ValueError(
                "synthetic_backorders_units must be 0 for lost_sales scenarios"
            )
        return self


class InventoryConfig(StrictModel):
    """Configuration placeholders for later inventory policies."""

    enabled: bool = False
    review_period_days: int = Field(gt=0, le=365)
    default_service_mode: ServiceMode = "lost_sales"
    policies: tuple[PolicyName, ...] = Field(min_length=1)


class InventorySimulationConfig(StrictModel):
    """Configuration for deterministic synthetic inventory simulation."""

    enabled: bool = True
    service_mode: InventorySimulationServiceMode = "lost_sales"
    review_period_days: int = Field(default=7, gt=0, le=365)
    historical_lookback_days: int = Field(default=56, gt=0, le=3650)
    target_service_level: float = Field(default=0.95, gt=0, lt=1)
    probabilistic_interval_level: float = Field(default=0.95, gt=0, lt=1)
    simulation_replications: int = Field(default=50, gt=0, le=1000)
    simulation_horizon_days: int = Field(default=28, gt=0, le=365)
    event_order: tuple[InventoryEventName, ...] = (
        "receive_arrivals",
        "review_and_order",
        "realize_demand",
        "calculate_end_of_day_costs",
    )
    common_random_numbers: bool = True
    include_purchase_cost_in_primary_total: bool = False
    representative_trace_replication: int = Field(default=0, ge=0)
    lead_time_mean_days_min: float = Field(default=3.0, gt=0)
    lead_time_mean_days_max: float = Field(default=10.0, gt=0)
    lead_time_std_days_min: float = Field(default=0.5, ge=0)
    lead_time_std_days_max: float = Field(default=3.0, ge=0)
    holding_cost_per_unit_day_min: float = Field(default=0.005, ge=0)
    holding_cost_per_unit_day_max: float = Field(default=0.03, ge=0)
    stockout_cost_per_unit_min: float = Field(default=1.0, ge=0)
    stockout_cost_per_unit_max: float = Field(default=8.0, ge=0)
    fixed_order_cost_min: float = Field(default=5.0, ge=0)
    fixed_order_cost_max: float = Field(default=40.0, ge=0)
    purchase_cost_multiplier_min: float = Field(default=0.45, gt=0)
    purchase_cost_multiplier_max: float = Field(default=0.75, gt=0)
    case_pack_size_choices: tuple[int, ...] = (1, 2, 4, 6, 12)
    minimum_order_quantity_multiplier_choices: tuple[int, ...] = (1, 2, 3)
    supplier_capacity_multiplier_min: float = Field(default=2.0, gt=0)
    supplier_capacity_multiplier_max: float = Field(default=8.0, gt=0)

    @field_validator("event_order")
    @classmethod
    def validate_event_order(
        cls,
        event_order: tuple[InventoryEventName, ...],
    ) -> tuple[InventoryEventName, ...]:
        """Require the implemented lost-sales daily event sequence."""
        expected = (
            "receive_arrivals",
            "review_and_order",
            "realize_demand",
            "calculate_end_of_day_costs",
        )
        if event_order != expected:
            raise ValueError(f"event_order must be exactly {expected}")
        return event_order

    @field_validator(
        "case_pack_size_choices",
        "minimum_order_quantity_multiplier_choices",
    )
    @classmethod
    def validate_positive_unique_choices(
        cls, choices: tuple[int, ...]
    ) -> tuple[int, ...]:
        """Require positive, unique integer choices."""
        if not choices:
            raise ValueError("inventory simulation choices must not be empty")
        if any(choice <= 0 for choice in choices):
            raise ValueError("inventory simulation choices must be positive")
        if len(set(choices)) != len(choices):
            raise ValueError("inventory simulation choices must be unique")
        return choices

    @model_validator(mode="after")
    def validate_inventory_simulation_ranges(self) -> Self:
        """Validate paired synthetic range settings."""
        pairs = (
            (
                "lead_time_mean_days",
                self.lead_time_mean_days_min,
                self.lead_time_mean_days_max,
            ),
            (
                "lead_time_std_days",
                self.lead_time_std_days_min,
                self.lead_time_std_days_max,
            ),
            (
                "holding_cost_per_unit_day",
                self.holding_cost_per_unit_day_min,
                self.holding_cost_per_unit_day_max,
            ),
            (
                "stockout_cost_per_unit",
                self.stockout_cost_per_unit_min,
                self.stockout_cost_per_unit_max,
            ),
            ("fixed_order_cost", self.fixed_order_cost_min, self.fixed_order_cost_max),
            (
                "purchase_cost_multiplier",
                self.purchase_cost_multiplier_min,
                self.purchase_cost_multiplier_max,
            ),
            (
                "supplier_capacity_multiplier",
                self.supplier_capacity_multiplier_min,
                self.supplier_capacity_multiplier_max,
            ),
        )
        for name, minimum, maximum in pairs:
            if minimum > maximum:
                raise ValueError(f"{name}_min must be <= {name}_max")
        if self.representative_trace_replication >= self.simulation_replications:
            raise ValueError(
                "representative_trace_replication must be smaller than "
                "simulation_replications"
            )
        return self


class OptimizationSourcePolicyModelConfig(StrictModel):
    """Configured source policy/model combination for portfolio optimization."""

    policy: PolicyName
    forecast_model: str

    @field_validator("forecast_model")
    @classmethod
    def validate_forecast_model(cls, value: str) -> str:
        """Require non-empty source forecast-model names."""
        if not value.strip():
            raise ValueError("forecast_model must not be empty")
        return value


class OptimizationConstraintScenarioConfig(StrictModel):
    """Synthetic shared-constraint scenario ratios."""

    review_budget_ratio: float = Field(gt=0)
    receiving_capacity_ratio: float = Field(gt=0)


class OptimizationConfig(StrictModel):
    """Configuration for deterministic OR-Tools replenishment optimization."""

    enabled: bool = True
    solver: OptimizationSolverName = "cp_sat"
    source_policy_models: tuple[OptimizationSourcePolicyModelConfig, ...] = (
        OptimizationSourcePolicyModelConfig(
            policy="historical_average",
            forecast_model="historical_benchmark",
        ),
        OptimizationSourcePolicyModelConfig(
            policy="point_forecast",
            forecast_model="lightgbm_global",
        ),
        OptimizationSourcePolicyModelConfig(
            policy="probabilistic_forecast",
            forecast_model="lightgbm_global",
        ),
    )
    constraint_scenarios: dict[str, OptimizationConstraintScenarioConfig] = Field(
        default_factory=lambda: {
            "nonbinding": OptimizationConstraintScenarioConfig(
                review_budget_ratio=2.0,
                receiving_capacity_ratio=2.0,
            ),
            "balanced": OptimizationConstraintScenarioConfig(
                review_budget_ratio=0.80,
                receiving_capacity_ratio=0.80,
            ),
            "tight": OptimizationConstraintScenarioConfig(
                review_budget_ratio=0.55,
                receiving_capacity_ratio=0.60,
            ),
        }
    )
    minimum_review_budget: float = Field(default=25.0, ge=0)
    minimum_receiving_capacity_units: int = Field(default=12, ge=0)
    cost_scale: int = Field(default=10000, gt=0)
    solver_time_limit_seconds: float = Field(default=1.0, gt=0)
    solver_workers: int = Field(default=1, ge=1)
    purchase_value_objective_weight: float = Field(default=0.0, ge=0)
    excess_inventory_penalty_enabled: bool = True
    urgency_weight_enabled: bool = True

    @field_validator("solver_workers")
    @classmethod
    def validate_solver_workers(cls, value: int) -> int:
        """Require one worker for deterministic local demo execution."""
        if value != 1:
            raise ValueError("solver_workers must equal 1 for deterministic execution")
        return value

    @field_validator("constraint_scenarios")
    @classmethod
    def validate_constraint_scenarios(
        cls,
        scenarios: dict[str, OptimizationConstraintScenarioConfig],
    ) -> dict[str, OptimizationConstraintScenarioConfig]:
        """Require named synthetic constraint scenarios."""
        if not scenarios:
            raise ValueError("constraint_scenarios must not be empty")
        if any(not name.strip() for name in scenarios):
            raise ValueError("constraint scenario names must not be empty")
        if len(set(scenarios)) != len(scenarios):
            raise ValueError("constraint scenario names must be unique")
        return scenarios

    @model_validator(mode="after")
    def validate_optimization_sources(self) -> Self:
        """Require unique source combinations supported by inventory simulation."""
        if not self.source_policy_models:
            raise ValueError("source_policy_models must not be empty")
        seen: set[tuple[str, str]] = set()
        for source in self.source_policy_models:
            combination = (source.policy, source.forecast_model)
            if combination in seen:
                raise ValueError("source_policy_models must be unique")
            seen.add(combination)
            if combination not in _ALLOWED_OPTIMIZATION_SOURCE_COMBINATIONS:
                raise ValueError(
                    "source_policy_models must exist in the current inventory "
                    f"implementation: {combination}"
                )
        return self


class FinalEvaluationConfig(StrictModel):
    """Locked validation-only choices for the one-time final evaluation."""

    enabled: bool = False
    validation_source_prefix: str = "m5_portfolio"
    output_prefix: str = "m5_final"
    selected_series_source: str | None = None
    locked_series_path: str | None = None
    locked_series_checksum_sha256: str | None = None
    selected_unique_ids: tuple[str, ...] = ()
    final_holdout_start: str | None = None
    final_holdout_end: str | None = None
    primary_forecast_model: str | None = None
    benchmark_model: str | None = None
    fallback_model: str | None = None
    model_selection_weights: dict[str, float] = Field(default_factory=dict)
    feature_contract_version: float | str | None = None
    price_scenario: str | None = None
    interval_method: str | None = None
    interval_levels: tuple[float, ...] = ()
    calibration_settings: dict[str, Any] = Field(default_factory=dict)
    selected_inventory_policy: str | None = None
    selected_inventory_base_policy: str | None = None
    selected_inventory_forecast_model: str | None = None
    selected_interval_level: float | None = None
    selected_service_multiplier: float | None = None
    service_multiplier_interpretation: str | None = None
    selected_multiplier_has_conformal_coverage_claim: bool = False
    service_target: float | None = None
    inventory_cost_assumptions: dict[str, Any] = Field(default_factory=dict)
    simulation_replications: int | None = None
    lead_time_assumptions: dict[str, Any] = Field(default_factory=dict)
    common_random_numbers: bool | None = None
    optimization_source_policy: str | None = None
    optimization_source_forecast_model: str | None = None
    optimization_primary_constraint_scenario: str | None = None
    optimization_constraint_scenarios: dict[str, Any] = Field(default_factory=dict)
    optimization_solver_settings: dict[str, Any] = Field(default_factory=dict)
    optimization_objective_settings: dict[str, Any] = Field(default_factory=dict)

    @field_validator("output_prefix")
    @classmethod
    def validate_final_output_prefix(cls, value: str) -> str:
        """Require the approved final-evaluation output prefix."""
        if value != "m5_final":
            raise ValueError("final_evaluation.output_prefix must be m5_final")
        return value

    @field_validator("validation_source_prefix")
    @classmethod
    def validate_validation_source_prefix(cls, value: str) -> str:
        """Require the representative portfolio validation source."""
        if value != "m5_portfolio":
            raise ValueError(
                "final_evaluation.validation_source_prefix must be m5_portfolio"
            )
        return value

    @field_validator("selected_unique_ids")
    @classmethod
    def validate_selected_unique_ids(
        cls,
        unique_ids: tuple[str, ...],
    ) -> tuple[str, ...]:
        """Require non-empty and unique locked ids when enabled."""
        if any(not unique_id.strip() for unique_id in unique_ids):
            raise ValueError("selected_unique_ids must not contain empty values")
        if len(set(unique_ids)) != len(unique_ids):
            raise ValueError("selected_unique_ids must be unique")
        return unique_ids

    @field_validator("model_selection_weights")
    @classmethod
    def validate_model_selection_weights(
        cls,
        weights: dict[str, float],
    ) -> dict[str, float]:
        """Require configured weights to sum to one when present."""
        if weights:
            total = sum(weights.values())
            if abs(total - 1.0) > 1e-12:
                raise ValueError("model_selection_weights must sum to 1.0")
        return weights

    @model_validator(mode="after")
    def validate_enabled_final_lock(self) -> Self:
        """Require critical final-lock fields when final evaluation is enabled."""
        if not self.enabled:
            return self
        required = {
            "selected_series_source": self.selected_series_source,
            "locked_series_path": self.locked_series_path,
            "locked_series_checksum_sha256": self.locked_series_checksum_sha256,
            "final_holdout_start": self.final_holdout_start,
            "final_holdout_end": self.final_holdout_end,
            "primary_forecast_model": self.primary_forecast_model,
            "benchmark_model": self.benchmark_model,
            "selected_inventory_policy": self.selected_inventory_policy,
            "selected_interval_level": self.selected_interval_level,
            "selected_service_multiplier": self.selected_service_multiplier,
            "service_target": self.service_target,
            "simulation_replications": self.simulation_replications,
            "common_random_numbers": self.common_random_numbers,
            "optimization_source_policy": self.optimization_source_policy,
            "optimization_source_forecast_model": (
                self.optimization_source_forecast_model
            ),
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise ValueError(
                f"enabled final_evaluation is missing required fields: {missing}"
            )
        if not self.selected_unique_ids:
            raise ValueError("enabled final_evaluation requires selected_unique_ids")
        return self


class ApplicationConfig(StrictModel):
    """Configuration for local application behavior."""

    title: str
    status: str
    required_raw_files: tuple[str, str, str] = EXPECTED_RAW_FILENAMES
    load_full_raw_data: bool = False

    @field_validator("required_raw_files")
    @classmethod
    def validate_required_raw_files(
        cls,
        raw_files: tuple[str, str, str],
    ) -> tuple[str, str, str]:
        """Require the application to check only the approved raw filenames."""
        if raw_files != EXPECTED_RAW_FILENAMES:
            raise ValueError(
                "required_raw_files must match the approved M5 filenames: "
                f"{EXPECTED_RAW_FILENAMES}"
            )
        return raw_files

    @field_validator("load_full_raw_data")
    @classmethod
    def validate_no_full_raw_loading(cls, load_full_raw_data: bool) -> bool:
        """Keep the application from loading full raw CSV files."""
        if load_full_raw_data:
            raise ValueError("load_full_raw_data must remain false in app configs")
        return load_full_raw_data


class StockPilotConfig(StrictModel):
    """Top-level StockPilot configuration."""

    random_seed: int = Field(ge=0)
    dataset: DatasetConfig
    forecasting: ForecastingConfig
    validation: ValidationConfig
    uncertainty: UncertaintyConfig = Field(default_factory=UncertaintyConfig)
    synthetic_logistics: SyntheticLogisticsConfig
    inventory: InventoryConfig
    inventory_simulation: InventorySimulationConfig = Field(
        default_factory=InventorySimulationConfig
    )
    optimization: OptimizationConfig = Field(default_factory=OptimizationConfig)
    final_evaluation: FinalEvaluationConfig = Field(
        default_factory=FinalEvaluationConfig
    )
    application: ApplicationConfig

    @model_validator(mode="after")
    def validate_cross_section_rules(self) -> Self:
        """Validate relationships that span configuration sections."""
        if self.validation.final_holdout_days != self.forecasting.horizon:
            raise ValueError("final_holdout_days must match forecasting.horizon")
        if self.validation.rolling_step_size != self.forecasting.horizon:
            raise ValueError("rolling_step_size must match forecasting.horizon")
        if self.uncertainty.calibration_horizon != self.forecasting.horizon:
            raise ValueError("calibration_horizon must match forecasting.horizon")
        if self.uncertainty.calibration_step_size != self.forecasting.horizon:
            raise ValueError("calibration_step_size must match forecasting.horizon")
        if (
            self.uncertainty.nominal_levels
            != self.forecasting.prediction_interval_levels
        ):
            raise ValueError(
                "uncertainty.nominal_levels must match "
                "forecasting.prediction_interval_levels"
            )
        if self.synthetic_logistics.service_mode != self.inventory.default_service_mode:
            raise ValueError(
                "synthetic_logistics.service_mode must match "
                "inventory.default_service_mode"
            )
        if (
            self.inventory_simulation.simulation_horizon_days
            != self.forecasting.horizon
        ):
            raise ValueError(
                "inventory_simulation.simulation_horizon_days must match "
                "forecasting.horizon"
            )
        if (
            self.inventory_simulation.probabilistic_interval_level
            not in self.uncertainty.nominal_levels
        ):
            raise ValueError(
                "inventory_simulation.probabilistic_interval_level must be one "
                "of uncertainty.nominal_levels"
            )
        if (
            self.final_evaluation.enabled
            and self.dataset.output_filename_prefix
            != self.final_evaluation.output_prefix
        ):
            raise ValueError(
                "dataset.output_filename_prefix must match "
                "final_evaluation.output_prefix when final_evaluation is enabled"
            )
        return self


def resolve_config_path(config_path: str | Path) -> Path:
    """Resolve a relative or absolute config path to a concrete YAML file."""
    path = Path(config_path).expanduser()
    if path.is_absolute():
        return path

    root_candidate = project_root() / path
    if root_candidate.exists():
        return root_candidate

    config_candidate = configs_dir() / path
    return config_candidate


def load_config(config_path: str | Path) -> StockPilotConfig:
    """Load and validate a StockPilot YAML configuration file."""
    resolved_path = resolve_config_path(config_path)
    if not resolved_path.exists():
        raise ConfigFileNotFoundError(f"Configuration file not found: {resolved_path}")
    if not resolved_path.is_file():
        raise ConfigLoadError(f"Configuration path is not a file: {resolved_path}")

    try:
        with resolved_path.open("r", encoding="utf-8") as file:
            raw_config = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        raise ConfigLoadError(f"Invalid YAML in {resolved_path}: {exc}") from exc

    if not isinstance(raw_config, dict):
        raise ConfigLoadError(
            f"Configuration file must contain a YAML mapping: {resolved_path}"
        )

    try:
        return StockPilotConfig.model_validate(cast(dict[str, object], raw_config))
    except ValidationError as exc:
        raise ConfigLoadError(
            f"Invalid configuration in {resolved_path}: {exc}"
        ) from exc
