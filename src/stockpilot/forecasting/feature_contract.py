"""Machine-readable feature contract for candidate forecasting models."""

from __future__ import annotations

from typing import Any

from stockpilot.config import ForecastingConfig
from stockpilot.forecasting.covariates import (
    PRICE_FEATURE_COLUMNS,
    rolling_feature_name,
)


def build_feature_contract(
    config: ForecastingConfig,
    package_versions: dict[str, str],
) -> dict[str, Any]:
    """Build the feature contract saved with candidate backtest artifacts."""
    entries: list[dict[str, Any]] = []
    entries.append(
        _entry(
            "y",
            "target",
            "M5 sales_train_evaluation.csv",
            "historical",
            "Only observations with ds <= cutoff are available to models.",
            "Missing y is fatal in prepared panels.",
            "High if validation or final-holdout y is used.",
            True,
            True,
        )
    )
    for lag in config.lag_features:
        entries.append(
            _entry(
                f"lag{lag}",
                "target lag",
                "Derived from y",
                "historical",
                f"Uses y shifted by {lag} day(s); target-day y is excluded.",
                "Rows without enough history are dropped by MLForecast training.",
                "High if computed without shifting before the forecast target.",
                False,
                True,
            )
        )
    for transform in config.rolling_transforms:
        entries.append(
            _entry(
                rolling_feature_name(transform),
                f"rolling {transform.statistic}",
                "Derived from shifted y",
                "historical",
                (
                    f"Uses lag {transform.lag} shifted target values over a "
                    f"{transform.window}-day window; y_t is excluded."
                ),
                "Rows without enough history are dropped by MLForecast training.",
                "High if the rolling window includes the target-day demand.",
                False,
                True,
            )
        )
    for feature in config.date_features:
        entries.append(
            _entry(
                feature,
                "calendar numeric",
                "Derived from calendar ds",
                "known-in-advance",
                "Deterministic calendar value known before the target date.",
                "Fatal if ds is invalid.",
                "Low; must not be derived from future demand response.",
                False,
                True,
            )
        )
    for feature in config.known_in_advance_features:
        model_feature = (
            f"{feature}_code"
            if feature in {"event_type_1", "event_type_2"}
            else feature
        )
        entries.append(
            _entry(
                model_feature,
                "known-in-advance covariate",
                "M5 calendar.csv",
                "known-in-advance",
                (
                    "Allowed for validation dates because the M5 calendar, event, "
                    "and SNAP schedule is treated as public and known in advance."
                ),
                "Missing event values become missing/unknown indicators.",
                "Medium if encoded from future demand rather than calendar fields.",
                False,
                True,
            )
        )
    for feature in config.static_features:
        entries.append(
            _entry(
                f"{feature}_code",
                "static categorical code",
                "M5 sales_train_evaluation.csv identifiers",
                "static",
                "Must be constant within each unique_id across the full panel.",
                "Missing or changing static metadata is fatal.",
                "Low if constancy is enforced; high if target-derived grouping leaks.",
                False,
                True,
            )
        )
    for feature in PRICE_FEATURE_COLUMNS:
        entries.append(
            _entry(
                feature,
                "price feature",
                "Derived from M5 sell_prices.csv",
                "historical",
                (
                    "Carried-forward scenario: future forecast rows receive only "
                    "the last non-null sell_price observed at or before cutoff."
                ),
                "Missing remains null with an explicit missing indicator.",
                "High if actual target-period sell_price is used as model input.",
                False,
                True,
            )
        )

    return {
        "schema_version": "1.0",
        "package_versions": package_versions,
        "forecast_horizon": config.horizon,
        "price_feature_scenario": config.price_feature_scenario,
        "nonnegative_clipping": config.nonnegative_clipping,
        "entries": entries,
        "forbidden_forecasting_inputs": [
            "validation-period y",
            "final-holdout y",
            "actual future sell_price under carried_forward scenario",
            "revenue-weighted evaluation fields",
            "synthetic logistics variables",
        ],
        "notes": [
            "AutoETS uses only unique_id, ds, and historical y.",
            "LightGBM uses MLForecast recursive prediction; recursive lags after "
            "the cutoff are generated from prior predictions, not validation actuals.",
            "Event type encoders are fit on each cutoff's training history; unseen "
            "future event categories map to an unknown code.",
            "Feature importance is predictive diagnostics only, not causal evidence.",
        ],
    }


def _entry(
    feature_name: str,
    feature_type: str,
    source: str,
    classification: str,
    availability_rule: str,
    missing_value_treatment: str,
    leakage_risk: str,
    used_by_autoets: bool,
    used_by_lightgbm: bool,
) -> dict[str, Any]:
    return {
        "feature_name": feature_name,
        "feature_type": feature_type,
        "source": source,
        "classification": classification,
        "availability_rule": availability_rule,
        "missing_value_treatment": missing_value_treatment,
        "leakage_risk": leakage_risk,
        "used_by_autoets": used_by_autoets,
        "used_by_lightgbm": used_by_lightgbm,
    }
