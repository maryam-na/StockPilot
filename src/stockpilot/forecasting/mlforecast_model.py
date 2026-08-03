"""MLForecast global LightGBM candidate model."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, cast

import pandas as pd
from lightgbm import LGBMRegressor
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean, RollingStd

from stockpilot.config import ForecastingConfig, LightGBMParameters
from stockpilot.forecasting.base import FORECAST_COLUMNS
from stockpilot.forecasting.covariates import (
    LightGBMFeatureFrames,
    build_lightgbm_feature_frames,
    validate_carried_forward_prices,
)


class LightGBMForecastError(ValueError):
    """Raised when the global LightGBM forecast cannot be completed safely."""


@dataclass
class LightGBMGlobalModel:
    """Global recursive LightGBM model fit through MLForecast."""

    panel: pd.DataFrame
    config: ForecastingConfig
    random_seed: int
    _last_diagnostics: dict[str, Any] = field(default_factory=dict, init=False)
    _feature_importance_frames: list[pd.DataFrame] = field(
        default_factory=list,
        init=False,
    )

    @property
    def name(self) -> str:
        """Return the artifact-safe model name."""
        return "lightgbm_global"

    @property
    def required_history_length(self) -> int:
        """Return minimum history implied by configured lags and rolling windows."""
        lag_requirement = max(self.config.lag_features)
        rolling_requirement = max(
            transform.lag + transform.window - 1
            for transform in self.config.rolling_transforms
        )
        return max(lag_requirement, rolling_requirement)

    @property
    def last_diagnostics(self) -> dict[str, Any]:
        """Return diagnostics from the most recent forecast call."""
        return dict(self._last_diagnostics)

    @property
    def feature_importance(self) -> pd.DataFrame:
        """Return LightGBM feature importance accumulated across validation folds."""
        if not self._feature_importance_frames:
            return pd.DataFrame(
                columns=[
                    "model",
                    "validation_window",
                    "cutoff",
                    "feature",
                    "original_feature",
                    "gain_importance",
                    "split_importance",
                ]
            )
        return pd.concat(self._feature_importance_frames, ignore_index=True)

    def predict(
        self,
        history: pd.DataFrame,
        cutoff: pd.Timestamp,
        horizon: int,
        frequency: str = "D",
    ) -> pd.DataFrame:
        """Fit the global model at a cutoff and recursively forecast the horizon."""
        try:
            feature_frames = build_lightgbm_feature_frames(
                panel=self.panel,
                history=history,
                cutoff=pd.Timestamp(cutoff),
                horizon=horizon,
                config=self.config,
                frequency=frequency,
            )
            model = _lightgbm_regressor(
                self.config.lightgbm_parameters,
                random_seed=self.random_seed,
                n_jobs=self.config.number_of_threads,
            )
            forecaster = MLForecast(
                models={self.name: model},
                freq=frequency,
                lags=list(self.config.lag_features),
                lag_transforms=cast(
                    Any,
                    _mlforecast_lag_transforms(self.config.rolling_transforms),
                ),
                date_features=[],
                num_threads=self.config.number_of_threads,
            )
            forecaster.fit(
                feature_frames.train,
                id_col="unique_id",
                time_col="ds",
                target_col="y",
                static_features=list(feature_frames.static_features),
            )
            raw_predictions = forecaster.predict(
                h=horizon,
                X_df=feature_frames.future[
                    ["unique_id", "ds", *feature_frames.dynamic_features]
                ],
            )
            forecasts = _finalize_lightgbm_predictions(
                raw_predictions=raw_predictions,
                future_features=feature_frames.future,
                cutoff=pd.Timestamp(cutoff),
                model_name=self.name,
                nonnegative_clipping=self.config.nonnegative_clipping,
            )
            validate_carried_forward_prices(
                forecasts,
                history,
                cutoff=pd.Timestamp(cutoff),
            )
            self._feature_importance_frames.append(
                _feature_importance_frame(
                    forecaster=forecaster,
                    feature_frames=feature_frames,
                    cutoff=pd.Timestamp(cutoff),
                    model_name=self.name,
                )
            )
            clipped_count = int(forecasts["prediction_was_clipped"].sum())
            self._last_diagnostics = {
                "fitted_series_count": int(history["unique_id"].nunique()),
                "failed_series_count": 0,
                "clipped_prediction_count": clipped_count,
                "negative_raw_prediction_count": clipped_count,
                "failure_details": [],
                "price_missing_series_count_at_cutoff": (
                    feature_frames.price_missing_series_count_at_cutoff
                ),
                "price_missing_forecast_row_count": (
                    feature_frames.price_missing_forecast_row_count
                ),
                "feature_count": len(_feature_names(forecaster)),
            }
            return forecasts
        except Exception as exc:
            self._last_diagnostics = {
                "fitted_series_count": 0,
                "failed_series_count": int(history["unique_id"].nunique())
                if "unique_id" in history.columns
                else 0,
                "clipped_prediction_count": 0,
                "negative_raw_prediction_count": 0,
                "failure_details": [
                    {
                        "cutoff": pd.Timestamp(cutoff).date().isoformat(),
                        "exception_type": type(exc).__name__,
                        "message": str(exc)[:300],
                    }
                ],
            }
            raise LightGBMForecastError(
                f"LightGBM global forecast failed at cutoff {cutoff}: {exc}"
            ) from exc


def validate_lightgbm_parameters(
    parameters: LightGBMParameters,
    random_seed: int,
    n_jobs: int,
) -> dict[str, object]:
    """Return concrete LightGBM params and verify the installed API accepts them."""
    params = parameters.model_dump()
    if params["random_state"] is None:
        params["random_state"] = random_seed
    params["n_jobs"] = n_jobs
    model = LGBMRegressor(**params)
    accepted = model.get_params()
    unsupported = sorted(set(params) - set(accepted))
    if unsupported:
        raise LightGBMForecastError(
            f"installed LightGBM did not accept parameter(s): {unsupported}"
        )
    mismatched = {
        key: (value, accepted[key])
        for key, value in params.items()
        if accepted[key] != value
    }
    if mismatched:
        raise LightGBMForecastError(
            f"installed LightGBM changed parameter value(s): {mismatched}"
        )
    return params


def _lightgbm_regressor(
    parameters: LightGBMParameters,
    random_seed: int,
    n_jobs: int,
) -> LGBMRegressor:
    params = validate_lightgbm_parameters(parameters, random_seed, n_jobs)
    return LGBMRegressor(**cast(Any, params))


def _mlforecast_lag_transforms(
    transforms: tuple[Any, ...],
) -> dict[int, list[object]]:
    lag_transforms: dict[int, list[object]] = {}
    for transform in transforms:
        if transform.statistic == "mean":
            lag_transforms.setdefault(transform.lag, []).append(
                RollingMean(window_size=transform.window)
            )
        elif transform.statistic == "std":
            lag_transforms.setdefault(transform.lag, []).append(
                RollingStd(window_size=transform.window)
            )
        else:
            raise LightGBMForecastError(
                f"unsupported rolling statistic: {transform.statistic}"
            )
    return lag_transforms


def _finalize_lightgbm_predictions(
    raw_predictions: pd.DataFrame,
    future_features: pd.DataFrame,
    cutoff: pd.Timestamp,
    model_name: str,
    nonnegative_clipping: bool,
) -> pd.DataFrame:
    if model_name not in raw_predictions.columns:
        raise LightGBMForecastError(
            f"MLForecast output is missing expected column {model_name}"
        )
    merged = raw_predictions.merge(
        future_features[
            [
                "unique_id",
                "ds",
                "forecast_sell_price",
                "price_was_available_at_cutoff",
                "forecast_sell_price_missing",
                "days_since_last_known_price",
            ]
        ],
        on=["unique_id", "ds"],
        how="left",
        validate="one_to_one",
    )
    merged["ds"] = pd.to_datetime(merged["ds"], errors="coerce")
    raw_prediction = pd.to_numeric(merged[model_name], errors="coerce").astype(float)
    if raw_prediction.isna().any() or not raw_prediction.map(math.isfinite).all():
        raise LightGBMForecastError("MLForecast produced non-finite predictions")
    clipped = raw_prediction < 0
    prediction = (
        raw_prediction.clip(lower=0.0) if nonnegative_clipping else raw_prediction
    )
    merged["cutoff"] = pd.Timestamp(cutoff)
    merged["horizon_step"] = (merged["ds"] - pd.Timestamp(cutoff)).dt.days.astype(
        "int64"
    )
    merged["model"] = model_name
    merged["raw_prediction"] = raw_prediction
    merged["prediction"] = prediction.astype(float)
    merged["prediction_was_clipped"] = clipped.astype(bool)
    merged["price_was_available_at_cutoff"] = merged[
        "price_was_available_at_cutoff"
    ].astype(bool)
    return merged[
        [
            *FORECAST_COLUMNS,
            "raw_prediction",
            "prediction_was_clipped",
            "forecast_sell_price",
            "price_was_available_at_cutoff",
            "forecast_sell_price_missing",
            "days_since_last_known_price",
        ]
    ].sort_values(["unique_id", "ds"], ignore_index=True)


def _feature_importance_frame(
    forecaster: MLForecast,
    feature_frames: LightGBMFeatureFrames,
    cutoff: pd.Timestamp,
    model_name: str,
) -> pd.DataFrame:
    fitted_model = cast(Any, forecaster.models_[model_name])
    booster = fitted_model.booster_
    names = list(booster.feature_name())
    gain = booster.feature_importance(importance_type="gain")
    split = booster.feature_importance(importance_type="split")
    return pd.DataFrame(
        {
            "model": model_name,
            "validation_window": pd.NA,
            "cutoff": cutoff.date().isoformat(),
            "feature": names,
            "original_feature": [
                feature_frames.feature_mapping.get(name, name) for name in names
            ],
            "gain_importance": [float(value) for value in gain],
            "split_importance": [int(value) for value in split],
        }
    )


def _feature_names(forecaster: MLForecast) -> list[str]:
    features = getattr(forecaster.ts, "features_order_", None)
    if features is None:
        return []
    return [str(feature) for feature in features]
