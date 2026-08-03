"""Leakage-safe covariate construction for candidate forecasting models."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from stockpilot.config import ForecastingConfig, RollingTransformConfig

PRICE_FEATURE_COLUMNS: tuple[str, ...] = (
    "forecast_sell_price",
    "price_was_available_at_cutoff",
    "forecast_sell_price_missing",
    "days_since_last_known_price",
)


class FeatureGenerationError(ValueError):
    """Raised when origin-safe model features cannot be generated."""


@dataclass(frozen=True)
class LightGBMFeatureFrames:
    """Train and future feature frames for one recursive LightGBM forecast."""

    train: pd.DataFrame
    future: pd.DataFrame
    static_features: tuple[str, ...]
    dynamic_features: tuple[str, ...]
    feature_mapping: dict[str, str]
    encoder_mapping: dict[str, dict[str, int]]
    price_missing_series_count_at_cutoff: int
    price_missing_forecast_row_count: int


def build_lightgbm_feature_frames(
    panel: pd.DataFrame,
    history: pd.DataFrame,
    cutoff: pd.Timestamp,
    horizon: int,
    config: ForecastingConfig,
    frequency: str = "D",
) -> LightGBMFeatureFrames:
    """Build MLForecast input frames without target or price leakage."""
    if config.price_feature_scenario != "carried_forward":
        raise FeatureGenerationError(
            "only the carried_forward price-feature scenario is implemented"
        )
    if horizon <= 0:
        raise FeatureGenerationError("forecast horizon must be positive")

    full_panel = _coerce_panel(panel)
    training = _coerce_panel(history)
    training = training.loc[training["ds"] <= pd.Timestamp(cutoff)].copy()
    if training.empty:
        raise FeatureGenerationError("training history is empty at cutoff")

    series_ids = tuple(sorted(training["unique_id"].astype(str).unique()))
    _validate_static_metadata(full_panel, series_ids, config.static_features)
    future_base = _future_covariate_base(
        full_panel,
        series_ids=series_ids,
        cutoff=pd.Timestamp(cutoff),
        horizon=horizon,
        frequency=frequency,
        config=config,
    )

    encoder_source = training.copy()
    categorical_features = tuple(
        feature
        for feature in (*config.static_features, "event_type_1", "event_type_2")
        if feature in encoder_source.columns
    )
    encoder_mapping = _fit_categorical_encoders(encoder_source, categorical_features)

    train_features = _add_common_features(
        training,
        config=config,
        encoders=encoder_mapping,
    )
    train_features = _add_historical_price_features(train_features)
    future_features = _add_common_features(
        future_base,
        config=config,
        encoders=encoder_mapping,
    )
    future_features = _add_future_price_features(
        future_features,
        training,
        cutoff=pd.Timestamp(cutoff),
    )

    static_columns = tuple(_encoded_name(feature) for feature in config.static_features)
    dynamic_columns = tuple(
        [
            *config.date_features,
            *_known_feature_columns(config.known_in_advance_features),
            *PRICE_FEATURE_COLUMNS,
        ]
    )
    output_columns = ("unique_id", "ds", "y", *static_columns, *dynamic_columns)
    future_columns = ("unique_id", "ds", *dynamic_columns)
    _validate_no_duplicate_names((*static_columns, *dynamic_columns))

    feature_mapping = _feature_mapping(
        config=config,
        static_columns=static_columns,
        dynamic_columns=dynamic_columns,
    )
    missing_series = int(
        future_features.groupby("unique_id")["price_was_available_at_cutoff"]
        .first()
        .eq(False)
        .sum()
    )
    missing_rows = int(future_features["price_was_available_at_cutoff"].eq(False).sum())

    return LightGBMFeatureFrames(
        train=train_features[list(output_columns)].sort_values(
            ["unique_id", "ds"],
            ignore_index=True,
        ),
        future=future_features[list(future_columns)].sort_values(
            ["unique_id", "ds"],
            ignore_index=True,
        ),
        static_features=static_columns,
        dynamic_features=dynamic_columns,
        feature_mapping=feature_mapping,
        encoder_mapping=encoder_mapping,
        price_missing_series_count_at_cutoff=missing_series,
        price_missing_forecast_row_count=missing_rows,
    )


def build_target_feature_table(
    history: pd.DataFrame,
    lags: tuple[int, ...],
    rolling_transforms: tuple[RollingTransformConfig, ...],
) -> pd.DataFrame:
    """Return shifted target features for leakage-focused tests and diagnostics."""
    required = {"unique_id", "ds", "y"}
    missing = sorted(required - set(history.columns))
    if missing:
        raise FeatureGenerationError(f"history is missing required columns: {missing}")
    if any(lag < 1 for lag in lags):
        raise FeatureGenerationError("lags must be positive")
    if any(transform.window < 2 for transform in rolling_transforms):
        raise FeatureGenerationError("rolling windows must be at least 2")

    features = _coerce_panel(history)[["unique_id", "ds", "y"]].copy()
    features = features.sort_values(["unique_id", "ds"], ignore_index=True)
    grouped = features.groupby("unique_id", sort=False)["y"]
    for lag in lags:
        features[f"lag{lag}"] = grouped.shift(lag)
    for transform in rolling_transforms:
        lagged = grouped.shift(transform.lag)
        column = rolling_feature_name(transform)
        window = transform.window
        statistic = transform.statistic
        features[column] = lagged.groupby(features["unique_id"], sort=False).transform(
            lambda values, window=window, statistic=statistic: values.rolling(
                window
            ).agg(statistic)
        )
    return features


def rolling_feature_name(transform: RollingTransformConfig) -> str:
    """Return the MLForecast-compatible rolling-transform feature name."""
    function_name = "rolling_mean" if transform.statistic == "mean" else "rolling_std"
    return f"{function_name}_lag{transform.lag}_window_size{transform.window}"


def target_feature_mapping(config: ForecastingConfig) -> dict[str, str]:
    """Return model feature names mapped back to their original target source."""
    mapping = {f"lag{lag}": f"y lag {lag}" for lag in config.lag_features}
    for transform in config.rolling_transforms:
        mapping[rolling_feature_name(transform)] = (
            f"shifted y lag {transform.lag} rolling "
            f"{transform.statistic} {transform.window}"
        )
    return mapping


def validate_carried_forward_prices(
    forecasts: pd.DataFrame,
    history: pd.DataFrame,
    cutoff: pd.Timestamp,
) -> None:
    """Validate forecast price diagnostics against the carried-forward rule."""
    if forecasts.empty:
        raise FeatureGenerationError("forecast frame is empty")
    if not set(PRICE_FEATURE_COLUMNS) <= set(forecasts.columns):
        raise FeatureGenerationError("forecast frame is missing price feature columns")

    training = _coerce_panel(history)
    training = training.loc[training["ds"] <= pd.Timestamp(cutoff)]
    last_prices = _last_pre_cutoff_prices(training)
    for unique_id, group in forecasts.groupby("unique_id", sort=True):
        expected = last_prices.get(str(unique_id))
        if expected is None:
            if group["price_was_available_at_cutoff"].any():
                raise FeatureGenerationError(
                    f"{unique_id} incorrectly marks cutoff price as available"
                )
            if group["forecast_sell_price"].notna().any():
                raise FeatureGenerationError(
                    f"{unique_id} has a forecast price without pre-cutoff price"
                )
        else:
            expected_price, expected_date = expected
            if not group["price_was_available_at_cutoff"].all():
                raise FeatureGenerationError(
                    f"{unique_id} incorrectly marks cutoff price as missing"
                )
            if not group["forecast_sell_price"].eq(expected_price).all():
                raise FeatureGenerationError(
                    f"{unique_id} forecast price does not match carried-forward price"
                )
            expected_days = (
                pd.to_datetime(group["ds"]) - pd.Timestamp(expected_date)
            ).dt.days.astype(float)
            actual_days = pd.to_numeric(
                group["days_since_last_known_price"],
                errors="coerce",
            ).reset_index(drop=True)
            expected_days = expected_days.reset_index(drop=True)
            if not actual_days.eq(expected_days).all():
                raise FeatureGenerationError(
                    f"{unique_id} days_since_last_known_price is incorrect"
                )


def _coerce_panel(panel: pd.DataFrame) -> pd.DataFrame:
    data = panel.copy()
    data["unique_id"] = data["unique_id"].astype(str)
    data["ds"] = pd.to_datetime(data["ds"], errors="coerce")
    if data["ds"].isna().any():
        raise FeatureGenerationError("panel contains invalid ds values")
    return data


def _future_covariate_base(
    panel: pd.DataFrame,
    series_ids: tuple[str, ...],
    cutoff: pd.Timestamp,
    horizon: int,
    frequency: str,
    config: ForecastingConfig,
) -> pd.DataFrame:
    future_dates = pd.date_range(
        start=cutoff + pd.tseries.frequencies.to_offset(frequency),
        periods=horizon,
        freq=frequency,
    )
    required_columns = {
        "unique_id",
        "ds",
        *config.static_features,
        "snap",
        "event_name_1",
        "event_name_2",
        "event_type_1",
        "event_type_2",
    }
    missing_columns = sorted(required_columns - set(panel.columns))
    if missing_columns:
        raise FeatureGenerationError(
            f"panel is missing future covariate columns: {missing_columns}"
        )
    future = panel.loc[
        panel["unique_id"].isin(series_ids) & panel["ds"].isin(future_dates),
        list(required_columns),
    ].copy()
    expected_rows = len(series_ids) * horizon
    if len(future) != expected_rows:
        raise FeatureGenerationError(
            "future covariate row count mismatch: "
            f"expected {expected_rows}, found {len(future)}"
        )
    if future.duplicated(subset=["unique_id", "ds"]).any():
        raise FeatureGenerationError("future covariates contain duplicate rows")
    return future


def _add_common_features(
    data: pd.DataFrame,
    config: ForecastingConfig,
    encoders: dict[str, dict[str, int]],
) -> pd.DataFrame:
    features = data.copy()
    features["ds"] = pd.to_datetime(features["ds"], errors="coerce")
    features["day_of_week"] = features["ds"].dt.dayofweek.astype("int16")
    features["day_of_month"] = features["ds"].dt.day.astype("int16")
    features["month"] = features["ds"].dt.month.astype("int16")
    features["week_of_year"] = features["ds"].dt.isocalendar().week.astype("int16")
    features["is_weekend"] = features["day_of_week"].isin([5, 6]).astype("int8")
    features["event_name_1_present"] = _is_present(features["event_name_1"]).astype(
        "int8"
    )
    features["event_name_2_present"] = _is_present(features["event_name_2"]).astype(
        "int8"
    )
    features["snap"] = pd.to_numeric(features["snap"], errors="raise").astype("int8")

    for raw_feature in (*config.static_features, "event_type_1", "event_type_2"):
        if raw_feature in features.columns and raw_feature in encoders:
            features[_encoded_name(raw_feature)] = _encode_series(
                features[raw_feature],
                encoders[raw_feature],
            )
    return features


def _add_historical_price_features(data: pd.DataFrame) -> pd.DataFrame:
    features = data.sort_values(["unique_id", "ds"]).copy()
    price = pd.to_numeric(features["sell_price"], errors="coerce")
    features["forecast_sell_price"] = price.groupby(features["unique_id"]).ffill()
    known_price_date = features["ds"].where(price.notna())
    last_known_price_date = known_price_date.groupby(features["unique_id"]).ffill()
    features["price_was_available_at_cutoff"] = features["forecast_sell_price"].notna()
    features["forecast_sell_price_missing"] = (
        features["forecast_sell_price"].isna().astype("int8")
    )
    features["days_since_last_known_price"] = (
        features["ds"] - last_known_price_date
    ).dt.days.astype("float64")
    features["forecast_sell_price"] = pd.to_numeric(
        features["forecast_sell_price"],
        errors="coerce",
    ).astype("float64")
    features["days_since_last_known_price"] = pd.to_numeric(
        features["days_since_last_known_price"],
        errors="coerce",
    ).astype("float64")
    return features


def _add_future_price_features(
    future: pd.DataFrame,
    training: pd.DataFrame,
    cutoff: pd.Timestamp,
) -> pd.DataFrame:
    features = future.copy()
    last_prices = _last_pre_cutoff_prices(training.loc[training["ds"] <= cutoff])
    price_rows: list[dict[str, object]] = []
    for row in features[["unique_id", "ds"]].itertuples(index=False):
        known = last_prices.get(str(row.unique_id))
        if known is None:
            price_rows.append(
                {
                    "unique_id": row.unique_id,
                    "ds": row.ds,
                    "forecast_sell_price": pd.NA,
                    "price_was_available_at_cutoff": False,
                    "forecast_sell_price_missing": 1,
                    "days_since_last_known_price": pd.NA,
                }
            )
        else:
            price, price_date = known
            price_rows.append(
                {
                    "unique_id": row.unique_id,
                    "ds": row.ds,
                    "forecast_sell_price": float(price),
                    "price_was_available_at_cutoff": True,
                    "forecast_sell_price_missing": 0,
                    "days_since_last_known_price": (
                        pd.Timestamp(row.ds) - pd.Timestamp(price_date)
                    ).days,
                }
            )
    price_features = pd.DataFrame(price_rows)
    merged = features.merge(
        price_features,
        on=["unique_id", "ds"],
        how="left",
        validate="one_to_one",
    )
    merged["forecast_sell_price"] = pd.to_numeric(
        merged["forecast_sell_price"],
        errors="coerce",
    ).astype("float64")
    merged["days_since_last_known_price"] = pd.to_numeric(
        merged["days_since_last_known_price"],
        errors="coerce",
    ).astype("float64")
    merged["forecast_sell_price_missing"] = pd.to_numeric(
        merged["forecast_sell_price_missing"],
        errors="raise",
    ).astype("int8")
    merged["price_was_available_at_cutoff"] = merged[
        "price_was_available_at_cutoff"
    ].astype(bool)
    return merged


def _last_pre_cutoff_prices(
    training: pd.DataFrame,
) -> dict[str, tuple[float, pd.Timestamp]]:
    priced = training.loc[
        training["sell_price"].notna(), ["unique_id", "ds", "sell_price"]
    ]
    if priced.empty:
        return {}
    latest = priced.sort_values(["unique_id", "ds"]).groupby("unique_id").tail(1)
    return {
        str(row.unique_id): (float(row.sell_price), pd.Timestamp(row.ds))
        for row in latest.itertuples(index=False)
    }


def _validate_static_metadata(
    panel: pd.DataFrame,
    series_ids: tuple[str, ...],
    static_features: tuple[str, ...],
) -> None:
    relevant = panel.loc[panel["unique_id"].isin(series_ids)]
    missing = sorted(set(static_features) - set(relevant.columns))
    if missing:
        raise FeatureGenerationError(f"panel is missing static columns: {missing}")
    inconsistent: dict[str, list[str]] = {}
    for column in static_features:
        counts = relevant.groupby("unique_id")[column].nunique(dropna=False)
        changed = counts[counts > 1].index.astype(str).tolist()
        if changed:
            inconsistent[column] = changed
    if inconsistent:
        raise FeatureGenerationError(
            f"static metadata changed within series: {inconsistent}"
        )


def _fit_categorical_encoders(
    training: pd.DataFrame,
    categorical_features: tuple[str, ...],
) -> dict[str, dict[str, int]]:
    encoders: dict[str, dict[str, int]] = {}
    for feature in categorical_features:
        values = sorted(
            value
            for value in {_normalize_category(value) for value in training[feature]}
            if value
        )
        encoders[feature] = {"": 0, "__unknown__": 1} | {
            value: index + 2 for index, value in enumerate(values)
        }
    return encoders


def _encode_series(values: pd.Series, mapping: dict[str, int]) -> pd.Series:
    return values.map(
        lambda value: mapping.get(_normalize_category(value), mapping["__unknown__"])
    ).astype("int32")


def _normalize_category(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value)


def _encoded_name(feature: str) -> str:
    return f"{feature}_code"


def _known_feature_columns(known_features: tuple[str, ...]) -> tuple[str, ...]:
    columns: list[str] = []
    for feature in known_features:
        if feature in {"event_type_1", "event_type_2"}:
            columns.append(_encoded_name(feature))
        else:
            columns.append(feature)
    return tuple(columns)


def _feature_mapping(
    config: ForecastingConfig,
    static_columns: tuple[str, ...],
    dynamic_columns: tuple[str, ...],
) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for raw_feature, encoded in zip(
        config.static_features,
        static_columns,
        strict=True,
    ):
        mapping[encoded] = raw_feature
    for column in dynamic_columns:
        if column in PRICE_FEATURE_COLUMNS:
            mapping[column] = "origin-known carried-forward sell_price"
        elif column.endswith("_code") and column.startswith("event_type_"):
            mapping[column] = column.removesuffix("_code")
        elif column.endswith("_present"):
            mapping[column] = column.removesuffix("_present")
        else:
            mapping[column] = column
    mapping.update(target_feature_mapping(config))
    return mapping


def _is_present(values: pd.Series) -> pd.Series:
    return values.map(lambda value: bool(_normalize_category(value).strip()))


def _validate_no_duplicate_names(names: tuple[str, ...]) -> None:
    if len(set(names)) != len(names):
        raise FeatureGenerationError("generated feature names contain duplicates")
