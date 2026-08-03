# Feature Contract

The candidate forecasting phase writes the machine-readable feature contract to:

```text
artifacts/evaluations/m5_demo_feature_contract.json
```

The contract records every forecasting feature with:

- feature name
- feature type
- source
- static, historical, or known-in-advance classification
- availability rule
- missing-value treatment
- leakage risk
- whether AutoETS uses it
- whether LightGBM uses it

## Model Usage

AutoETS uses only:

- `unique_id`
- `ds`
- historical `y` where `ds <= cutoff`

Global LightGBM uses:

- Target lags: `lag1`, `lag7`, `lag14`, `lag28`
- Shifted rolling means: `rolling_mean_lag1_window_size7`, `rolling_mean_lag1_window_size28`
- Shifted rolling standard deviations: `rolling_std_lag1_window_size7`, `rolling_std_lag1_window_size28`
- Calendar features: `day_of_week`, `day_of_month`, `month`, `week_of_year`, `is_weekend`
- Known-in-advance M5 fields: `snap`, event-name presence indicators, event-type codes
- Static series codes: `item_id_code`, `dept_id_code`, `cat_id_code`, `store_id_code`, `state_id_code`
- Carried-forward price features: `forecast_sell_price`, `price_was_available_at_cutoff`, `forecast_sell_price_missing`, `days_since_last_known_price`

## Availability Rules

Target-derived features must be shifted before lags or rolling statistics are computed. A rolling statistic for forecast date `t` must not include `y_t`.

Recursive forecasts after the cutoff must use observed pre-cutoff demand or prior predictions from the same forecast path, not validation actuals.

Calendar, SNAP, and event fields are allowed for validation dates under the project assumption that the M5 calendar schedule is public and known in advance. Event type encoders are fit on training history at each cutoff; unseen future event types map to an unknown code.

The active price scenario is `carried_forward`. For each series and cutoff, future LightGBM rows use the last non-null `sell_price` observed at or before the cutoff. Actual validation-period prices remain available only for revenue-weighted evaluation.

## Forbidden Inputs

Forecasting models must not use:

- validation-period `y`
- final-holdout `y`
- actual future `sell_price` under the carried-forward scenario
- revenue-weighted evaluation fields as model inputs
- synthetic logistics variables

Prediction intervals, inventory features, replenishment variables, and optimization constraints are not part of this feature contract.
