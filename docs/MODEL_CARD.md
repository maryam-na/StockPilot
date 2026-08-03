# Model Card

## Scope

This model card covers the point-forecast models, validation procedure, conformal prediction intervals, and locked final-holdout forecast results. Inventory simulation and replenishment policies are documented separately in `docs/INVENTORY_POLICY_CARD.md` because those results depend on synthetic logistics assumptions as well as demand forecasts.

## Models

| Model | Implementation | Notes |
| --- | --- | --- |
| `last_value` | Local baseline | Repeats the last observed pre-cutoff demand |
| `seasonal_naive_7` | Local baseline | Repeats the latest weekly pre-cutoff pattern |
| `seasonal_naive_28` | Local baseline | Repeats the latest 28-day pre-cutoff pattern |
| `autoets_7` | StatsForecast AutoETS | One automatic ETS model per item-store series, weekly seasonality |
| `lightgbm_global` | MLForecast + LightGBM | One global Poisson regression model across selected item-store series |

## Validation

The demo uses:

- 28-day forecast horizon
- 2 rolling-origin validation windows
- 28-day rolling step
- final 28-day holdout excluded from candidate metrics
- 20 selected item-store series

The base configuration keeps the approved four-window design.

Candidate results are historical validation metrics. The final decision lock used the `m5_portfolio` validation artifacts, not the demo subset alone. Final-holdout metrics are reported only after model and policy choices are fixed.

## Final Holdout Forecast Results

The locked final-holdout evaluation used 300 item-store series, training through `2016-04-24`, and a holdout from `2016-04-25` through `2016-05-22`.

| Model | Holdout WAPE | MAE | RMSE | Forecast bias | Revenue-weighted WAPE |
| --- | ---: | ---: | ---: | ---: | ---: |
| `autoets_7` | 82.11% | 0.875967 | 1.623017 | -13.55% | 89.49% |
| `lightgbm_global` | 83.06% | 0.886100 | 1.625475 | -15.88% | 89.92% |
| `seasonal_naive_7` | 97.12% | 1.036071 | 2.005736 | -16.75% | 103.95% |

`lightgbm_global` remains the selected primary model because it was selected before holdout access using the locked validation scoring procedure. `autoets_7` had better holdout WAPE; this is reported as selection regret and did not cause reselection.

## AutoETS Configuration

- StatsForecast `AutoETS`
- daily frequency
- `season_length = 7`
- automatic ETS model form
- one model per series
- nonnegative clipping after raw forecast generation
- failures recorded by series and cutoff; pipeline fails by default

## LightGBM Configuration

- MLForecast recursive forecasting
- LightGBM objective: `poisson`
- `learning_rate = 0.05`
- `n_estimators = 300`
- `num_leaves = 31`
- `max_depth = -1`
- `min_child_samples = 20`
- `subsample = 0.9`
- `colsample_bytree = 0.9`
- `reg_alpha = 0.0`
- `reg_lambda = 0.1`
- `random_state = project seed`

The final lock used the fixed LightGBM configuration above. No post-holdout hyperparameter tuning was performed.

## Prediction Intervals

The probabilistic phase adds 80% and 95% symmetric split-conformal prediction intervals to every candidate model:

- `last_value`
- `seasonal_naive_7`
- `seasonal_naive_28`
- `autoets_7`
- `lightgbm_global`

Calibration uses additional historical rolling forecasts whose target dates end before the evaluation cutoff. Absolute residuals are pooled by model and horizon step. If a model/horizon-step pool is below the configured minimum residual count, calibration falls back only to all horizon steps for the same model; no other model's residuals are substituted.

For point forecast `p` and conformal absolute-residual quantile `q`, the raw interval is `p - q` to `p + q`. Operational lower bounds are clipped to zero, while raw lower bounds are preserved for clipping diagnostics.

These are prediction intervals for future demand observations, not confidence intervals for the mean forecast. Validation coverage is diagnostic and should not be read as a coverage guarantee under arbitrary distribution shift.

## Features

AutoETS uses only historical `y` through each cutoff.

LightGBM uses shifted lags, shifted rolling statistics, deterministic date features, known-in-advance M5 calendar/SNAP/event features, static series identifiers, and carried-forward price features. Validation actual demand and actual future prices are not used as forecasting inputs.

## Metrics

Candidate comparison reports:

- MAE
- RMSE
- WAPE
- forecast bias
- revenue-weighted WAPE

WAPE, bias, and revenue-weighted WAPE are undefined when denominators are zero. Aggregate WAPE is computed from aggregate numerator and denominator components, not by averaging per-series WAPE.

Interval validation reports:

- empirical coverage
- coverage gap
- mean interval width
- median interval width
- interval score
- lower-miss and upper-miss rates
- lower-bound clipping rate

## Final Holdout Recovery History

The first authorized final-holdout execution accessed targets but failed before writing usable result artifacts because report assembly expected `micro_total_operating_cost` in a service-target payload where that cost field was not present. One explicitly authorized controlled recovery completed successfully after an operational schema-adapter/report-assembly repair. No model, feature, policy, interval, inventory, synthetic-scenario, optimization, or selection settings changed between attempts.

## Limitations

- Demo subset is small and not portfolio-wide evidence.
- The final-holdout result is one locked temporal period, not a guarantee of future performance.
- No broad hyperparameter search was performed.
- LightGBM feature importance is predictive diagnostics only, not causal influence.
- M5 does not include inventory, suppliers, lead times, costs, or constraints; inventory artifacts use deterministic synthetic logistics variables.
- Inventory simulation outputs are synthetic scenario analyses, not current purchase orders or measured business-impact claims.
- OR-Tools optimization and cross-SKU allocation are outside this forecasting model card and are documented in `docs/OPTIMIZATION_MODEL_CARD.md`.
