# Methodology

## Forecasting Methodology

Forecast daily unit demand for multiple item-store series over a 28-day horizon. Forecasts should support both model comparison and later inventory decisions.

The core panel should follow the common forecasting convention:

| Field | Meaning |
| --- | --- |
| `unique_id` | Item-store series identifier |
| `ds` | Daily timestamp |
| `y` | Daily unit demand |

Original M5 identifiers should remain available for slicing metrics by store, department, category, item, and state.

## Architecture

```mermaid
flowchart LR
  raw["M5 raw files"] --> panel["validated prepared panel"]
  panel --> validation["rolling-origin validation"]
  validation --> models["seasonal naive, AutoETS, LightGBM"]
  models --> intervals["conformal prediction intervals"]
  intervals --> inventory["policy simulation"]
  inventory --> tradeoff["service-cost analysis"]
  tradeoff --> optimization["portfolio optimization"]
  optimization --> holdout["locked final holdout"]
  holdout --> app["Streamlit decision-support interface"]
```

## Approved Models

Version 1 includes five forecasting approaches:

| Model | Purpose |
| --- | --- |
| Last-value baseline | Minimal recency benchmark |
| Seasonal naive, period 7 | Weekly seasonality benchmark |
| Seasonal naive, period 28 | Four-week seasonality benchmark |
| AutoETS with StatsForecast | Statistical time-series benchmark |
| Global LightGBM with MLForecast | Machine-learning model shared across series |

Version 1 excludes transformers, neural forecasting models, random train/test splits, external APIs, and production-scale distributed training.

## Feature Design

Approved features:

- Lags: 1, 7, 14, and 28 days.
- Rolling means: 7 and 28 days.
- Rolling standard deviations: 7 and 28 days.
- Day of week.
- Month.
- Event indicators.
- SNAP indicators.
- Sell price.
- Leakage-safe price changes.

Lag and rolling features must use only values available before the forecast origin. A rolling statistic for day `t` must be computed from shifted demand, not from `y_t`. For recursive multi-step forecasts, lagged target features for horizon steps beyond day 1 must use either observed history before the origin or previous forecasted values generated within that same forecast path.

Calendar features such as day of week, month, public events, and SNAP flags may be treated as known-in-advance in the M5 setup. Calendar joins still must be made only by `d` or date, never by looking at future demand. Do not derive event features from future sales response.

Sell price requires stricter treatment. The raw M5 price table contains historical realized weekly prices, including prices in validation and final holdout periods. For model features, future target-period prices are allowed only if the experiment explicitly declares a planned-price scenario available at the forecast origin. The default leakage-safe scenario should carry forward the last known price, use only prices known at the origin, or use a predeclared price plan. Realized future prices may be used after the fact for evaluation weighting, but not silently as forecasting features.

## Rolling-Validation Design

Use a 28-day forecast horizon and four rolling-origin validation windows. No random splitting is allowed.

Validation windows are calculated from the prepared panel's date index, not from hard-coded dates. The final 28 days are reserved as a holdout and are not used for baseline model comparison, metric ranking, segment-threshold calculation, residual calibration, or Streamlit forecast exploration.

Cutoff calculation works backward from the start of the final holdout:

1. Sort the balanced daily date index.
2. Set the final holdout to the last 28 dates.
3. End the latest validation window on the date immediately before the final holdout.
4. Set each cutoff 28 days before its validation end.
5. Move earlier cutoffs backward by the configured rolling step size.

For the full M5 history, the approved four-window design corresponds to:

| Window | Train through | Validate on |
| --- | --- | --- |
| Validation 1 | `d_1801` | `d_1802` to `d_1829` |
| Validation 2 | `d_1829` | `d_1830` to `d_1857` |
| Validation 3 | `d_1857` | `d_1858` to `d_1885` |
| Validation 4 | `d_1885` | `d_1886` to `d_1913` |
| Final holdout | `d_1913` after model selection | `d_1914` to `d_1941` |

Each validation row defines a forecast origin at the end of the training period. Validation target periods do not overlap. Training windows intentionally expand: for example, validation 2 may train through `d_1829`, which includes observations that were validation targets for validation 1, because those observations would be known by the later origin.

The demo configuration uses the same calculation with two rolling windows for faster local execution. With the current `m5_demo` prepared panel, the expected baseline row count is `20 selected series * 2 validation windows * 28 horizon days * 3 baseline models = 3,360 forecast rows`. The expected candidate-comparison row count is `20 selected series * 2 validation windows * 28 horizon days * 5 models = 5,600 forecast rows`.

The representative portfolio configuration, `configs/portfolio.yaml`, restores the approved four-window design for 300 complete item-store series across `CA_1`, `TX_1`, and `WI_1`. Its expected candidate and probabilistic forecast row counts are `300 selected series * 4 validation windows * 28 horizon days * 5 models = 168,000 rows`. The same final 28 days remain reserved as holdout and must not be used by the portfolio run.

Within each validation fold, transformations that learn from data, including encoders, scalers, demand-volume thresholds, and feature imputers, must be fit on that fold's training period only. Across folds, model and hyperparameter selection may use validation results from historical validation windows only. The final holdout must be used only once for final evaluation after model and hyperparameter choices are fixed. If a later subset uses fewer days, the same structure should be generated relative to the selected maximum date while preserving the configured validation windows and one 28-day final holdout.

## Implemented Baseline Definitions

The baseline phase implements only three point-forecast baselines:

| Model | Definition |
| --- | --- |
| `last_value` | Every future horizon step equals the last observed `y` at or before the cutoff |
| `seasonal_naive_7` | Horizon step `h` repeats the observation 7 days before the target date; for horizons beyond 7, repeat the latest 7-day pre-origin pattern |
| `seasonal_naive_28` | Horizon step `h` repeats the observation 28 days before the target date; for horizons beyond 28, repeat the latest 28-day pre-origin pattern |

Baselines receive only training rows with `ds <= cutoff`. Validation actuals and final-holdout actuals are not passed into the forecast path. Forecasts are constrained to be finite and nonnegative; zero forecasts remain valid.

## Intermittent Demand Treatment

M5 item-store demand is often sparse or intermittent. Version 1 keeps the approved model list, but the implementation must explicitly handle intermittent-demand consequences:

- Compute demand-volume and intermittency diagnostics from training history only, such as nonzero demand share, average demand interval, and squared coefficient of variation when sample size is adequate.
- Do not use MAPE for model selection or reporting, because zero actual demand makes it unstable or undefined.
- Keep WAPE at an aggregate level or for groups with positive actual-demand denominators; mark zero-denominator groups as undefined rather than forcing a zero or infinite score.
- Provide deterministic fallbacks for all-zero, near-all-zero, or very short effective histories, such as zero forecast or an approved naive baseline.
- Clip or otherwise constrain negative demand forecasts and lower prediction bounds to zero before inventory use.
- Report interval coverage separately for low-volume or intermittent segments because nominal coverage can hide poor calibration for sparse series.

## Metrics

Required accuracy metrics:

Let `y` be actual demand and `y_hat` be the point forecast for the same item-store-day.

- MAE: `mean(abs(y - y_hat))`.
- RMSE: `sqrt(mean((y - y_hat)^2))`.
- WAPE: `sum(abs(y - y_hat)) / sum(abs(y))` for an aggregation group with `sum(abs(y)) > 0`.
- Forecast bias: `sum(y_hat - y) / sum(abs(y))` when `sum(abs(y)) > 0`; positive values mean over-forecasting.
- Revenue-weighted WAPE: `sum(price_eval * abs(y - y_hat)) / sum(price_eval * abs(y))` where `price_eval` is an evaluation-period realized or approved planned price and the denominator is positive.

WAPE, forecast bias, and revenue-weighted WAPE are stored as undefined when their denominators are zero. They must not be displayed as zero. Revenue-weighted WAPE excludes rows with missing or negative evaluation prices, performs no price imputation, and records included and excluded counts. Aggregated WAPE values are calculated from aggregated numerators and denominators, not by averaging per-series WAPE.

Required metric cuts:

- By model.
- By validation window.
- By horizon step.
- By item-store series.
- By store.
- By department.
- By category.
- By demand-volume segment.

Demand-volume segments are computed from historical training demand only for each validation origin. Zero-demand series are assigned to `zero`; positive-demand series are split into robust `low`, `medium`, and `high` groups. Intermittent demand is labeled descriptively as `0 < nonzero-demand share <= 0.20` using training history only. Do not compute segment thresholds using validation or final holdout demand. Every metrics artifact should include numerator and denominator columns so undefined WAPE, bias, or revenue-weighted WAPE cases are auditable.

## Model Selection

Model selection should use historical validation windows only. Before running final evaluation, predeclare:

- Primary selection metric.
- Tie-breakers.
- Eligible models.
- Eligible hyperparameter grids.
- Whether selection is global for the portfolio or segmented by a predeclared business grouping.

A simple version-1 rule can rank models by validation WAPE or revenue-weighted WAPE, with secondary checks for bias and interval quality. Do not switch the primary metric after seeing final holdout results. Do not choose a separate winner for each SKU unless that policy was defined before validation and has enough historical evidence to avoid overfitting.

Final holdout metrics are for reporting only. They must not trigger hyperparameter changes or model re-selection.

## Final Pre-Holdout Decision Lock

The final evaluation lock is documented in `docs/FINAL_EVALUATION_PLAN.md` and machine-readable in `configs/final_evaluation.yaml` and `artifacts/final_evaluation/m5_final_selection_report.json`. It uses only `m5_portfolio` validation artifacts and predeclares the final-holdout choices before any final-holdout target values are read.

Locked validation decisions:

- Primary forecast model: `lightgbm_global`.
- Benchmark model: `seasonal_naive_7`.
- Fallback model: `autoets_7`.
- Inventory policy: `probabilistic_forecast_sensitivity` for `lightgbm_global`, 95% interval family, service multiplier `0.50`, service target `micro_fill_rate >= 0.95`.
- Optimization source: `point_forecast / lightgbm_global`, evaluated under nonbinding, balanced, and tight synthetic constraint scenarios.

The selected service multiplier is an operational safety multiplier interpolated between point-forecast protection demand and the 95% upper-interval protection demand. It must not be described as having conformal coverage. The final-holdout evaluator must reject changed series samples, changed validation artifact hashes, changed raw input checksums, changed model or policy settings, and any planning-time request for final-holdout `y` values. It records `preflight_complete`, `evaluation_started`, `evaluation_complete`, or `evaluation_failed` in `artifacts/final_evaluation/m5_final_run_state.json` and rejects any rerun after completion or target access.

The final evaluator fits only the locked three forecast models through `2016-04-24`, scores the `2016-04-25` through `2016-05-22` holdout once, creates intervals from pre-holdout validation residuals only, evaluates the selected unconstrained probabilistic sensitivity inventory policy with contextual benchmarks, and runs a separate point-forecast constrained optimization experiment. The optimization results must not be described as constrained versions of the selected probabilistic sensitivity policy.

Final-holdout findings:

- `autoets_7` achieved better holdout WAPE than locked `lightgbm_global`: 82.11% versus 83.06%.
- The selected `probabilistic_forecast_sensitivity / lightgbm_global` inventory policy had validation micro fill rate 95.36% and final-holdout micro fill rate 92.64%.
- The locked 95% micro-fill service target was missed on holdout.
- No model reselection, interval recalibration, service-multiplier change, policy change, or optimization-source change occurred after holdout target access.

The first authorized final-holdout execution accessed targets and failed before writing usable results because of an operational report-assembly schema mismatch. One explicitly authorized controlled recovery completed successfully. The recovery changed no scientific or decision-making settings.

## Implemented Uncertainty Methodology

The probabilistic phase produces:

- 80% prediction intervals.
- 95% prediction intervals.
- Empirical interval coverage.
- Coverage gap.
- Mean and median interval width.
- Interval score.
- Lower-miss, upper-miss, and lower-bound clipping rates.

Intervals are model-agnostic symmetric split-conformal prediction intervals for future demand outcomes. They are not confidence intervals for an estimated mean and they are not causal uncertainty estimates.

For an evaluation cutoff, the implementation creates additional historical rolling forecasts whose target dates end before that evaluation cutoff. Absolute residuals are calculated from those out-of-sample historical forecasts and pooled by model and horizon step. The evaluated validation window, later validation windows, final holdout observations, future target values, and future actual prices are not used for calibration.

For a point forecast `p` and calibrated absolute-residual quantile `q`:

```text
raw_lower = p - q
raw_upper = p + q
lower = max(0, raw_lower)
upper = max(lower, raw_upper)
```

Raw lower bounds are preserved for diagnostics, and operational lower bounds are clipped to zero.

The finite-sample conformal quantile for nominal coverage `c` and `n` residuals uses rank:

```text
rank = min(n, ceil((n + 1) * c))
```

The selected quantile is the observed residual at that 1-based sorted rank, equivalent to a non-interpolated `higher` method. The default levels are 0.80 and 0.95.

The default calibration design uses four calibration windows, a 28-day calibration horizon, 28-day step size, residual grouping by model and horizon step, and minimum residual count 30. If a model/horizon-step pool has fewer than 30 residuals, the fallback uses residuals pooled across all horizon steps for the same model only. The fallback is recorded as `model_all_horizon_steps`; if the same-model pool is still insufficient, the pipeline fails.

Coverage is calculated directly from probabilistic forecast rows as `mean(lower <= y <= upper)`. Coverage gap is empirical coverage minus nominal coverage, so positive values mean overcoverage and negative values mean undercoverage. Interval score uses the standard central interval score with `alpha = 1 - nominal_level`.

The demo subset has only 20 series and two evaluation windows. Coverage diagnostics from this subset are useful for validating implementation behavior, but they do not establish portfolio-wide coverage and do not guarantee coverage under arbitrary temporal or distributional drift.

## Implemented Inventory Simulation Methodology

The inventory phase translates existing validation forecasts into synthetic lost-sales replenishment scenarios. It reads prepared observations, candidate point forecasts, probabilistic forecast intervals, candidate metrics, interval metrics, and the interval manifest. It validates required schemas before simulation and fails if forecast artifacts are incomplete or if any validation inventory input includes final-holdout dates. The final-holdout evaluator uses a separate guarded path that permits final-holdout demand only after preflight and only for retrospective evaluation after simulated decisions.

The implemented demo keeps the approved 28-day forecast horizon and existing validation cutoffs. The final 28-day holdout is not used for synthetic logistics generation, initial inventory, policy calibration, inventory evaluation, model selection, or cost comparison.

M5 provides realized demand, calendar, identifiers, and sell prices. It does not provide suppliers, lead times, inventory positions, MOQs, case packs, supplier capacity, holding costs, stockout penalties, order costs, purchase costs, lost sales, or backorders. The inventory phase therefore creates deterministic synthetic logistics fields, labeled as synthetic in artifacts and Streamlit.

Synthetic static attributes are deterministic by `random_seed` and `unique_id`; Python's built-in hash is not used. Initial inventory is generated by `unique_id` and cutoff using only demand at or before the cutoff. The default lookback is 56 days. Initial on-hand inventory is based on trailing mean demand over the mean lead time plus review period, rounded up to the synthetic case pack. Initial units on order are usually zero under a deterministic low-probability scenario. Initial backorders are zero because version 1 implements lost-sales mode only.

Lead times are stochastic positive integers drawn for every series, cutoff, replication, and review event. Common random numbers are used: the same lead-time draw is reused across all policy/model combinations for a given series, cutoff, replication, and review event. Validation-period realized demand is fixed across replications; lead-time variation is the only stochastic driver in the current simulator.

Daily event order:

1. Receive purchase orders whose sampled lead time has elapsed.
2. At review points, calculate inventory position and place any order.
3. Realize validation-period demand.
4. Fulfill from available on-hand inventory.
5. Record lost units when demand exceeds on-hand inventory.
6. Calculate end-of-day holding, stockout, and ordering costs.
7. Carry remaining on-hand inventory and open orders forward.

Inventory position at review is:

```text
on_hand + units_on_order - backorders
```

Backorders are always zero in the implemented lost-sales scenario. Fulfilled units are `min(on_hand_available, demand)`, lost units are `demand - fulfilled`, and ending on hand is `on_hand_available - fulfilled`. Orders arriving after the 28-day simulation horizon remain open.

Implemented policy/model combinations:

- `historical_average / historical_benchmark`
- `point_forecast` for `last_value`, `seasonal_naive_7`, `seasonal_naive_28`, `autoets_7`, and `lightgbm_global`
- `probabilistic_forecast` for the same five models

The historical-average benchmark uses pre-cutoff trailing mean and standard deviation only. The order-up-to level is expected protection-period demand plus Normal safety stock using the configured target service level. This benchmark is not optimized.

Point-forecast policies sum available daily point forecasts over the mean-lead-time-plus-review protection period. Forecast rows are never extended beyond the 28-day validation forecast horizon. When the protection period reaches past the available horizon, the policy truncates to available forecast days and records the missing days and truncation flag.

Probabilistic policies sum available daily upper prediction interval bounds at the configured level, 95% by default. This is a conservative marginal-bound approximation. It is not a formally calibrated joint 95% lead-time-demand quantile and does not guarantee a 95% cycle service level.

Order quantities record every rounding step:

```text
unconstrained quantity
nonnegative quantity
MOQ-adjusted quantity
case-pack-adjusted quantity
final supplier-capacity-capped quantity
capacity-constrained units
```

Cross-SKU budget, warehouse-capacity allocation, and OR-Tools solving are handled only by the separate constrained optimization phase after inventory artifacts exist.

Cost definitions:

- Holding cost: `ending_on_hand * holding_cost_per_unit_day`.
- Stockout cost: `lost_units * stockout_cost_per_unit`.
- Ordering cost: fixed order cost when final order quantity is positive.
- Primary operating cost: holding cost plus stockout cost plus ordering cost.
- Purchase value: final order quantity times purchase cost per unit, reported separately by default.

Fill rate is `fulfilled_demand / total_demand` and is undefined when total demand is zero. Cycle service level is the share of completed review cycles with no stockout event. Inventory turnover is fulfilled demand divided by average on-hand inventory and is undefined when average inventory is zero. Replication summaries report means, medians, standard deviations, p05, and p95 values by series, cutoff, policy, and model.

## Implemented Constrained Optimization Methodology

The optimization phase reads existing probabilistic forecast, logistics scenario, lead-time, inventory simulation, and policy-analysis artifacts. It writes only to `artifacts/optimization`; it does not modify `data/raw`, `data/processed`, forecast artifacts, evaluation artifacts, or prior inventory artifacts.

The optimization unit is one shared portfolio model for every store, validation cutoff, simulation replication, review date, source policy/model combination, and constraint scenario. All selected SKUs in the store are solved jointly in that model. The default source combinations are `historical_average / historical_benchmark`, `point_forecast / lightgbm_global`, and `probabilistic_forecast / lightgbm_global`.

For each SKU, the solver uses integer decision variables for pack count, binary order activation, target shortfall, and target excess. Order quantity is `pack_count * case_pack_size`. MOQ is enforced by `pack_count >= ceil(MOQ / case_pack_size) * order_active`; zero activation forces zero packs. Supplier capacity is enforced through the maximum feasible pack count. Shared constraints enforce:

```text
sum(purchase_cost_per_unit_i * order_quantity_i) <= review_budget
sum(order_quantity_i) <= effective_unit_capacity
```

Monetary coefficients and budget amounts are rounded to integers with the configured `cost_scale` before CP-SAT sees them. Unscaled coefficients are retained in diagnostics. Invalid, nonfinite, negative, or overflowing objective coefficients fail clearly.

Synthetic portfolio constraints are generated once per store, cutoff, replication, review date, and constraint scenario from the historical-average benchmark's unconstrained valid proposals. The same budget and effective capacity are reused across source policy/model combinations. The formulas are:

```text
review_budget =
  max(minimum_review_budget, reference_purchase_value * review_budget_ratio)

receiving_capacity =
  max(minimum_receiving_capacity_units, reference_order_units * receiving_capacity_ratio)

available_storage_capacity =
  max(0, warehouse_capacity_units - current_total_on_hand - current_total_units_on_order)

effective_unit_capacity =
  min(receiving_capacity, available_storage_capacity)
```

The warehouse capacity is a conservative unit-count approximation. It does not model volume, item dimensions, locations, dock capacity, or arrival-date-specific storage.

The objective minimizes forecast-derived target-shortfall penalty, target-excess penalty, fixed ordering cost, and an optional purchase-value term. The default purchase-value objective weight is zero because purchase value is already constrained by budget. Target shortfall is an inventory-target proxy, not realized lost sales. Minimizing this proxy does not guarantee minimum realized operating cost.

Urgency multipliers are derived from forecasted days until stockout only:

```text
urgency = 1 + max(0, review_period_days - expected_days_until_stockout) / review_period_days
```

The multiplier is bounded between 1.0 and 2.0. If forecast-derived expected days until stockout cannot be calculated, the multiplier falls back to 1.0 and the decision row records that fallback.

The validation optimized simulation uses the same realized validation demand paths, lead-time paths, logistics scenarios, random seed, and event order as the unconstrained simulator. Actual validation demand is used only after optimization decisions have been made. It is never used to construct target gaps, objective coefficients, shared constraints, or allocation priorities. Final-holdout optimization is allowed only inside the guarded final evaluator after preflight authorization and with the locked `point_forecast / lightgbm_global` source.

Solver status is recorded for every run. The pipeline accepts `OPTIMAL` and accepts `FEASIBLE` with a warning; it fails clearly on `INFEASIBLE`, `MODEL_INVALID`, and `UNKNOWN`. Because zero orders are allowed, normal scenario models should be feasible.

Constrained evaluation reports macro fill rate, micro fill rate from aggregate fulfilled and demand components, lost units, cycle service level, average inventory, holding cost, stockout cost, ordering cost, total operating cost, purchase value, number of orders, total ordered units, budget utilization, capacity utilization, deferred-unit rate, and Pareto classifications. It clearly distinguishes solver proxy objective values from realized retrospective inventory outcomes.

## Leakage Risks and Preventive Controls

| Risk | Preventive control |
| --- | --- |
| Random splitting of time-series rows | Generate validation windows by forecast origin |
| Target leakage in rolling features | Shift demand before rolling aggregation |
| Using validation demand in feature engineering | Fit and transform within each origin boundary |
| Using final holdout for model choice | Lock model and hyperparameters before final evaluation |
| Price leakage | Default to origin-known or carried-forward prices; use target-period realized prices only for evaluation weighting or explicit planned-price scenarios |
| Calendar leakage | Allow only known-in-advance calendar fields; do not derive calendar encodings from future demand response |
| Cross-series leakage through aggregate features | If aggregate features are added later, compute them using origin-safe histories |
| Segment leakage | Compute demand-volume segments from training history only |
| Artifact leakage | Store origin, train cutoff, validation range, and model config with every forecast artifact |
| Intermittent-demand metric failure | Mark zero-denominator WAPE groups as undefined and report numerator and denominator |
| Prediction interval misuse | Label intervals as prediction intervals and evaluate empirical coverage |
| Inventory initial-state leakage | Generate initial inventory from demand at or before each cutoff only |
| Inventory final-holdout leakage | Validation inventory inputs must end before the final holdout; final evaluation permits holdout demand only after preflight and after each simulated decision |
| Future policy information leakage | Replenishment policies consume forecast artifacts and synthetic logistics fields, not validation demand |
| Unfair policy comparison | Use common lead-time random numbers and identical realized validation demand across policy/model combinations |
| Prediction interval overclaim | Label summed marginal upper bounds as an approximation, not a calibrated joint service guarantee |
| Optimization target leakage | Build target gaps and objective coefficients from forecasts and synthetic state only; use validation demand only after solver decisions |
| Optimization constraint leakage | Generate shared budgets and capacities from historical-average reference proposals, current synthetic state, and configured ratios only |
| Optimization final-holdout leakage | Validation optimization inputs must end before the final holdout; final optimization runs only in explicit final-evaluation mode and records that the optimizer source is `point_forecast / lightgbm_global` |

## Reproducibility

- Use deterministic random seeds.
- Store model names, package versions, selected series, validation windows, and configuration in artifacts.
- Keep tests based on small synthetic fixtures.
- Do not fabricate metrics or runtime claims.
- Keep version 1 executable on a normal MacBook by bounding series count and using efficient file formats.

## Implemented Data-Preparation Methodology

The data-ingestion phase validates and prepares M5 observations before any forecasting work. It does not create lag features, rolling features, forecasts, validation splits, prediction intervals, inventory simulations, or optimization outputs.

Sampling operates on complete item-store series. Explicit store, department, and category filters are applied first; then `max_series` is applied using deterministic `first`, seeded `random`, or seeded `stratified` sampling. Individual dates are never sampled.

The `stratified` strategy groups eligible series by `store_id`, `cat_id`, and `dept_id`. It allocates the requested count as evenly as practical, respects available capacity within each stratum, redistributes unused allocation to strata with remaining capacity, and samples deterministically within strata from the configured random seed. When enough eligible series exist, it must return exactly the requested count and record requested, available, and selected counts in the sampling report.

The wide sales table is converted to long format by melting detected contiguous `d_<integer>` columns. Leading zero demand and all zero-demand observations are preserved. Negative demand is fatal. Missing sell prices are preserved as null and flagged with `is_price_available`; no price imputation, forward-fill, or backward-fill is performed.

Missing-price summaries report both a fraction and a percentage-point value. `missing_price_rate` is constrained to `[0, 1]`; `missing_price_percentage` is constrained to `[0, 100]`. Human-facing CLI and Streamlit text formats the rate as a percentage, for example `14.34%`.

Intermittent demand is classified descriptively as `0 < nonzero-demand share <= 0.20`. This label is used only in data-quality reporting and never filters or alters series.

The representative portfolio workflow should use `UV_CACHE_DIR=.uv-cache` and the `m5_portfolio` prefix. Runtime and peak process memory are recorded per phase where the local platform exposes those measurements.

## Implemented Baseline-Evaluation Methodology

The baseline-evaluation phase reads prepared observations from `data/processed` and writes generated outputs under `artifacts/forecasts` and `artifacts/evaluations`. It does not modify `data/raw` or `data/processed`.

The backtest validates that the prepared panel is balanced, daily, sorted within series, free of duplicate `unique_id` and `ds` rows, and free of missing or negative demand. It verifies sufficient history for the 28-day seasonal naive baseline before constructing validation windows.

The backtest manifest records validation cutoffs, the final-holdout date range, expected and actual forecast row counts, source prepared-artifact paths, metric formulas, random seed, warnings, and confirmations that the final holdout was untouched and no synthetic logistics variables were used.

## Implemented Candidate-Model Methodology

The candidate phase adds two point-forecast models to the existing baselines without changing the rolling-origin validation design:

- `autoets_7`: StatsForecast AutoETS with daily frequency, automatic ETS model selection, weekly season length 7, one model per item-store series, expanding history through each cutoff, and nonnegative operational clipping.
- `lightgbm_global`: one global LightGBM Poisson regressor fit through MLForecast across all selected item-store series at each cutoff.

The fixed LightGBM configuration is:

| Parameter | Value |
| --- | ---: |
| `objective` | `poisson` |
| `learning_rate` | `0.05` |
| `n_estimators` | `300` |
| `num_leaves` | `31` |
| `max_depth` | `-1` |
| `min_child_samples` | `20` |
| `subsample` | `0.9` |
| `colsample_bytree` | `0.9` |
| `reg_alpha` | `0.0` |
| `reg_lambda` | `0.1` |
| `random_state` | project seed |
| `verbosity` | quiet |

No hyperparameter tuning is implemented in this phase. The installed LightGBM API is checked so unsupported fixed parameters are not silently discarded.

LightGBM uses MLForecast built-in lag transformations for lags 1, 7, 14, and 28, plus rolling means and rolling standard deviations over 7 and 28 days from lag-1 target values. These target-derived features are shifted: feature values for forecast target date `t` must not include `y_t`. Recursive multi-step forecasts use MLForecast's recursive prediction path, so lags after the cutoff come from prior predictions from the same forecast path rather than validation actuals.

Calendar features are deterministic known-in-advance values: day of week, day of month, month, ISO week of year, and weekend indicator. M5 SNAP and event fields are treated as known-in-advance for validation dates under the documented project scenario. Event-name fields are represented as presence indicators. Event-type fields are integer encoded from each cutoff's training history, with unseen future event types mapped to an explicit unknown code rather than learned from target response.

Static features are item, department, category, store, and state identifiers encoded as integer codes. They must remain constant within each `unique_id`; a change is fatal.

The current price scenario is `carried_forward`. For each cutoff and series, LightGBM receives:

- `forecast_sell_price`: the last non-null sell price observed at or before the cutoff, carried across the 28-day validation horizon.
- `price_was_available_at_cutoff`: whether such a pre-cutoff price exists.
- `forecast_sell_price_missing`: numeric missing indicator.
- `days_since_last_known_price`: days between the forecast target date and the last pre-cutoff known price.

Series with no pre-cutoff valid price keep `forecast_sell_price` and `days_since_last_known_price` as null and use the missing indicator. Actual validation-period `sell_price` remains attached only for revenue-weighted evaluation; changing future actual prices must not change LightGBM predictions.

AutoETS failures are not silently replaced with zeros. A failing series/cutoff records the series ID, cutoff, exception type, and concise message, and the pipeline fails by default. Negative raw AutoETS forecasts are preserved in `raw_prediction` and clipped to zero in `prediction` for operational nonnegative demand forecasting. Candidate diagnostics record runtimes, fitted-series counts, failure counts, clipping counts, missing-price counts at cutoff, and package versions.

Candidate artifacts may identify the lowest overall validation WAPE, lowest MAE, lowest absolute bias, and fastest model, but this is not production model selection. Results are demo-subset validation metrics and must not be presented as final-holdout performance or business impact.

## Implemented Probabilistic-Evaluation Methodology

The probabilistic phase reads existing candidate forecasts and prepared observations, writes generated outputs under `artifacts`, and does not modify `data/raw`, `data/processed`, or prior candidate artifacts.

For each candidate evaluation cutoff, calibration cutoffs are derived from the prepared panel date index rather than hard-coded dates. Calibration forecasts reuse the same candidate model definitions: last value, seasonal naive 7, seasonal naive 28, AutoETS with weekly seasonality, and global LightGBM with the carried-forward price scenario. Candidate point forecasts remain unchanged in the probabilistic artifact.

The calibration summary records evaluation cutoff, calibration target date range, model, horizon step, nominal level, alpha, residual count, horizon-specific available count, residual scope, conformal quantile, fallback usage, calibration cutoffs, fallback hierarchy, and quantile rank/probability. The interval manifest records method configuration, validation cutoffs, final-holdout dates, residual counts, fallback counts, clipping counts, and confirms the final holdout was untouched.
