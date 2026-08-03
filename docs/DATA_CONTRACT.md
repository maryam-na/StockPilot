# Data Contract

## Data Rules

- `data/raw` is immutable input.
- Never modify, rename, move, overwrite, or delete raw files.
- Never automatically download data.
- Transformed data must be written only to `data/processed`.
- Model, evaluation, inventory, optimization, and app-ready outputs must be written only to `artifacts`.
- Project code should use relative paths.
- Do not commit or duplicate the complete raw data.
- Original M5 variables and synthetic logistics variables must remain clearly classified.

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

## Inspection Scope

The raw input schema section is based on lightweight inspection only:

- File existence
- File sizes
- CSV headers
- Column counts and naming patterns
- Data types inferred from the first 10 records
- Up to 10 sample rows, compacted for the wide sales file

The complete `sell_prices.csv` and `sales_train_evaluation.csv` files were not loaded into memory. Row counts were not computed during this planning task.

## Inspected M5 Schemas

The raw input schemas below are the inspected M5 schemas for the planning stage.

## Raw Input Files

| File | Size | Role |
| --- | ---: | --- |
| `data/raw/calendar.csv` | 103,469 bytes | Maps M5 day keys to dates, calendar fields, events, and SNAP flags |
| `data/raw/sell_prices.csv` | 203,395,785 bytes | Weekly item-store sell prices |
| `data/raw/sales_train_evaluation.csv` | 121,736,518 bytes | Wide daily unit sales by item-store series |

## `calendar.csv`

Observed header:

```text
date, wm_yr_wk, weekday, wday, month, year, d, event_name_1, event_type_1, event_name_2, event_type_2, snap_CA, snap_TX, snap_WI
```

Column count: 14.

Sample-inferred field types:

| Column | Sample-inferred type | Notes |
| --- | --- | --- |
| `date` | date string | Example: `2011-01-29` |
| `wm_yr_wk` | integer | M5 week key used for price join |
| `weekday` | string | Day name |
| `wday` | integer | M5 weekday index |
| `month` | integer | Calendar month |
| `year` | integer | Calendar year |
| `d` | string | M5 day key, such as `d_1` |
| `event_name_1` | optional string | Empty when no event |
| `event_type_1` | optional string | Empty when no event |
| `event_name_2` | optional string | Empty in first 10 rows |
| `event_type_2` | optional string | Empty in first 10 rows |
| `snap_CA` | integer | SNAP flag, expected 0 or 1 |
| `snap_TX` | integer | SNAP flag, expected 0 or 1 |
| `snap_WI` | integer | SNAP flag, expected 0 or 1 |

First observed rows include `d_1` through `d_10`, starting at `2011-01-29`. The first event observed in the 10-row sample is `SuperBowl` with event type `Sporting` on `d_9`.

## `sell_prices.csv`

Observed header:

```text
store_id, item_id, wm_yr_wk, sell_price
```

Column count: 4.

Sample-inferred field types:

| Column | Sample-inferred type | Notes |
| --- | --- | --- |
| `store_id` | string | Example: `CA_1` |
| `item_id` | string | Example: `HOBBIES_1_001` |
| `wm_yr_wk` | integer | M5 week key |
| `sell_price` | float | Weekly sell price |

The first 10 sample rows are for `store_id = CA_1` and `item_id = HOBBIES_1_001`, with weeks `11325` through `11334`. Observed sample prices include `9.58` and `8.26`.

## `sales_train_evaluation.csv`

Observed column pattern:

- 6 identifier columns: `id`, `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id`
- 1,941 daily demand columns: `d_1` through `d_1941`
- 1,947 total columns

First 20 columns:

```text
id, item_id, dept_id, cat_id, store_id, state_id, d_1, d_2, d_3, d_4, d_5, d_6, d_7, d_8, d_9, d_10, d_11, d_12, d_13, d_14
```

Last 10 columns:

```text
d_1932, d_1933, d_1934, d_1935, d_1936, d_1937, d_1938, d_1939, d_1940, d_1941
```

Sample-inferred field types:

| Column group | Sample-inferred type | Notes |
| --- | --- | --- |
| `id` | string | Full item-store evaluation identifier |
| `item_id` | string | Item identifier |
| `dept_id` | string | Department identifier |
| `cat_id` | string | Category identifier |
| `store_id` | string | Store identifier |
| `state_id` | string | State identifier |
| `d_1` to `d_1941` | integer | Daily unit demand |

Compact first 10 sample rows:

| `id` | `store_id` | `state_id` | `d_1` | `d_2` | `d_7` | `d_28` | `d_1941` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `HOBBIES_1_001_CA_1_evaluation` | `CA_1` | `CA` | 0 | 0 | 0 | 0 | 1 |
| `HOBBIES_1_002_CA_1_evaluation` | `CA_1` | `CA` | 0 | 0 | 0 | 0 | 0 |
| `HOBBIES_1_003_CA_1_evaluation` | `CA_1` | `CA` | 0 | 0 | 0 | 0 | 1 |
| `HOBBIES_1_004_CA_1_evaluation` | `CA_1` | `CA` | 0 | 0 | 0 | 0 | 6 |
| `HOBBIES_1_005_CA_1_evaluation` | `CA_1` | `CA` | 0 | 0 | 0 | 0 | 0 |
| `HOBBIES_1_006_CA_1_evaluation` | `CA_1` | `CA` | 0 | 0 | 0 | 0 | 0 |
| `HOBBIES_1_007_CA_1_evaluation` | `CA_1` | `CA` | 0 | 0 | 0 | 0 | 0 |
| `HOBBIES_1_008_CA_1_evaluation` | `CA_1` | `CA` | 12 | 15 | 6 | 0 | 32 |
| `HOBBIES_1_009_CA_1_evaluation` | `CA_1` | `CA` | 2 | 0 | 3 | 0 | 0 |
| `HOBBIES_1_010_CA_1_evaluation` | `CA_1` | `CA` | 0 | 0 | 0 | 0 | 1 |

## Original M5 Variables

These fields come from the M5 data and should be treated as original source variables:

| Group | Variables |
| --- | --- |
| Series identifiers | `id`, `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id` |
| Demand | `d_1` through `d_1941`, later transformed to `y` in a long panel |
| Calendar | `date`, `wm_yr_wk`, `weekday`, `wday`, `month`, `year`, `d` |
| Events | `event_name_1`, `event_type_1`, `event_name_2`, `event_type_2` |
| SNAP flags | `snap_CA`, `snap_TX`, `snap_WI` |
| Price | `sell_price` |

Derived variables from original M5 fields should be marked as derived, not synthetic. Examples include lag features, rolling statistics, day-of-week encodings, event indicators, price changes, revenue approximations, and demand-volume segments.

Derived variables must also record whether they were computed using only information available at a forecast origin. A derived feature can be valid for retrospective analysis but invalid as a forecasting feature if it uses target-period actuals.

## Synthetic Logistics Variables

The following fields are not present in M5 and must be generated later with deterministic logic and explicit labels:

| Synthetic field | Purpose |
| --- | --- |
| `synthetic_lead_time_mean` | Average supplier lead time |
| `synthetic_lead_time_variability` | Lead-time uncertainty |
| `synthetic_initial_on_hand_inventory` | Starting stock level |
| `synthetic_units_on_order` | Open purchase orders |
| `synthetic_backorders` | Initial unmet demand |
| `synthetic_holding_cost` | Cost of carrying inventory |
| `synthetic_stockout_cost` | Cost proxy for unmet demand |
| `synthetic_fixed_order_cost` | Fixed cost per replenishment order |
| `synthetic_purchase_cost` | Unit purchase cost |
| `synthetic_minimum_order_quantity` | Supplier MOQ |
| `synthetic_case_pack_size` | Order multiple |
| `synthetic_supplier_capacity` | Maximum supplier quantity |
| `synthetic_purchasing_budget` | Spend constraint |
| `synthetic_warehouse_capacity` | Storage constraint |

Synthetic fields must not be presented as M5 observations.

If the default simulator uses lost-sales mode, `synthetic_backorders` should be zero or absent for that scenario. Nonzero backorders require an explicit backorder-mode scenario and separate service metrics.

## Prepared Long Panel Contract

The implemented data-preparation phase produces a long panel with one row per selected item-store-date observation. It contains at least:

| Field | Source | Notes |
| --- | --- | --- |
| `unique_id` | Derived from M5 identifiers | Stable item-store series key |
| `ds` | `calendar.date` | Daily timestamp |
| `y` | M5 daily demand columns | Unit demand for a single item-store-day |
| `id` | M5 sales file | Original evaluation identifier |
| `item_id` | M5 sales file | Preserved |
| `dept_id` | M5 sales file | Preserved |
| `cat_id` | M5 sales file | Preserved |
| `store_id` | M5 sales file | Preserved |
| `state_id` | M5 sales file | Preserved |
| `d` | M5 sales/calendar key | Join key to calendar |
| `wm_yr_wk` | Calendar | Join key to sell prices |
| `sell_price` | Prices | Joined by item-store-week |
| `is_price_available` | Derived from prices | True when a matching M5 price row exists |
| `event_*` | Calendar | Known-in-advance calendar features |
| `snap_*` | Calendar | State-level SNAP flags |

Missing sell prices should remain missing until a documented imputation or price scenario is applied. Missing price must not be filled with zero. For inventory or revenue-weighted metrics, records with missing evaluation price need explicit handling, such as exclusion from revenue-weighted metrics or use of a predeclared imputation rule.

The canonical prepared observations use:

- `unique_id = <item_id>__<store_id>`.
- `ds` parsed from `calendar.date`.
- `y` from the selected daily `d_<integer>` demand column.
- `snap` selected from `snap_CA`, `snap_TX`, or `snap_WI` based on `state_id`.
- `is_price_available = true` only when `sell_price` is non-null after the price join.

Generated files:

- `data/processed/<prefix>_observations.parquet`
- `data/processed/<prefix>_series_metadata.parquet`
- `data/processed/<prefix>_data_quality.json`
- `data/processed/<prefix>_manifest.json`

For `configs/demo.yaml`, the prefix is `m5_demo`. For `configs/base.yaml`, the prefix is `m5_base`. For the representative 300-series validation portfolio, `configs/portfolio.yaml` uses the `m5_portfolio` prefix so generated artifacts do not overwrite demo outputs.

Supported complete-series sampling strategies:

- `first`: select the first eligible item-store rows after configured filters.
- `random`: sample eligible item-store rows with the configured seed.
- `stratified`: after configured store, category, and department filters, group eligible series by `store_id`, `cat_id`, and `dept_id`; allocate the requested count as evenly as practical while respecting stratum capacity; redistribute unused allocation; and sample within strata with deterministic seed-derived random states.

The sampling unit is always a complete item-store time series. Dates and individual observations are never sampled. When enough eligible series exist, `stratified` must produce exactly `max_series`; otherwise it fails clearly rather than silently reducing the requested portfolio.

Missing-price metric naming is standardized:

- `missing_price_rate` is a fraction in the range `[0, 1]`.
- `missing_price_percentage` is a percentage-point value in the range `[0, 100]`.
- The same convention applies to by-series and by-store missing-price summaries.

The manifest records raw-file integrity metadata for each input file:

- Relative path, never an absolute user-specific path.
- Byte size.
- SHA-256 checksum.

The preparation pipeline computes raw-file size and checksum before and after preparation and fails if either changes.

Prepared data-quality summaries and manifests include a sampling report with requested, eligible, and selected counts by store, category, department, and full `store_id`/`cat_id`/`dept_id` stratum. This report is descriptive metadata and does not add synthetic logistics variables to the prepared M5 panel.

## Baseline Backtest Artifact Contract

The baseline-evaluation phase treats `data/processed` as read-only source input. It reads prepared observations and writes generated outputs only under `artifacts`; it must not modify raw files or prepared-data artifacts.

For `configs/demo.yaml`, the generated baseline artifacts are:

- `artifacts/forecasts/m5_demo_baseline_backtest.parquet`
- `artifacts/evaluations/m5_demo_baseline_metrics.parquet`
- `artifacts/evaluations/m5_demo_baseline_metrics.json`
- `artifacts/evaluations/m5_demo_backtest_manifest.json`
- `artifacts/evaluations/m5_demo_series_segments.parquet`

Forecast rows contain:

| Field | Meaning |
| --- | --- |
| `unique_id` | Prepared item-store series key |
| `ds` | Forecast target date |
| `cutoff` | Forecast origin date; all model inputs are at or before this date |
| `validation_window` | Rolling-origin window number |
| `horizon_step` | Integer from 1 through 28 |
| `model` | Baseline model name |
| `prediction` | Nonnegative point forecast |
| `y` | Validation-period actual demand |
| `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id` | Original M5 identifiers |
| `sell_price`, `is_price_available` | Retrospective evaluation price fields, never baseline model inputs |
| `demand_volume_segment`, `is_intermittent` | Derived diagnostics computed from training history only |

Metric rows include `aggregation_level` with values such as `overall`, `validation_window`, `horizon_step`, `series`, `store`, `department`, `category`, and `demand_volume_segment`. Ratio metrics store numerator and denominator components so aggregate WAPE and revenue-weighted WAPE are computed from aggregate components, not by averaging lower-level WAPE values.

The backtest manifest records the configuration name, source prepared-artifact paths, source prepared-manifest timestamp, selected series count, validation cutoffs, forecast horizon, rolling step size, final-holdout date range, model names, expected and actual forecast row counts, output paths, random seed, metric definitions, demo-subset warning, final-holdout protection confirmation, and confirmation that no synthetic logistics variables were used. Paths in the manifest are project-relative or file names, never absolute user-specific paths.

## Candidate Backtest Artifact Contract

The candidate-evaluation phase treats `data/processed` as read-only source input. It reads prepared observations and writes generated outputs only under `artifacts`; it must not modify raw files or prepared-data artifacts.

For `configs/demo.yaml`, the generated candidate artifacts are:

- `artifacts/forecasts/m5_demo_candidate_backtest.parquet`
- `artifacts/evaluations/m5_demo_candidate_metrics.parquet`
- `artifacts/evaluations/m5_demo_candidate_metrics.json`
- `artifacts/evaluations/m5_demo_candidate_manifest.json`
- `artifacts/evaluations/m5_demo_model_diagnostics.json`
- `artifacts/evaluations/m5_demo_feature_contract.json`
- `artifacts/evaluations/m5_demo_lightgbm_feature_importance.json`

Candidate forecast rows preserve the baseline fields and add optional diagnostics:

| Field | Meaning |
| --- | --- |
| `raw_prediction` | Raw model point forecast before nonnegative clipping |
| `prediction_was_clipped` | Whether `prediction` was clipped from a negative raw value |
| `forecast_sell_price` | Last non-null pre-cutoff sell price carried forward for LightGBM; null for models that do not use price |
| `price_was_available_at_cutoff` | Whether LightGBM had a valid pre-cutoff price for the series |
| `forecast_sell_price_missing` | Numeric missing indicator for the carried-forward forecast price |
| `days_since_last_known_price` | Days from the last valid pre-cutoff price to the forecast target date |

The candidate comparison contains five models:

- `last_value`
- `seasonal_naive_7`
- `seasonal_naive_28`
- `autoets_7`
- `lightgbm_global`

For the current demo configuration, the expected candidate row count is:

```text
20 series * 2 validation windows * 28 forecast days * 5 models = 5,600 rows
```

The model diagnostics JSON records runtime by model and validation window, fitted-series count, failed-series count, clipped-prediction count, negative raw prediction count, missing-price counts at cutoff, feature count, forecast row count, and failure details.

The feature contract JSON records feature name, feature type, source, static/historical/known-in-advance classification, availability rule, missing-value treatment, leakage risk, and whether the feature is used by AutoETS or LightGBM.

The LightGBM feature-importance artifact contains gain and split importance by validation cutoff. Feature importance is a predictive diagnostic only and must not be interpreted as causal influence.

## Probabilistic Backtest Artifact Contract

The probabilistic-evaluation phase treats `data/processed` and existing candidate artifacts as read-only source inputs. It writes generated interval outputs only under `artifacts`; it must not modify raw files, prepared-data artifacts, baseline artifacts, or candidate artifacts.

For `configs/demo.yaml`, the generated probabilistic artifacts are:

- `artifacts/forecasts/m5_demo_probabilistic_backtest.parquet`
- `artifacts/evaluations/m5_demo_interval_metrics.parquet`
- `artifacts/evaluations/m5_demo_interval_metrics.json`
- `artifacts/evaluations/m5_demo_calibration_summary.parquet`
- `artifacts/evaluations/m5_demo_interval_manifest.json`
- `artifacts/evaluations/m5_demo_interval_diagnostics.json`

The probabilistic forecast artifact keeps one row per candidate forecast row. For the current demo configuration:

```text
20 series * 2 validation windows * 28 forecast days * 5 models = 5,600 rows
```

The artifact preserves candidate point forecast fields and adds:

| Field | Meaning |
| --- | --- |
| `raw_lower_80`, `raw_lower_95` | Unclipped symmetric lower prediction bound before the nonnegative operational floor |
| `lower_80`, `lower_95` | Operational lower prediction bound after clipping to zero |
| `upper_80`, `upper_95` | Upper prediction bound |
| `interval_width_80`, `interval_width_95` | `upper - lower` |
| `calibration_sample_count_80`, `calibration_sample_count_95` | Residual count selected for the row's model, horizon step, and nominal level |
| `calibration_scope_80`, `calibration_scope_95` | `model_horizon_step` or `model_all_horizon_steps` |
| `lower_bound_was_clipped_80`, `lower_bound_was_clipped_95` | Whether the raw lower bound was below zero |

The point-forecast `prediction` column must remain unchanged from the candidate artifact.

The calibration summary contains one row per evaluation cutoff, model, horizon step, and nominal level. It records target date ranges, residual counts, selected residual scope, conformal quantile, fallback usage, calibration cutoffs, fallback hierarchy, and finite-sample quantile rank metadata. The latest calibration target date must be earlier than the first evaluation target date.

Interval metrics use `aggregation_level` values including `overall`, `validation_window`, `horizon_step`, `series`, `store`, `department`, `category`, `demand_volume_segment`, and `intermittent_status`. They report empirical coverage, coverage gap, mean and median interval width, interval score, lower-miss rate, upper-miss rate, and lower-bound clipping rate.

## Variable Classification

| Classification | Examples | Allowed use |
| --- | --- | --- |
| Original M5 | `y`, `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id`, `date`, `event_name_1`, `snap_CA`, `sell_price` | Source data and derived panels |
| Derived origin-safe | shifted lags, shifted rolling means, origin-known price changes, day of week | Forecast model features |
| Derived retrospective | realized revenue weights, final-holdout metric denominators, target-period actual prices | Evaluation after outcomes are known |
| Synthetic logistics | lead times, inventory, costs, supplier capacity, budget, warehouse capacity | Inventory, simulation, optimization scenarios only |

Do not pass derived retrospective fields into forecasting model training or prediction.

## Leakage Controls

- Join calendar by `d`; verify one calendar row per `d`.
- Join sell prices by `store_id`, `item_id`, and `wm_yr_wk`.
- Construct lags and rolling features after sorting by `unique_id` and `ds`.
- Shift rolling windows so the target day is excluded.
- Compute price changes using historical origin-known or known planned price values only.
- Keep target-period realized prices out of forecasting features unless the experiment is explicitly a planned-price scenario declared before validation.
- Build validation windows by forecast origin, not by random row splits.
- Fit scalers, encoders, segment thresholds, and model parameters inside the training window where applicable.
- Use the final holdout only once after validation-based model selection.
- Compute demand-volume and intermittency segments from training history only.
- Record whether each artifact is original, derived origin-safe, derived retrospective, or synthetic.

## Memory and Size Controls

The default implementation should avoid materializing the complete long M5 panel. With 300 default series and 1,941 observed days, the base long panel is about 582,300 item-store-day rows before feature expansion. With 500 series, it is about 970,500 rows.

The implemented preparation pipeline:

- Select stores and item-store series before wide-to-long expansion whenever possible.
- Chunk or filter `sell_prices.csv` to selected stores and items.
- Write processed outputs as parquet under `data/processed`.
- Keep raw CSV files untouched and unduplicated.
- Include row counts and selected-series counts in processed metadata artifacts.

The sales-loading strategy is:

1. Read only the sales header to detect strict, contiguous `d_<integer>` columns.
2. Read only identifier columns to determine eligible series.
3. Apply store, department, and category filters.
4. Select complete item-store series using `first` or seeded `random` sampling.
5. Re-read only selected source rows and required daily columns before reshaping.

This scans the wide sales file but avoids keeping all sales rows in the final in-memory dataset when a 20-series or 300-series subset is configured.

## Inventory Artifact Contract

The inventory phase treats `data/processed`, `artifacts/forecasts`, and `artifacts/evaluations` as read-only source inputs. It writes generated outputs only under `artifacts/inventory`; it must not modify raw files, prepared-data artifacts, forecast artifacts, or evaluation artifacts.

For `configs/demo.yaml`, generated inventory artifacts are:

- `artifacts/inventory/m5_demo_logistics_scenarios.parquet`
- `artifacts/inventory/m5_demo_lead_time_draws.parquet`
- `artifacts/inventory/m5_demo_inventory_replication_metrics.parquet`
- `artifacts/inventory/m5_demo_inventory_summary.parquet`
- `artifacts/inventory/m5_demo_inventory_daily_trace.parquet`
- `artifacts/inventory/m5_demo_replenishment_recommendations.parquet`
- `artifacts/inventory/m5_demo_inventory_comparison.json`
- `artifacts/inventory/m5_demo_inventory_manifest.json`

`m5_demo_logistics_scenarios.parquet` has one row per `unique_id` and validation `cutoff`. It contains original identifiers, synthetic logistics attributes, cutoff-dependent initial inventory state, pre-cutoff trailing demand statistics, deterministic seeds, scenario labels, service mode, review period, and target service level.

`m5_demo_lead_time_draws.parquet` has one row per `unique_id`, `cutoff`, `replication`, and review event. It contains no policy or model columns, because common random numbers are reused across policy/model combinations.

`m5_demo_inventory_replication_metrics.parquet` has one row per `unique_id`, `cutoff`, policy, forecast model, and replication. It contains lost-sales service metrics, inventory levels, order counts, cost components, purchase value, supplier-capacity-constrained units, and final-holdout protection flags.

`m5_demo_inventory_summary.parquet` has one row per `unique_id`, `cutoff`, policy, and forecast model. It contains replication-count metadata and mean, median, standard deviation, p05, and p95 summaries for each replication metric.

`m5_demo_inventory_daily_trace.parquet` stores the representative replication only. It has one row per simulated day, `unique_id`, `cutoff`, policy, and forecast model, including on-hand trajectory, arrivals, demand, fulfilled units, lost units, orders, expected arrivals, inventory position, and daily costs.

`m5_demo_replenishment_recommendations.parquet` stores representative-replication review decisions. It includes review date, policy, forecast model, inventory position, order-up-to level, protection-period diagnostics, unconstrained quantity, MOQ-adjusted quantity, case-pack-adjusted quantity, final quantity, expected arrival date, capacity-constrained units, and rationale. These rows are retrospective validation scenario outputs, not current purchase orders.

`m5_demo_inventory_manifest.json` records source artifacts, final holdout dates, service mode, simulation settings, policy/model combinations, row-count checks, synthetic field definitions, seed strategy, common-random-number confirmation, event order, metric and cost definitions, warnings, output paths, and confirmation that optimization is a separate downstream phase.

## Optimization Artifact Contract

The optimization phase treats `data/raw`, `data/processed`, `artifacts/forecasts`, `artifacts/evaluations`, and `artifacts/inventory` as read-only source inputs. It writes generated outputs only under `artifacts/optimization`.

For `configs/demo.yaml`, generated optimization artifacts are:

- `artifacts/optimization/m5_demo_portfolio_constraints.parquet`
- `artifacts/optimization/m5_demo_optimization_decisions.parquet`
- `artifacts/optimization/m5_demo_optimization_run_summary.parquet`
- `artifacts/optimization/m5_demo_optimized_inventory_replication_metrics.parquet`
- `artifacts/optimization/m5_demo_optimized_inventory_summary.parquet`
- `artifacts/optimization/m5_demo_optimized_inventory_daily_trace.parquet`
- `artifacts/optimization/m5_demo_optimization_comparison.json`
- `artifacts/optimization/m5_demo_optimization_manifest.json`

`m5_demo_portfolio_constraints.parquet` has one row per store, cutoff, replication, review event, and constraint scenario. It records reference purchase value, reference order units, review budget, receiving capacity, warehouse capacity, current total on-hand, current units on order, available storage capacity, effective unit capacity, ratios, and synthetic labels.

`m5_demo_optimization_decisions.parquet` has one row per SKU, cutoff, replication, review event, source policy/model, and constraint scenario. It records target gap, unconstrained order quantity, optimized order quantity, pack count, MOQ, case pack, supplier capacity, purchase cost, allocated purchase value, target shortfall, target excess, urgency multiplier, objective coefficients, allocation ratio, deferred units, reason code, solver status, and final-holdout protection flags.

`m5_demo_optimization_run_summary.parquet` has one row per solver run. It records solver status, objective value, best bound, solve time, SKU count, unconstrained units, optimized units, deferred units, budget utilization, capacity utilization, binding flags, supplier-capacity constrained units, activated order count, exact-match diagnostics, and warnings.

`m5_demo_optimization_manifest.json` records configuration name, OR-Tools version, solver settings, objective definition, integer scaling, source combinations, constraint scenarios, row-count checks, solver-status counts, final-holdout dates, output paths, deterministic seed, common-random-number confirmation, synthetic warnings, and final-holdout protection.

## Final Evaluation Artifact Contract

The final-holdout evaluator writes only under `artifacts/final_evaluation` and `docs/FINAL_HOLDOUT_RESULTS.md`. It must first write `artifacts/final_evaluation/m5_final_preflight_report.json` and `artifacts/final_evaluation/m5_final_run_state.json` without reading or exposing final-holdout demand values. The preflight report records configuration integrity, the locked 300-series checksum, validation artifact hash verification, raw-file byte sizes and SHA-256 checksums, metadata-only date coverage, absent final outputs, and confirmation that the holdout guard blocks target access before authorization.

After authorization, the final evaluator may read final-holdout targets once for retrospective scoring. It writes point forecasts, point metrics, diagnostics, probabilistic forecasts, interval metrics, calibration summary, synthetic inventory outputs, separate point-forecast optimization outputs, validation-to-holdout comparison, manifest, results summary, and the markdown results report. Successful outputs must not be overwritten; run state must reject reruns after completion or after target access.

The final inventory artifacts evaluate the selected unconstrained `probabilistic_forecast_sensitivity / lightgbm_global` policy with 95% interval family and service multiplier `0.50`, plus contextual benchmarks. The final optimization artifacts are a separate constrained portfolio-allocation experiment using `point_forecast / lightgbm_global`; they are not a constrained version of the selected probabilistic inventory policy. Final artifacts must not store absolute user-specific paths and must label synthetic logistics, cost, budget, capacity, and inventory assumptions explicitly.

Current recovery state: the first authorized final-holdout execution accessed targets but failed before writing any final result artifacts. A second explicitly authorized controlled recovery completed and wrote final forecast, interval, inventory, optimization, manifest, summary, and results-document artifacts. The first-attempt run-state and preflight metadata are preserved in attempt-1 archive files; no scientific or decision-making settings changed between attempts.
