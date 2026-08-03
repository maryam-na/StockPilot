# Implementation Plan

## Guiding Principles

- Keep raw M5 files immutable under `data/raw`.
- Use relative paths in project code.
- Write derived data to `data/processed`.
- Write model and evaluation outputs to `artifacts`.
- Keep local experiments bounded to about 300 item-store series by default and about 500 maximum.
- Prefer deterministic, testable code over excessive complexity.
- Build in gates: forecasting foundation first, then uncertainty, then inventory simulation, then Streamlit over artifacts, then OR-Tools optimization only after forecasting and simulation artifacts exist.
- Do not make unsupported business-impact claims; report estimated scenario outcomes and validation metrics only.

## Proposed Repository Structure

The repository now contains implementation code under `src/stockpilot`, tests under `tests`, generated prepared data under `data/processed`, and generated evaluation artifacts under `artifacts`. The high-level structure remains:

```text
StockPilot/
  AGENTS.md
  README.md
  docs/
    PROJECT_SPEC.md
    IMPLEMENTATION_PLAN.md
    DATA_CONTRACT.md
    METHODOLOGY.md
    UNCERTAINTY_METHOD.md
    INVENTORY_DESIGN.md
    OPTIMIZATION_METHOD.md
    OPTIMIZATION_MODEL_CARD.md
    STREAMLIT_DESIGN.md
  data/
    raw/
      calendar.csv
      sell_prices.csv
      sales_train_evaluation.csv
    processed/
      panel_subset.parquet
      feature_panel.parquet
      validation_windows.parquet
  artifacts/
    forecasts/
    evaluations/
    intervals/
    inventory/
    optimization/
    app/
  src/
    stockpilot/
      __init__.py
      config.py
      data/
        load_raw.py
        select_subset.py
        build_panel.py
        features.py
      forecasting/
        baselines.py
        statistical.py
        mlforecast_model.py
        covariates.py
      evaluation/
        metrics.py
        segments.py
        reports.py
      uncertainty/
        conformal.py
        calibration.py
        metrics.py
        validation.py
        artifacts.py
      inventory/
        synthetic_logistics.py
        policies.py
        simulator.py
      optimization/
        replenishment_optimizer.py
      app/
        artifact_loader.py
  tests/
    fixtures/
    test_data_contract.py
    test_features_no_leakage.py
    test_metrics.py
    test_validation_windows.py
```

## Data Flow

1. Read raw M5 inputs from `data/raw` without modifying them.
2. Select one or two stores and a deterministic item-store subset.
3. Convert `sales_train_evaluation.csv` from wide daily columns to a long daily demand panel.
4. Join `calendar.csv` on the M5 day key `d`.
5. Join `sell_prices.csv` through `store_id`, `item_id`, and `wm_yr_wk`.
6. Preserve original identifiers: `item_id`, `dept_id`, `cat_id`, `store_id`, and `state_id`.
7. Add price-availability flags and keep missing prices explicit; do not fill missing sell price with zero.
8. Write derived panel outputs to `data/processed`.
9. Run leakage-safe baseline backtests from prepared observations and write forecasts plus metrics to `artifacts`.
10. Add leakage-safe time-series features and known-in-advance calendar features for statistical and machine-learning candidate models.
11. Run conformal prediction-interval calibration from candidate forecast artifacts.
12. Inventory simulation consumes forecast and interval artifacts to generate synthetic logistics scenarios, lost-sales simulation metrics, and replenishment recommendations.
13. Constrained optimization consumes forecast, inventory, lead-time, logistics, and policy-analysis artifacts; it does not rerun forecasting or solve inside Streamlit.

## Phase 0: Documentation and Inspection

Status: complete for the current task.

Deliverables:

- `AGENTS.md`
- `README.md`
- `docs/PROJECT_SPEC.md`
- `docs/IMPLEMENTATION_PLAN.md`
- `docs/DATA_CONTRACT.md`
- `docs/METHODOLOGY.md`
- `docs/UNCERTAINTY_METHOD.md`
- `docs/INVENTORY_DESIGN.md`
- `docs/STREAMLIT_DESIGN.md`

No processed data, model training, simulator logic, optimizer logic, or Streamlit pages are created in this phase.

## Phase 1: Project Scaffolding

Planned deliverables:

- `pyproject.toml` configured for Python 3.12 and `uv`.
- `src/stockpilot` package.
- pytest, ruff, and mypy configuration.
- Central path and experiment configuration.
- Small deterministic fixtures for tests.

Controls:

- Raw paths are read-only by convention.
- Tests should use synthetic fixtures rather than raw data.
- No automatic data download commands.

## Phase 2: Data Preparation

Status: implemented for validation, configurable series sampling, wide-to-long reshaping, calendar and price joins, quality summaries, manifests, CLI execution, and tests.

Planned deliverables:

- Raw file existence and schema validation.
- Deterministic series-subset selection.
- Wide-to-long transformation for selected series only.
- Calendar and price joins.
- Descriptive data-quality summaries; demand-volume segment assignment is computed later inside each validation cutoff.
- Parquet outputs under `data/processed`.

Controls:

- Do not load full sales or price tables unnecessarily.
- Filter early by store and item subset.
- Use pyarrow or chunked pandas reads for large CSV inputs where helpful, especially `sell_prices.csv`.
- Keep the default long panel near `300 * 1941` rows and the local-experiment maximum near `500 * 1941` rows before feature expansion.
- Apply column projection and row filtering before wide-to-long expansion whenever possible.
- Preserve missing sell prices and create an availability indicator; do not interpret missing price as zero price.
- Keep every synthetic logistics field out of the original M5 panel until the inventory phase.

CLI commands:

```bash
uv run python -m stockpilot.pipelines.prepare_data --config configs/demo.yaml
uv run python -m stockpilot.pipelines.prepare_data --config configs/base.yaml
uv run python -m stockpilot.pipelines.prepare_data --config configs/portfolio.yaml
```

Makefile shortcuts:

```bash
make prepare-demo
make prepare-base
make prepare-portfolio
```

The demo command is safe for routine validation. The base command is larger and should not run automatically as part of normal validation. The portfolio command creates the 300-series pre-holdout validation sample with `m5_portfolio` output prefixes.

Fatal checks include missing files, missing required columns, malformed or non-contiguous `d_<integer>` columns, duplicate calendar `d`, duplicate price keys, duplicate item-store series, invalid SNAP state IDs, negative demand, invalid dates, negative prices, empty selected datasets, inconsistent series metadata, duplicate `unique_id` and `ds`, missing calendar matches, and output row-count mismatch.

Warnings include preserved missing prices and descriptive intermittent-demand classification.

Missing-price metric names follow this convention:

- `missing_price_rate`: fraction between 0 and 1.
- `missing_price_percentage`: percentage-point value between 0 and 100.

The CLI and Streamlit overview format rates as human-readable percentages, such as `14.34%`.

Raw-file integrity controls:

- Compute byte size and SHA-256 checksum for each raw input.
- Store only relative raw paths in manifests.
- Recompute raw-file size and checksum before writing outputs.
- Abort if raw-file integrity changes during the run.

Portfolio sampling controls:

- `configs/portfolio.yaml` uses `store_ids = CA_1, TX_1, WI_1`, `max_series = 300`, `sampling_strategy = stratified`, and `output_filename_prefix = m5_portfolio`.
- `stratified` sampling operates on complete item-store series after explicit filters.
- Eligible series are grouped by `store_id`, `cat_id`, and `dept_id`.
- Allocation is approximately even across stores and strata, respects stratum capacity, redistributes unused allocation, and fails clearly when the requested count cannot be satisfied.
- The sampling report records requested, available, and selected counts by stratum.

Local command controls:

- Use `UV_CACHE_DIR=.uv-cache` for portfolio validation commands.
- `.uv-cache/` is ignored by version control.
- Commands must not require read or write access to a user-specific global cache.

The Streamlit overview derives status from artifact existence and distinguishes `raw_data_available`, `data_prepared`, `forecasting_artifacts_available`, `prediction_intervals_available`, `inventory_simulation_complete`, `service_cost_analysis_complete`, `constrained_optimization_complete`, and `final_evaluation_complete`.

## Phase 3: Forecasting Baselines and Evaluation

Status: implemented for last-value and seasonal-naive baselines, rolling-origin validation, metrics, artifacts, CLI execution, and limited Streamlit artifact displays.

Implemented deliverables:

- Last-value baseline.
- Seasonal-naive period 7 baseline.
- Seasonal-naive period 28 baseline.
- Rolling-origin validation runner.
- Baseline forecast artifacts.
- MAE, RMSE, WAPE, forecast bias, and revenue-weighted WAPE.
- Metrics by validation window, horizon step, series, store, department, category, and demand-volume segment.
- Training-only demand-volume and intermittent-demand diagnostics.
- Backtest manifest with final-holdout protection and no-synthetic-logistics confirmation.
- Streamlit Executive Overview, Model Evaluation, and Forecast Explorer pages that load precomputed artifacts.

Controls:

- No random train/test split.
- Each validation forecast may use only data available at that forecast origin.
- Store forecasts with origin, horizon step, target date, model name, and identifiers.
- Forecast dates must begin after the cutoff and must not enter the final holdout.
- Seasonal-naive forecasts repeat only the latest pre-origin 7-day or 28-day pattern; validation actuals are never consumed recursively.
- Future realized sell prices are retained only for retrospective revenue-weighted evaluation and grouping, not as model inputs.
- WAPE, bias, and revenue-weighted WAPE are undefined when denominators are zero; do not replace them with zero.
- Aggregate ratio metrics must be calculated from aggregate numerators and denominators, not by averaging per-series ratios.
- Streamlit pages load precomputed artifacts and do not run training or backtesting on page rerun.

CLI commands:

```bash
uv run python -m stockpilot.pipelines.run_baseline_backtest --config configs/demo.yaml
```

Makefile shortcut:

```bash
make backtest-demo
```

Generated demo artifacts:

- `artifacts/forecasts/m5_demo_baseline_backtest.parquet`
- `artifacts/evaluations/m5_demo_baseline_metrics.parquet`
- `artifacts/evaluations/m5_demo_baseline_metrics.json`
- `artifacts/evaluations/m5_demo_backtest_manifest.json`
- `artifacts/evaluations/m5_demo_series_segments.parquet`

Demo row-count acceptance check:

```text
selected series * validation windows * horizon * baseline models
20 * 2 * 28 * 3 = 3,360 forecast rows
```

## Phase 4: Statistical and Machine-Learning Models

Status: implemented for AutoETS, global LightGBM, leakage-safe covariates, candidate-model comparison artifacts, diagnostics, feature contract, tests, and limited Streamlit artifact displays.

Implemented deliverables:

- AutoETS using StatsForecast.
- Global LightGBM using MLForecast.
- Shared rolling-origin validation interface.
- Model configuration and package versions recorded in artifacts.
- Candidate metrics and diagnostics artifacts.
- LightGBM feature-importance artifact.
- Machine-readable feature contract.

Controls:

- No hyperparameter tuning is implemented yet; fixed LightGBM parameters are documented and recorded.
- Lag and rolling features shifted so the target date is never included.
- For recursive forecasts, horizon-step features that depend on prior demand must use observed pre-origin demand or earlier predictions from the same forecast path.
- Calendar, event, and SNAP fields are treated as known-in-advance under the documented M5 scenario.
- Price features use the carried-forward scenario and are available only from observations at or before the forecast origin.
- Actual validation-period sell prices are retained only for revenue-weighted evaluation.
- Negative point forecasts are clipped to nonnegative operational demand forecasts while preserving raw predictions.
- AutoETS failures are recorded by series/cutoff and fail the pipeline by default.
- Candidate Streamlit pages load precomputed artifacts and do not train models.

CLI command:

```bash
uv run python -m stockpilot.pipelines.run_candidate_backtest --config configs/demo.yaml
```

Makefile shortcut:

```bash
make candidate-backtest-demo
```

Generated demo artifacts:

- `artifacts/forecasts/m5_demo_candidate_backtest.parquet`
- `artifacts/evaluations/m5_demo_candidate_metrics.parquet`
- `artifacts/evaluations/m5_demo_candidate_metrics.json`
- `artifacts/evaluations/m5_demo_candidate_manifest.json`
- `artifacts/evaluations/m5_demo_model_diagnostics.json`
- `artifacts/evaluations/m5_demo_feature_contract.json`
- `artifacts/evaluations/m5_demo_lightgbm_feature_importance.json`

Demo row-count acceptance check:

```text
selected series * validation windows * horizon * candidate models
20 * 2 * 28 * 5 = 5,600 forecast rows
```

Portfolio row-count acceptance check:

```text
selected series * validation windows * horizon * candidate models
300 * 4 * 28 * 5 = 168,000 forecast rows
```

## Phase 5: Evaluation and Uncertainty

Status: implemented for historical residual calibration, symmetric split-conformal prediction intervals, interval metrics, probabilistic artifacts, CLI execution, tests, and limited Streamlit artifact displays.

Implemented deliverables:

- Prediction-interval calibration and interval diagnostics.
- Historical residual calibration using additional rolling-origin forecasts.
- Symmetric split-conformal interval construction.
- 80% and 95% prediction intervals.
- Empirical coverage, coverage gap, width, interval score, miss-rate, and clipping summaries.
- Calibration summary and interval manifest artifacts.

Controls:

- The final holdout is excluded from validation calibration, interval evaluation, model selection, and tuning; after the approved final run, it is used only for retrospective locked evaluation.
- Do not fabricate performance or business impact claims.
- Predeclare the primary model-selection metric and tie-breakers before final holdout evaluation.
- Reuse baseline metric conventions: mark WAPE, bias, and revenue-weighted WAPE as undefined for groups with zero denominators and store numerators plus denominators in metric artifacts.
- Label 80% and 95% intervals as prediction intervals, not confidence intervals.
- Report intermittent-demand diagnostics and interval coverage by low-volume segment.
- Use only calibration target dates ending before the evaluation cutoff.
- Calibrate residuals by model and horizon step; fall back only to all horizon steps for the same model when the horizon-specific pool is too small.

CLI command:

```bash
uv run python -m stockpilot.pipelines.run_probabilistic_backtest --config configs/demo.yaml
```

Makefile shortcut:

```bash
make probabilistic-backtest-demo
```

Generated demo artifacts:

- `artifacts/forecasts/m5_demo_probabilistic_backtest.parquet`
- `artifacts/evaluations/m5_demo_interval_metrics.parquet`
- `artifacts/evaluations/m5_demo_interval_metrics.json`
- `artifacts/evaluations/m5_demo_calibration_summary.parquet`
- `artifacts/evaluations/m5_demo_interval_manifest.json`
- `artifacts/evaluations/m5_demo_interval_diagnostics.json`

Demo row-count acceptance check:

```text
selected series * validation windows * horizon * candidate models
20 * 2 * 28 * 5 = 5,600 forecast rows
```

Portfolio row-count acceptance check:

```text
selected series * validation windows * horizon * candidate models
300 * 4 * 28 * 5 = 168,000 probabilistic forecast rows
```

## Phase 6: Inventory Simulation

Status: implemented for deterministic synthetic logistics scenarios, lost-sales simulation, replenishment policy comparison, inventory artifacts, CLI execution, tests, and Streamlit artifact displays.

Implemented deliverables:

- Deterministic synthetic logistics generation by series and validation cutoff.
- Common stochastic supplier lead-time paths by series, cutoff, replication, and review event.
- Historical-average replenishment benchmark using pre-cutoff demand only.
- Point-forecast replenishment policies for all five candidate models.
- Probabilistic-forecast policies for all five candidate models using the configured 95% upper prediction interval bounds.
- Daily lost-sales simulator with the documented event order.
- Replication metrics, summary metrics, representative daily traces, recommendation rows, comparison JSON, and manifest outputs.
- Inventory Simulator and Replenishment Recommendations Streamlit pages over precomputed artifacts.

Controls:

- Synthetic fields must be named and documented as synthetic.
- Random seeds must be deterministic.
- Forecast artifacts should be loaded from `artifacts`, not recomputed inside simulator runs.
- Default to a lost-sales service mode; backorder mode is not implemented.
- Initial inventory, lead times, costs, and constraints must be generated from training-period information and deterministic synthetic rules, never from future holdout outcomes.
- Lead-time demand must sum daily forecasts over the lead-time and review protection period.
- Validation-period actual demand is fixed across replications; stochasticity comes from supplier lead times only.
- Purchase value is reported separately from the primary operating-cost metric.
- The probabilistic policy's summed marginal upper bounds are labeled as a conservative approximation, not a calibrated joint lead-time-demand quantile.
- No OR-Tools, cross-SKU budgets, warehouse allocation, returns, or final-holdout evaluation is included in this phase.

CLI command:

```bash
uv run python -m stockpilot.pipelines.run_inventory_simulation --config configs/demo.yaml
```

Makefile shortcut:

```bash
make inventory-simulation-demo
```

Generated demo artifacts:

- `artifacts/inventory/m5_demo_logistics_scenarios.parquet`
- `artifacts/inventory/m5_demo_lead_time_draws.parquet`
- `artifacts/inventory/m5_demo_inventory_replication_metrics.parquet`
- `artifacts/inventory/m5_demo_inventory_summary.parquet`
- `artifacts/inventory/m5_demo_inventory_daily_trace.parquet`
- `artifacts/inventory/m5_demo_replenishment_recommendations.parquet`
- `artifacts/inventory/m5_demo_inventory_comparison.json`
- `artifacts/inventory/m5_demo_inventory_manifest.json`

Demo row-count acceptance checks:

```text
replication metrics: 20 series * 2 cutoffs * 11 policy/model combinations * 50 replications = 22,000 rows
summary: 20 series * 2 cutoffs * 11 policy/model combinations = 440 rows
representative daily trace: 20 series * 2 cutoffs * 11 policy/model combinations * 28 days = 12,320 rows
recommendations: 20 series * 2 cutoffs * 11 policy/model combinations * 4 review events = 1,760 rows
```

Portfolio row-count acceptance checks:

```text
replication metrics: 300 series * 4 cutoffs * 11 policy/model combinations * 20 replications = 264,000 rows
summary: 300 series * 4 cutoffs * 11 policy/model combinations = 13,200 rows
representative daily trace: 300 series * 4 cutoffs * 11 policy/model combinations * 28 days = 369,600 rows
recommendations: selected series * cutoffs * policy/model combinations * actual review-date count
```

## Phase 7: Constrained Optimization

Status: implemented for deterministic OR-Tools CP-SAT portfolio replenishment optimization, optimized lost-sales simulation, artifact writing, CLI execution, tests, and Streamlit artifact display.

Implemented deliverables:

- Integer replenishment optimizer using Google OR-Tools CP-SAT.
- One shared solver model per store, validation cutoff, replication, review date, source policy/model, and constraint scenario.
- Shared synthetic purchasing-budget and effective unit-capacity constraints.
- SKU-level supplier-capacity, minimum-order-quantity, and case-pack constraints.
- Forecast-derived target-gap, target-shortfall, target-excess, fixed-order, optional purchase-value, and urgency objective terms.
- Optimized inventory simulation using the same validation demand paths, lead-time paths, logistics scenarios, random seed, and event order as the unconstrained simulator.
- Constrained-versus-unconstrained comparison JSON and Pareto classifications.
- Optimization outputs under `artifacts/optimization`.

Controls:

- Optimizer inputs must come from precomputed forecast and inventory artifacts.
- Validate feasibility and clearly report infeasible, invalid, or unknown solver statuses.
- Use OR-Tools only after forecasting, inventory simulation, and policy-analysis artifacts exist.
- Predeclare the objective function and constraint definitions in config and docs.
- Use one search worker, the configured random seed, a finite time limit, and integer-scaled objective coefficients.
- Preserve unscaled diagnostic coefficients in decision artifacts.
- Record OR-Tools version and solver settings in the manifest.
- Do not use actual validation demand in optimizer input construction; realized demand is used only after decisions are made for retrospective simulation.
- Keep the final holdout untouched.
- Treat budgets and capacities as synthetic scenario constraints.
- Treat optimization outputs as synthetic scenario recommendations, not measured business impact.

CLI command:

```bash
uv run python -m stockpilot.pipelines.run_replenishment_optimization --config configs/demo.yaml
```

Makefile shortcut:

```bash
make optimization-demo
```

Generated demo artifacts:

- `artifacts/optimization/m5_demo_portfolio_constraints.parquet`
- `artifacts/optimization/m5_demo_optimization_decisions.parquet`
- `artifacts/optimization/m5_demo_optimization_run_summary.parquet`
- `artifacts/optimization/m5_demo_optimized_inventory_replication_metrics.parquet`
- `artifacts/optimization/m5_demo_optimized_inventory_summary.parquet`
- `artifacts/optimization/m5_demo_optimized_inventory_daily_trace.parquet`
- `artifacts/optimization/m5_demo_optimization_comparison.json`
- `artifacts/optimization/m5_demo_optimization_manifest.json`

Demo row-count acceptance checks:

```text
portfolio constraints: 1 store * 2 cutoffs * 50 replications * 4 review events * 3 scenarios = 1,200 rows
optimization decisions: 20 series * 2 cutoffs * 3 source combinations * 50 replications * 4 review events * 3 scenarios = 72,000 rows
solver runs: 1 store * 2 cutoffs * 3 source combinations * 50 replications * 4 review events * 3 scenarios = 3,600 rows
optimized replication metrics: 20 series * 2 cutoffs * 3 source combinations * 50 replications * 3 scenarios = 18,000 rows
optimized summary: 20 series * 2 cutoffs * 3 source combinations * 3 scenarios = 360 rows
representative optimized trace: 20 series * 2 cutoffs * 3 source combinations * 3 scenarios * 28 days = 10,080 rows
```

Portfolio row-count acceptance checks:

```text
optimization decisions: 300 series * 4 cutoffs * 3 source combinations * 20 replications * 4 review events * 3 scenarios = 864,000 rows
solver runs: 3 stores * 4 cutoffs * 3 source combinations * 20 replications * 4 review events * 3 scenarios = 8,640 rows
optimized replication metrics: 300 series * 4 cutoffs * 3 source combinations * 20 replications * 3 scenarios = 216,000 rows
optimized summary: 300 series * 4 cutoffs * 3 source combinations * 3 scenarios = 10,800 rows
representative optimized trace: 300 series * 4 cutoffs * 3 source combinations * 3 scenarios * 28 days = 302,400 rows
```

All row-count expectations should be derived from the configured dimensions and actual artifact contents, including the review-date count, rather than hard-coded only as fixed constants.

## Phase 8: Streamlit Application

Status: implemented for Executive Overview, Model Evaluation, Forecast Explorer, Inventory Simulator, Replenishment Recommendations, and Constrained Optimization over precomputed artifacts.

Planned future deliverables:

- Data and Methodology page.
- Plotly visualizations.
- App artifact loader.

Controls:

- App loads precomputed artifacts.
- App must not retrain models on every rerun.
- Any missing artifact should produce a clear user-facing status message.
- App pages should depend on artifact schemas and lightweight loaders, not training modules.
- Heavy transforms, model fitting, simulation batches, and optimization solves should run outside page reruns unless a later task explicitly designs controlled interactive scenarios.

## Testing Plan

- Use small deterministic synthetic fixtures.
- Test schema validation against compact examples.
- Test date and `d` key alignment.
- Test leakage-safe lag and rolling feature generation.
- Test validation window boundaries.
- Test metrics on known arrays.
- Test zero-denominator metric handling.
- Test intermittent-demand fallbacks.
- Test prediction interval labeling and empirical coverage calculations on fixtures.
- Test lost-sales accounting, common random lead-time paths, lead-time demand summation, MOQ/case-pack rounding, artifact contracts, and deterministic reruns.
- Later, test backorder accounting only if a backorder scenario is implemented.
- Test optimization infeasibility cases, solver determinism, shared constraints, common random numbers, artifact schemas, and expected demo dimensions.

## Acceptance Criteria

Forecasting foundation:

- Raw files are never modified.
- The selected panel preserves original M5 identifiers and has bounded row counts.
- Rolling-origin windows match the documented 28-day horizon, four validation windows, and final holdout.
- Baseline validation forecasts are generated only after each cutoff and do not enter the final holdout.
- Baseline artifacts include expected and actual forecast row counts.
- Metrics are computed from precomputed forecast artifacts with undefined zero-denominator ratios.
- Feature tests prove lags and rolling windows exclude target-day demand once feature engineering begins.
- Price-feature artifacts record the origin-safe price scenario once feature engineering begins.

Evaluation and uncertainty:

- Metrics artifacts include model, origin, horizon, identifiers, numerator, denominator, and undefined-metric flags.
- Model selection uses only validation windows and a predeclared primary metric.
- Final holdout is reported once and not used for tuning.
- Prediction interval artifacts include nominal level, lower bound, upper bound, calibration method, and empirical coverage.

Inventory, optimization, and app:

- Synthetic logistics variables are labeled and separated from original M5 variables.
- Simulator runs declare lost-sales mode and do not mix lost sales with backorders.
- Inventory artifacts contain expected row counts, common-random-number confirmation, event order, seed strategy, metric definitions, and final-holdout protection.
- Replenishment recommendations expose unconstrained, MOQ-adjusted, case-pack-adjusted, final, and capacity-constrained quantities.
- Optimization runs declare objective, constraints, scenario version, solver settings, OR-Tools version, infeasibility status, expected row counts, and final-holdout protection.
- Streamlit pages load precomputed artifacts and do not retrain models or rebuild large panels during reruns.
