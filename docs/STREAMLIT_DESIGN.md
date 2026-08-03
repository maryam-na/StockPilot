# Streamlit Design

## App Principle

The Streamlit app is a decision-support presentation layer over precomputed artifacts. It must not retrain forecasting models, rebuild prepared panels, run rolling validation, calibrate intervals, launch inventory simulations, run sensitivity analysis, call OR-Tools, mutate artifacts, or expose any final-holdout information beyond completed final result artifacts.

## Required Navigation

1. Executive Overview
2. Forecast Explorer
3. Model Evaluation
4. Uncertainty Evaluation
5. Inventory Simulator
6. Service–Cost Trade-off
7. Replenishment Recommendations
8. Constrained Optimization
9. Final Holdout Results
10. Data and Methodology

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

## Page Requirements

### Executive Overview

- Shows concise cards for 300 locked SKU-store series, represented stores, validation windows, primary model, LightGBM holdout WAPE, selected-policy holdout micro fill rate, service-target status, test count, and final-evaluation status.
- Displays the labels `M5 retail data`, `synthetic logistics assumptions`, `final temporal holdout`, and `no post-holdout tuning`.
- Presents completed capability status from artifact existence, not configuration strings.
- Discloses that AutoETS outperformed LightGBM on holdout WAPE and that no reselection occurred.

### Forecast Explorer

- Provides separate modes for validation forecasts and final-holdout forecasts.
- Validation mode excludes final-holdout actuals and reads demo validation forecast artifacts.
- Final-holdout mode reads only completed final forecast artifacts, displays the three locked models, shows actual demand, forecasts, and prediction intervals, and identifies `lightgbm_global` as the model selected before holdout access.

### Model Evaluation

- Presents point forecast validation metrics and diagnostics from precomputed artifacts.
- Keeps WAPE, forecast bias, and revenue-weighted WAPE as ratio metrics with undefined denominators shown as undefined.
- Labels LightGBM feature importance as predictive diagnostics, not causal evidence.

### Uncertainty Evaluation

- Separates prediction-interval evaluation from point-model evaluation.
- Shows 80% and 95% empirical coverage, coverage gaps, interval width, interval score, horizon diagnostics, and demand-segment diagnostics.
- States that intervals are prediction intervals for demand outcomes, not confidence intervals or service-level guarantees.

### Inventory Simulator

- Shows representative synthetic lost-sales inventory traces and replication distributions for validation-period simulations.
- Labels lead times, costs, inventory state, MOQ, case pack, and supplier capacity as synthetic.
- Does not claim final-holdout service results on the validation simulator page.

### Service–Cost Trade-off

- Shows validation micro fill rate versus total operating cost from `artifacts/inventory/m5_portfolio_policy_sensitivity.parquet`.
- Shows Pareto-efficient validation sensitivity combinations, target-attainment summaries, macro versus micro fill-rate differences, and marginal operating cost per additional fill-rate percentage point.
- Displays the selected validation operating point and the final-holdout selected-policy result separately. Validation and holdout costs must not be plotted as directly comparable unless the aggregation scope is identical.
- Warns that service multipliers do not have conformal coverage guarantees.

### Replenishment Recommendations

- Presents validation scenario recommendation rows only.
- Makes clear that recommendations are retrospective synthetic scenario outputs, not current purchase orders or supplier commitments.

### Constrained Optimization

- Presents precomputed OR-Tools CP-SAT allocation artifacts only.
- Shows solver status, budget and capacity utilization, allocation rates, deferred units, reason codes, and constrained service-cost outcomes.
- States that final optimization is a separate `point_forecast / lightgbm_global` allocation experiment, not a constrained version of the selected probabilistic sensitivity policy.

### Final Holdout Results

- Shows training end date, holdout range, locked model and policy choices, validation-versus-holdout metrics, point-model comparison, interval evaluation, inventory-policy comparison, optimization scenario comparison, selection-regret notes, and recovery execution disclosure.
- Explicitly states that AutoETS outperforming LightGBM on holdout WAPE did not cause post-holdout reselection.
- Discloses the first authorized final execution failed after target access without usable exposed results, and one controlled recovery completed successfully.

### Data and Methodology

- Explains raw M5 inputs, original versus derived versus synthetic variables, rolling-origin validation, leakage controls, and final-holdout guardrails.
- Shows raw-file integrity metadata from final artifacts without absolute user-specific paths.

## Artifact Loading Rules

- Page code imports artifact loaders and plotting utilities only.
- Missing artifacts produce status messages, not hidden recomputation.
- Streamlit cache may cache file reads, but cached reads must not mutate files.
- Raw M5 files are never loaded by the app.
- No page exposes a final-evaluation rerun command.

## Acceptance Criteria

- All ten pages are registered in `src/stockpilot/ui/app.py`.
- Pages load from existing artifacts without fitting models, calibrating intervals, simulating inventory, or solving optimization models.
- Synthetic scenario warnings are visible on inventory, service-cost, optimization, final holdout, and methodology pages.
- Final results match `artifacts/final_evaluation` and validation sensitivity results match `artifacts/inventory/m5_portfolio_policy_sensitivity.parquet`.
- Metric labels distinguish validation, final holdout, synthetic inventory, and optimization proxy results.
