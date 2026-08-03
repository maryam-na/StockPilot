# Interview Notes

## 30-Second Explanation

StockPilot is a portfolio-scale retail forecasting and inventory decision-support project. It uses the public M5 dataset to forecast demand for 300 locked SKU-store series, adds prediction intervals, simulates synthetic lost-sales replenishment policies, analyzes service-cost trade-offs, and runs a separate constrained allocation experiment. The final holdout was kept locked until the end, and the results honestly show selection regret: AutoETS beat the selected LightGBM model on WAPE, and the selected inventory policy missed the 95% holdout micro-fill target.

## 90-Second Explanation

The project demonstrates an applied-science workflow for retail planning. I prepared a leakage-safe daily item-store panel from immutable M5 inputs, then evaluated seasonal-naive baselines, AutoETS, and global LightGBM with rolling-origin validation. I added split-conformal 80% and 95% prediction intervals, translated forecasts into synthetic inventory policies, analyzed service-cost sensitivity, and built an OR-Tools CP-SAT allocation experiment under synthetic budget and capacity constraints.

The final evaluation was locked before holdout access. `lightgbm_global` was selected from validation as the primary model, with `seasonal_naive_7` as the benchmark and `autoets_7` as fallback. On holdout, AutoETS had better WAPE than LightGBM, but I did not reselect. The selected inventory policy had 95.36% validation micro fill and 92.64% holdout micro fill, missing the 95% service target. That is intentional scientific hygiene: the holdout is for assessment, not tuning.

## 3-Minute Technical Explanation

StockPilot starts with three immutable M5 files: calendar, sell prices, and sales. The preparation pipeline selects complete item-store series, joins calendar and price information, preserves missing prices, computes raw-file checksums, and writes generated data to `data/processed`. Forecasting uses a 28-day horizon and rolling-origin validation. Demand lags and rolling windows are shifted; demand-volume and intermittent-demand segments are computed from pre-origin history; target-period realized prices are excluded from LightGBM features under a carried-forward price scenario.

The model set includes seasonal naive baselines, AutoETS from StatsForecast, and a global LightGBM Poisson model through MLForecast. Prediction intervals are symmetric split-conformal intervals based on historical out-of-sample residuals grouped by model and horizon step. Intervals are evaluated through empirical coverage, coverage gap, width, and interval score.

Inventory uses synthetic logistics because M5 does not include inventory positions, supplier lead times, costs, budgets, or capacities. The simulator is lost-sales only, uses common random lead-time paths, and compares historical-average, point-forecast, probabilistic, and sensitivity policies. The selected policy was a validation sensitivity setting: `probabilistic_forecast_sensitivity / lightgbm_global`, 95% interval family, service multiplier `0.50`. The multiplier is not conformal coverage; it is an operational interpolation between point forecast and upper-interval protection demand.

Optimization is separate from the selected inventory policy. It uses OR-Tools CP-SAT to allocate `point_forecast / lightgbm_global` quantities under synthetic budget and capacity scenarios. The final holdout was evaluated once after choices were locked. A first authorized execution failed after target access before usable results were written, then one authorized recovery completed with no scientific setting changes.

## Architecture Walkthrough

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

## Forecasting Methodology

- Horizon: 28 days.
- Validation: four rolling-origin windows for the portfolio workflow.
- Models: `seasonal_naive_7`, `seasonal_naive_28`, `autoets_7`, `lightgbm_global`, plus last-value in validation.
- Selection: validation-only weighted scoring selected `lightgbm_global`.
- Metrics: MAE, RMSE, WAPE, forecast bias, revenue-weighted WAPE.

## Leakage Prevention

- No random train/test split.
- Lag and rolling demand features use only shifted history.
- Segment thresholds and intermittent labels are computed from training history only.
- Future realized sell prices are not used as model inputs.
- Final-holdout targets are blocked before preflight and used only for retrospective scoring after authorization.
- Inventory and optimization decisions use forecasts and synthetic state before realized demand is used for evaluation.

## Uncertainty Method

Intervals are 80% and 95% prediction intervals for demand outcomes. Calibration uses historical residuals whose target dates precede the evaluated window. The intervals are not confidence intervals, causal uncertainty estimates, or service-level guarantees.

## Inventory-Policy Logic

The simulator uses a lost-sales model. Fill rate is fulfilled demand divided by total demand. Cycle service level is the share of completed review cycles with no stockout event. The selected sensitivity policy interpolates between point-forecast protection demand and upper-interval protection demand with service multiplier `0.50`.

## Optimization Formulation

The optimizer solves one CP-SAT model per store, cutoff, replication, review date, source policy/model, and constraint scenario. Decision variables allocate case-pack quantities under synthetic purchase-budget and unit-capacity constraints. The objective minimizes forecast-derived target shortfall, target excess, fixed ordering cost, and optional purchase value. It is not realized lost-sales optimization.

## Validation-to-Holdout Findings

- `autoets_7` holdout WAPE: 82.11%.
- `lightgbm_global` holdout WAPE: 83.06%.
- Selected-policy validation micro fill: 95.36%.
- Selected-policy holdout micro fill: 92.64%.
- The 95% holdout service target was missed.

## What Did Not Generalize

Validation selected LightGBM as the primary model, but AutoETS had better final-holdout WAPE. The validation-selected inventory policy cleared the validation micro-fill threshold but missed it on holdout. These outcomes are reported as selection regret and service shortfall, not hidden by post-holdout tuning.

## Limitations

- Logistics, inventory positions, costs, budgets, capacities, MOQ, case pack, and lead times are synthetic.
- M5 is public retail data, not live merchant operations.
- The final holdout is one temporal period over a locked 300-series sample.
- Service multipliers do not provide conformal service coverage.
- Optimization uses a forecast-derived proxy objective.
- No production deployment or measured savings are claimed.

## Likely Interview Questions

### Why did you keep LightGBM as the selected model when AutoETS performed better on the holdout?

Because LightGBM was selected before holdout access using the locked validation scoring procedure. The holdout is an assessment set, not a new model-selection set. Switching to AutoETS after seeing holdout WAPE would contaminate the final evaluation and overstate future performance. The correct response is to report selection regret, explain the validation-to-holdout discrepancy, and use it to design a future pre-registered selection rule.

### Why did the 95% inventory service target fail on holdout?

The selected policy met the validation micro-fill threshold, but holdout demand and error patterns differed enough that service degraded to 92.64%. Causes can include temporal distribution shift, imperfect demand forecasts, interval undercoverage for the selected model, sparse or intermittent demand effects, and policy calibration that optimizes validation trade-offs but does not guarantee service coverage. The service multiplier is an operational interpolation, not a conformal guarantee, so hitting 95% in validation does not mathematically ensure 95% holdout micro fill.

### Why use M5 if the inventory variables are synthetic?

M5 provides a realistic multi-series retail demand and price structure, but it does not include supplier and inventory operations. Synthetic logistics make it possible to demonstrate the decision workflow while labeling the assumptions honestly.

### Why use WAPE instead of MAPE?

Many M5 series have zero-demand days. MAPE can be undefined or unstable when actual demand is zero. WAPE aggregates absolute error over positive demand denominators and is more appropriate for sparse retail demand.

### Is the optimizer optimizing true cost?

No. It optimizes a forecast-derived target-gap proxy under synthetic constraints. Realized operating cost is evaluated retrospectively after decisions are made.
