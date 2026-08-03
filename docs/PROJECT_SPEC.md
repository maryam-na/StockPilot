# StockPilot Project Spec

## Project Summary

StockPilot is a portfolio-quality multi-SKU demand forecasting and inventory decision-support system for e-commerce merchants. It uses the public M5 retail demand dataset as a stand-in for merchant item-store demand and later augments it with deterministic synthetic logistics variables for inventory and replenishment decisions.

The project is designed to demonstrate applied-science and machine-learning-engineering capabilities across multi-series forecasting, uncertainty estimation, inventory health analysis, replenishment recommendations, stochastic inventory simulation, constrained optimization, and partner-facing decision support.

## Business Problem

E-commerce merchants need to decide what to buy, how much to buy, and when to buy while facing uncertain demand, changing prices, calendar effects, supplier constraints, and limited cash or warehouse capacity. Poor forecasts can create stockouts, lost revenue, excess inventory, and avoidable operating costs.

StockPilot connects daily demand forecasts to inventory actions through staged artifacts: forecasting and evaluation foundations, probabilistic uncertainty, synthetic inventory simulation, service-cost analysis, Streamlit presentation, and a separate OR-Tools allocation experiment.

## Target Users

- Merchant operations managers who need a prioritized view of replenishment risk.
- Inventory planners who need SKU-store level forecasts and uncertainty bands.
- Category managers who need performance by department and demand segment.
- Applied science and ML reviewers who need to inspect methodology, validation design, leakage controls, and reproducibility.
- Partner-facing analytics stakeholders who need an explainable decision workflow rather than a black-box model demo.

## Project Objectives

- Build a reproducible local workflow for daily multi-series demand forecasting.
- Compare simple baselines against statistical and machine-learning models.
- Evaluate forecast accuracy, bias, and revenue-weighted error across business segments.
- Estimate forecast uncertainty and interval calibration.
- Translate forecasts into synthetic inventory simulation and replenishment recommendations.
- Optimize replenishment quantities under synthetic business constraints.
- Expose precomputed artifacts through a multipage Streamlit application.

## Version 1 Boundaries

Version 1 is a staged local system. Forecasting, uncertainty, evaluation, inventory simulation, Streamlit, and OR-Tools allocation artifacts are implemented as separate phases. The constrained optimization phase consumes accepted forecasting, inventory, and policy-analysis artifacts rather than rerunning upstream phases.

Version 1 includes:

- M5 retail demand data.
- Daily observations.
- Configurable item-store subset of about 300 series by default.
- Maximum about 500 series for local experiments.
- One or two stores for the initial demonstration, with a representative pre-holdout portfolio configuration across `CA_1`, `TX_1`, and `WI_1`.
- Preserved item, department, category, store, and state identifiers.
- Joined calendar, event, SNAP, and sell price features.
- 28-day forecast horizon.
- Four rolling-origin validation windows.
- Last-value baseline.
- Seasonal-naive baselines with periods 7 and 28.
- AutoETS using StatsForecast.
- Global LightGBM using MLForecast.
- MAE, RMSE, WAPE, forecast bias, and revenue-weighted WAPE.
- Metrics by model, store, department, and demand-volume segment.
- 80% and 95% prediction intervals calibrated from historical residuals or conformal methods.
- Explicit intermittent-demand diagnostics and deterministic fallbacks for sparse series.
- Clear separation between origin-safe forecasting features and retrospective evaluation fields.

The current demo configuration uses two rolling-origin windows for fast local validation. The base configuration keeps the approved four-window design. The portfolio configuration also uses four rolling-origin windows and deterministic stratified complete-series sampling to select 300 item-store series while preserving all generated outputs under the `m5_portfolio` prefix.

Version 1 does not include:

- Transformers or deep-learning forecasting models.
- Returns forecasting.
- LLM or agent integration.
- Cloud deployment.
- External APIs.
- Automatic dataset downloading.
- Production-scale distributed computing.
- Claims involving real merchant or partner data.
- Claims of measured business impact, revenue uplift, or cost savings.

## Current Implementation Status

The project has implemented data preparation, baseline rolling-origin evaluation, candidate AutoETS/LightGBM rolling-origin evaluation, conformal probabilistic validation, deterministic synthetic logistics scenarios, lost-sales inventory simulation, representative replenishment recommendation artifacts, service-cost trade-off analysis, OR-Tools CP-SAT constrained portfolio replenishment, and a guarded final-holdout evaluation. Prepared observations are generated under `data/processed`. Baseline forecasts, candidate forecasts, probabilistic forecasts, point metrics, interval metrics, diagnostics, feature contracts, feature importance, calibration summaries, series segments, inventory summaries, daily traces, recommendation rows, service-cost analysis, optimization decisions, solver summaries, comparisons, final-holdout results, and manifests are generated under `artifacts`.

The implemented comparison models are last value, seasonal naive with period 7, seasonal naive with period 28, AutoETS with weekly seasonality, and a global LightGBM Poisson regressor through MLForecast. The probabilistic phase adds 80% and 95% model-agnostic symmetric split-conformal prediction intervals from historical out-of-sample residuals. The inventory phase evaluates one historical-average benchmark, five point-forecast policies, and five probabilistic-forecast policies under common stochastic synthetic lead-time paths. The optimization phase solves shared synthetic budget and unit-capacity allocation across SKUs for configured source policy/model combinations. The locked final-holdout evaluator is implemented as a guarded one-time pipeline. The project does not implement backorder mode, returns forecasting, transformers or neural models, external APIs, LLM or agent functionality, cloud deployment, or measured business-impact claims.

The final pre-holdout decision lock is documented separately in `docs/FINAL_EVALUATION_PLAN.md`. The lock selected `lightgbm_global` as the primary forecast model, `seasonal_naive_7` as the benchmark, `autoets_7` as the fallback, and a validation sensitivity inventory policy using the 95% interval family with service multiplier `0.50`. The final evaluator wrote a preflight report, recorded run state, rejected unsafe reruns, and kept the selected unconstrained inventory policy separate from the point-forecast constrained optimization experiment. On the final holdout, `autoets_7` beat `lightgbm_global` on WAPE, and the selected inventory policy missed the 95% micro-fill target; no reselection or retuning occurred.

The raw M5 files are present under `data/raw` and must remain immutable.

## Inspected Data Inputs

The following files were inspected only through file existence, size, headers, small samples, sample-inferred types, and column counts:

| File | Size | Planning inspection |
| --- | ---: | --- |
| `data/raw/calendar.csv` | 103,469 bytes | Header, first 10 rows, sample-inferred types |
| `data/raw/sell_prices.csv` | 203,395,785 bytes | Header, first 10 rows, sample-inferred types |
| `data/raw/sales_train_evaluation.csv` | 121,736,518 bytes | Header, first 10 rows summarized, sample-inferred types, column pattern |

The complete sales and price datasets were not loaded into memory during this task.

## Original and Synthetic Variables

Original M5 variables include demand, item identifiers, department, category, store, state, dates, M5 week identifiers, weekday fields, event fields, SNAP flags, and sell prices.

Synthetic logistics variables are generated by the inventory phase and are explicitly marked as synthetic. These include supplier lead-time mean, supplier lead-time variability, initial on-hand inventory, units already on order, zero initial backorders for lost-sales mode, holding cost, stockout cost, fixed order cost, purchase cost, minimum order quantity, case-pack size, supplier capacity, review cadence, and target service level. These fields are not present in M5 and must not be described as observed merchant operations data. Purchasing budgets and warehouse-capacity allocation are synthetic optimization-scenario variables generated from historical-average reference proposals, not observed M5 inputs.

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

## Success Criteria

Version 1 is considered successful when it can:

- Prepare a reproducible, leakage-safe item-store daily panel from the approved raw files.
- Train and evaluate the approved forecasting models over historical rolling-origin validation windows.
- Produce deterministic artifacts for prepared data, point forecasts, probabilistic forecasts, validation metrics, feature contracts, diagnostics, calibration summaries, and app-ready summaries before inventory phases begin.
- Explain model behavior and synthetic scenario implications without fabricated claims.
- Run locally on a normal MacBook using bounded data subsets.
- Support synthetic inventory simulation, replenishment recommendations, and Streamlit pages without changing raw data.
- Support constrained optimization as a separate artifact-consuming phase after inventory simulation artifacts are accepted.
- Report final-holdout selection regret honestly without post-holdout tuning.

## Decisions Requiring Human Approval

The following choices still require human approval before this project is positioned as anything beyond a portfolio demonstration:

- Whether the current lost-sales-only simulator should remain the default for final-holdout reporting.
- Whether the current synthetic logistics parameter ranges and scenario versioning are acceptable for stakeholder-facing demos.
- Optimization objective and cost/service tradeoff weights.
- Whether model selection is global for the portfolio or segmented by predeclared business groups.
- Whether the current symmetric split-conformal interval procedure is acceptable for future reporting beyond the completed final holdout.
