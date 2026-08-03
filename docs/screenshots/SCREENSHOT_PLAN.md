# Screenshot Plan

This plan specifies screenshots to capture manually from the Streamlit app. Do not fabricate screenshots or edit metrics after capture.

## Captured README Set

The README currently uses these real screenshots captured from the local Streamlit app on 2026-08-03 against existing artifacts only:

| README image | Source page | Filename |
| --- | --- | --- |
| Executive overview | Executive Overview | `executive_overview.png` |
| Forecast explorer | Forecast Explorer | `forecast_explorer.png` |
| Service-cost trade-off | Service-Cost Trade-off | `service_cost_tradeoff.png` |
| Final holdout results | Final Holdout Results | `final_holdout_results.png` |

The broader checklist below remains useful for future portfolio polish.

| Screenshot | Required page | Filters to select | Expected visible message | Privacy or interpretation warning | Recommended filename |
| --- | --- | --- | --- | --- | --- |
| Executive summary | Executive Overview | Default page state | 300 locked series, primary model `lightgbm_global`, holdout WAPE, service target missed, final state `recovery_evaluation_complete` | M5 retail data and synthetic logistics assumptions | `01_executive_overview.png` |
| Forecast explorer validation | Forecast Explorer | Mode `Validation forecasts`, any representative series, latest validation cutoff, model `lightgbm_global` | Validation actuals and prediction intervals shown; final holdout excluded | Validation view excludes final holdout actuals | `02_forecast_explorer_validation.png` |
| Forecast explorer final | Forecast Explorer | Mode `Final holdout forecasts`, representative series, model `lightgbm_global` | Final holdout actuals, forecasts, 80% and 95% prediction intervals, pre-holdout selected model label | Holdout actuals shown only from completed final artifacts | `03_forecast_explorer_final_holdout.png` |
| Model evaluation | Model Evaluation | Point metrics view | WAPE, MAE, RMSE, bias, revenue-weighted WAPE by model | Feature importance is predictive, not causal | `04_model_evaluation.png` |
| Prediction intervals | Uncertainty Evaluation | Final holdout artifacts | 80% and 95% coverage, width, interval score | Prediction intervals are not confidence intervals or service guarantees | `05_prediction_intervals.png` |
| Service-cost trade-off | Service–Cost Trade-off | Default page state | Validation micro fill versus operating cost, 95% target line, Pareto-efficient combinations, selected validation point, holdout target missed | Costs are synthetic and validation/holdout costs are not directly comparable | `06_service_cost_tradeoff.png` |
| Inventory simulator | Inventory Simulator | Representative series, latest validation cutoff, selected policy or `probabilistic_forecast / lightgbm_global` | Daily trace with on hand, arrivals, demand, fulfilled units, lost units, and orders | Lead times, inventory, costs, MOQ, case pack, and capacity are synthetic | `07_inventory_simulator.png` |
| Constrained optimization | Constrained Optimization | Store `CA_1`, latest validation cutoff, `point_forecast / lightgbm_global`, scenario `balanced`, replication `0` | Solver status, budget utilization, capacity utilization, deferred units, decision table | Optimization is a synthetic point-forecast allocation experiment | `08_constrained_optimization.png` |
| Final holdout results | Final Holdout Results | Default page state | Training end, holdout range, point-model table, inventory target miss, recovery disclosure | No post-holdout reselection; first attempt failed after target access without usable exposed results | `09_final_holdout_results.png` |
