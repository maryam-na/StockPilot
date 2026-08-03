# Final Evaluation Plan

This is the immutable validation-only decision lock for the one-time
final-holdout evaluation. The controlled final-holdout evaluation has now
completed after one authorized recovery execution; this plan remains the
pre-holdout lock record and must not be used to rerun the final holdout.

## Locked Scope

- Validation source prefix: `m5_portfolio`.
- Final output prefix: `m5_final`.
- Locked series count: `300`.
- Locked series checksum: `ac364a1f684a9e35234704d8191857032b7e02b9061e9addd474aee57f0861ec`.
- Final holdout date range: `2016-04-25` through `2016-05-22`.
- Final-holdout target values were not read during this lock.

## Forecast Model Lock

- Primary model: `lightgbm_global`.
- Benchmark model: `seasonal_naive_7`.
- Fallback model: `autoets_7`.
- Primary validation metrics: WAPE `0.918687`, MAE `0.830318`, RMSE `1.478709`, bias `-0.007148`, revenue-weighted WAPE `0.943195`.
- Selection weights were fixed before scoring and sum to `1.00`.

## Inventory Policy Lock

- Policy: `probabilistic_forecast_sensitivity`.
- Forecast model: `lightgbm_global`.
- Interval level: `0.95`.
- Service multiplier: `0.50`.
- Micro fill rate: `0.953634`.
- Macro fill rate: `0.977358`.
- Total operating cost: `1619976.78`.
- 5th-percentile fill rate: `0.847222`.
- Service multiplier interpretation: operational safety multiplier, not a calibrated prediction interval.

## Optimization Lock

- Source policy/model: `point_forecast / lightgbm_global`.
- Locked scenarios: `balanced`, `nonbinding`, `tight`.
- Primary constrained scenario for headline review: `balanced`.
- Solver: `cp_sat`, one worker, seed `42`, time limit `1.0` second.

## Acceptance Criteria

- Use exactly the locked 300 series.
- Pass preflight before any final-holdout target values are read.
- Record run state in `artifacts/final_evaluation/m5_final_run_state.json`.
- Reject any rerun after successful completion or final-holdout target access.
- Use exactly the locked model parameters and feature contract.
- Fit models only through the day before the final holdout.
- Forecast the 28-day holdout once.
- Create intervals from pre-holdout calibration residuals only.
- Evaluate point forecasts once.
- Run the selected inventory policy once with locked assumptions.
- Evaluate the nonbinding, balanced, and tight optimization scenarios once.
- Never change model, policy, or scenario settings after holdout results.
- Clearly label final-holdout results separately from validation results.
- Keep the selected probabilistic sensitivity inventory policy separate from the
  point-forecast constrained optimization source.

## Historical Authorized Execution Command

The final evaluator was designed to run only after lint, type-check, tests,
checksum validation, and preflight passed:

```bash
UV_CACHE_DIR=.uv-cache uv run python -m stockpilot.pipelines.run_final_evaluation --config configs/final_evaluation.yaml
```

This command is retained as historical documentation. It is not exposed as an
ordinary Makefile target, and it must not be rerun after successful completion
or after target access without an explicit new recovery authorization.

Successful controlled recovery wrote final point, interval, inventory,
optimization, manifest, summary, and report artifacts under
`artifacts/final_evaluation` and `docs/FINAL_HOLDOUT_RESULTS.md`.

## Recovery Status

The first authorized final-holdout execution started at
`2026-08-02T20:47:51.990132Z`, accessed final-holdout targets, and failed at
`2026-08-02T20:52:22.702570Z` before writing any final result artifacts. The
stored exception is `KeyError: 'micro_total_operating_cost'`, caused by a
report-assembly schema mismatch after in-memory evaluation work and before the
final artifact-writing stage.

No holdout point metrics, interval metrics, inventory metrics, optimization
metrics, model rankings, result summaries, or markdown result report were
written. The only execution artifacts from that failed run are
`artifacts/final_evaluation/m5_final_preflight_report.json`,
`artifacts/final_evaluation/m5_final_run_state.json`, and the recovery audit
`artifacts/final_evaluation/m5_final_recovery_readiness.json`.

A second technical execution,
`m5-final-20260802T210931Z-43166cd6`, was explicitly authorized as a controlled
recovery and completed with state `recovery_evaluation_complete`. The recovery
repair was limited to an operational schema adapter/report-assembly fix for the
existing inventory cost field. No model, feature, policy, interval, inventory,
synthetic-scenario, or optimization settings changed between attempts, and no
holdout-driven tuning or reselection occurred.

## Abort Conditions

- locked-series checksum does not match the report/config
- any validation artifact hash or file size differs from the lock
- raw-file integrity metadata differs from prepared manifest values
- final-holdout targets are requested during planning or selection
- model parameters, feature contract, interval method, service target, or scenario ratios differ from the lock
- forecast, inventory, sensitivity, or optimization settings are changed after holdout results are observed

## Limitations

- Validation artifacts use synthetic logistics and synthetic costs.
- M5 does not contain observed inventory positions, lead times, supplier limits, budgets, or stockout economics.
- The selected service multiplier is interpolated and has no conformal coverage guarantee.
- Constrained optimization uses a forecast-derived target-gap proxy, not realized lost-sales optimization.
- No constrained optimization source reached 95% micro fill rate in validation.
- This report makes no measured business-impact claim.
