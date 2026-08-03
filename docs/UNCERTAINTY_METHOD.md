# Uncertainty Method

## Scope

StockPilot implements 80% and 95% prediction intervals for the existing candidate backtest models:

- `last_value`
- `seasonal_naive_7`
- `seasonal_naive_28`
- `autoets_7`
- `lightgbm_global`

These are prediction intervals for future demand outcomes. They are not confidence intervals for an estimated mean, causal uncertainty estimates, service-level guarantees, or business-impact claims.

## Calibration Design

For each evaluation cutoff, the pipeline derives historical calibration cutoffs from the prepared panel date index. Dates are not hard-coded.

Default configuration:

- method: `symmetric_split_conformal`
- nominal levels: `0.80`, `0.95`
- calibration windows: `4`
- calibration horizon: `28`
- calibration step size: `28`
- residual grouping: `model`, `horizon_step`
- minimum residual count: `30`
- fallback policy: `model_pooled_fallback`
- lower bound: `0`
- quantile method: `higher`

Calibration forecasts use the same expanding-history behavior and model settings as candidate backtesting. The LightGBM calibration forecasts use the same carried-forward price scenario and known-in-advance calendar/event/SNAP policy. Validation actual demand is not reused for recursive forecasting.

Calibration target dates end before the evaluation cutoff. Therefore they are earlier than every target date in the evaluated validation window. The final holdout is not used for validation interval artifacts, fitting models, producing calibration residuals, calculating conformal quantiles, tuning parameters, or selecting models. In the locked final evaluator only, final-holdout targets may be read after preflight and run-state authorization to score the already locked intervals retrospectively.

## Residuals

Residuals are absolute out-of-sample forecast errors:

```text
absolute_residual = abs(y - prediction)
```

Residuals are pooled across selected series by model and horizon step. They are never pooled across different models.

Fallback hierarchy:

1. Use residuals for the same `model` and `horizon_step`.
2. If the count is below the configured minimum, use residuals for the same `model` across all horizon steps.
3. If the same-model pooled count is still insufficient, fail the pipeline.

The calibration summary records selected residual count, horizon-specific available count, residual scope, fallback usage, and calibration cutoffs.

## Finite-Sample Quantile

For nominal coverage `c` and `n` calibration residuals:

```text
rank = min(n, ceil((n + 1) * c))
```

Residuals are sorted ascending. The conformal quantile is the observed residual at the 1-based `rank`. This is equivalent to a non-interpolated `higher` quantile method; the selected value is an observed order statistic.

## Interval Construction

For point forecast `p` and calibrated quantile `q`:

```text
raw_lower = p - q
raw_upper = p + q
lower = max(0, raw_lower)
upper = max(lower, raw_upper)
```

The probabilistic forecast artifact preserves the original candidate point forecast. It stores raw lower bounds, clipped lower bounds, upper bounds, widths, calibration sample counts, calibration scopes, and lower-bound clipping flags.

## Metrics

Interval metrics are computed directly from probabilistic forecast rows, not by averaging lower-level aggregates.

Metrics:

- empirical coverage: `mean(lower <= y <= upper)`
- coverage gap: empirical coverage minus nominal coverage
- mean interval width
- median interval width
- interval score with `alpha = 1 - nominal_level`
- lower-miss rate: `mean(y < lower)`
- upper-miss rate: `mean(y > upper)`
- lower-bound clipping rate: `mean(raw_lower < 0)`

Positive coverage gap means overcoverage. Negative coverage gap means undercoverage. Narrow intervals are not automatically better if empirical coverage is poor.

## Artifacts

The probabilistic phase writes:

- `artifacts/forecasts/m5_demo_probabilistic_backtest.parquet`
- `artifacts/evaluations/m5_demo_interval_metrics.parquet`
- `artifacts/evaluations/m5_demo_interval_metrics.json`
- `artifacts/evaluations/m5_demo_calibration_summary.parquet`
- `artifacts/evaluations/m5_demo_interval_manifest.json`
- `artifacts/evaluations/m5_demo_interval_diagnostics.json`

It does not remove or overwrite baseline or candidate artifacts.

The locked final-holdout evaluator writes the corresponding final interval artifacts under `artifacts/final_evaluation` after preflight and target-access authorization.

## Final Holdout Interval Results

| Model | Nominal interval | Empirical coverage | Mean width | Interval score |
| --- | ---: | ---: | ---: | ---: |
| `autoets_7` | 80% | 78.06% | 1.687760 | 4.837291 |
| `lightgbm_global` | 80% | 78.24% | 1.661116 | 4.889346 |
| `seasonal_naive_7` | 80% | 82.96% | 1.921071 | 6.073452 |
| `autoets_7` | 95% | 94.40% | 3.590988 | 8.623310 |
| `lightgbm_global` | 95% | 94.27% | 3.634761 | 8.601874 |
| `seasonal_naive_7` | 95% | 95.67% | 4.463452 | 10.206310 |

Final-holdout intervals were scored retrospectively after the forecast and interval settings were locked. They were not recalibrated after observing holdout targets.

## Limitations

The demo uses 20 selected series and two rolling-origin evaluation windows, so demo interval diagnostics are implementation and small-subset validation evidence only. Portfolio validation and final-holdout interval metrics are documented separately and still remain retrospective evidence over the selected temporal periods.

Split-conformal calibration depends on historical residuals being informative for future residuals. Temporal drift, assortment changes, price regime shifts, stockout censoring, promotion changes, or other distribution shifts can weaken empirical coverage.

M5 demand data does not contain inventory positions, lost sales, supplier lead times, order constraints, or costs. These intervals quantify demand forecast uncertainty only; they do not include inventory-state uncertainty or lead-time uncertainty.
