# Final Holdout Results

This report records the locked final-holdout evaluation for StockPilot. Training ended on `2016-04-24`; the final temporal holdout was `2016-04-25` through `2016-05-22`.

<!-- STOCKPILOT:FINAL_METRICS:START -->
## Run State

- Successful result-producing run ID: `m5-final-20260802T210931Z-43166cd6`
- Run state: `recovery_evaluation_complete`
- Locked series count: `300`
- Locked series checksum: `ac364a1f684a9e35234704d8191857032b7e02b9061e9addd474aee57f0861ec`
- Final configuration SHA-256: `cd0e6757b37cc4c5bbda536da5370e3521d175f6fa42a28752e4407fdc1dc111`
- Validation artifact hashes verified: `43`
- Point forecast rows: `25,200`

## Locked Choices

- Primary forecast model: `lightgbm_global`
- Benchmark model: `seasonal_naive_7`
- Fallback model: `autoets_7`
- Selected inventory policy: `probabilistic_forecast_sensitivity / lightgbm_global`
- Selected interval level: `0.95`
- Selected service multiplier: `0.50`
- Service target: `micro_fill_rate >= 0.95`
- Optimization source: `point_forecast / lightgbm_global`
- Optimization scenarios: `balanced`, `nonbinding`, `tight`

The selected service multiplier is an operational safety multiplier. It is not a conformal coverage guarantee.

## Point Forecasts

| Model | Holdout WAPE | MAE | RMSE | Forecast bias | Revenue-weighted WAPE |
| --- | ---: | ---: | ---: | ---: | ---: |
| `autoets_7` | 82.11% | 0.875967 | 1.623017 | -13.55% | 89.49% |
| `lightgbm_global` | 83.06% | 0.886100 | 1.625475 | -15.88% | 89.92% |
| `seasonal_naive_7` | 97.12% | 1.036071 | 2.005736 | -16.75% | 103.95% |

`autoets_7` had the lowest holdout WAPE, but `lightgbm_global` remains the selected primary model because the primary model was chosen before holdout target access.

## Prediction Intervals

| Model | Nominal interval | Empirical coverage | Mean width | Interval score |
| --- | ---: | ---: | ---: | ---: |
| `autoets_7` | 80% | 78.06% | 1.687760 | 4.837291 |
| `lightgbm_global` | 80% | 78.24% | 1.661116 | 4.889346 |
| `seasonal_naive_7` | 80% | 82.96% | 1.921071 | 6.073452 |
| `autoets_7` | 95% | 94.40% | 3.590988 | 8.623310 |
| `lightgbm_global` | 95% | 94.27% | 3.634761 | 8.601874 |
| `seasonal_naive_7` | 95% | 95.67% | 4.463452 | 10.206310 |

Intervals are prediction intervals for future demand outcomes, not confidence intervals for a mean forecast.

## Validation Versus Holdout

| Model | Validation WAPE | Holdout WAPE | Difference |
| --- | ---: | ---: | ---: |
| `autoets_7` | 88.74% | 82.11% | -6.62 pp |
| `lightgbm_global` | 91.87% | 83.06% | -8.81 pp |
| `seasonal_naive_7` | 105.10% | 97.12% | -7.98 pp |

| Period | Selected-policy micro fill | Macro fill | Operating cost | Lost units |
| --- | ---: | ---: | ---: | ---: |
| Validation | 95.36% | 97.74% | 1,619,976.78 | 28,161 |
| Final holdout | 92.64% | 97.80% | 421,336.54 | 13,182 |

The selected inventory policy met the validation micro-fill threshold but missed it on the final holdout. Validation and holdout operating costs are reported on different aggregation scopes and should not be interpreted as directly comparable cost totals.

## Inventory Policy Comparison

| Policy / model | Macro fill | Micro fill | Operating cost | Lost units | Replication attainment |
| --- | ---: | ---: | ---: | ---: | ---: |
| `historical_average / historical_benchmark` | 95.01% | 90.58% | 413,598.01 | 16,880 | 83.67% |
| `point_forecast / lightgbm_global` | 89.46% | 82.28% | 344,073.04 | 31,752 | 56.84% |
| `probabilistic_forecast / lightgbm_global` | 98.15% | 94.26% | 481,687.07 | 10,293 | 94.30% |
| `probabilistic_forecast_sensitivity / lightgbm_global` | 97.80% | 92.64% | 421,336.54 | 13,182 | 92.00% |

Macro fill rate is the mean of series-level fill rates. Micro fill rate is total fulfilled demand divided by total demand and is not an average of series-level fill rates.

Inventory costs, lead times, inventory state, purchase value, and service assumptions are synthetic scenario values.

## Optimization Scenario Comparison

Optimization is a separate `point_forecast / lightgbm_global` allocation experiment. It is not a constrained version of the selected probabilistic inventory policy.

| Scenario | Micro fill | Macro fill | Operating cost | Lost units | Deferred units | Purchase value |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `balanced` | 76.16% | 79.77% | 279,302.98 | 42,731 | 50,773 | 113,675.95 |
| `nonbinding` | 76.77% | 80.34% | 277,043.10 | 41,627 | 47,672 | 115,845.25 |
| `tight` | 74.48% | 78.46% | 284,763.97 | 45,731 | 59,564 | 111,709.92 |

Solver status summary: `OPTIMAL = 720`.

## What Did Not Generalize As Expected?

- `autoets_7` achieved better final-holdout WAPE than the locked `lightgbm_global` primary model.
- The selected inventory policy reached 92.64% holdout micro fill against a locked 95% target.
- No post-holdout model reselection, retuning, interval recalibration, service-multiplier change, or policy replacement was performed.
- These results show why an untouched temporal holdout matters.
<!-- STOCKPILOT:FINAL_METRICS:END -->

## Recovery History

The first authorized final-holdout execution, `m5-final-20260802T204751Z-257bea8d`, accessed holdout targets and then failed before writing any usable final result artifacts. The stored exception was `KeyError: 'micro_total_operating_cost'` in report assembly for selection-regret notes. No holdout point metrics, interval metrics, inventory metrics, optimization metrics, model rankings, result summaries, or markdown result report were exposed by that failed attempt.

One explicitly authorized controlled recovery execution, `m5-final-20260802T210931Z-43166cd6`, completed successfully. The recovery repair addressed an operational schema mismatch in report assembly. No model, feature, policy, interval, inventory, synthetic-scenario, optimization, or selection settings changed between attempts, and no holdout-driven tuning or reselection occurred.

## Qualifications

- This was the one-time locked final-holdout evaluation.
- Inventory, cost, lead-time, budget, capacity, and optimization assumptions are synthetic.
- M5 provides observed sales and prices, not real inventory positions, supplier lead times, constraints, stockout costs, or purchase-order history.
- Optimization objective values are forecast-derived proxy losses, not realized business impact.
- Final-holdout metrics are retrospective and must not be used to tune or rerun the locked experiment.
