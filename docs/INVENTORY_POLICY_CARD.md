# Inventory Policy Card

## Scope

This policy card covers the implemented synthetic lost-sales inventory simulation, unconstrained replenishment recommendations, service-cost sensitivity analysis, and selected final-holdout inventory policy result. Constrained OR-Tools allocation is documented separately in `docs/OPTIMIZATION_MODEL_CARD.md`. This card does not cover backorder mode, live purchasing workflows, or measured business impact.

## Inputs

Required source artifacts:

- `data/processed/m5_demo_observations.parquet`
- `data/processed/m5_demo_series_metadata.parquet`
- `artifacts/forecasts/m5_demo_candidate_backtest.parquet`
- `artifacts/forecasts/m5_demo_probabilistic_backtest.parquet`
- `artifacts/evaluations/m5_demo_candidate_metrics.parquet`
- `artifacts/evaluations/m5_demo_interval_metrics.parquet`
- `artifacts/evaluations/m5_demo_interval_manifest.json`

The pipeline validates required columns before simulation. It fails if source artifacts are missing, if candidate and probabilistic forecast rows do not align, if configured interval bounds are missing, or if forecast target dates enter the final holdout.

## Policies

The inventory phase evaluates 11 combinations per series and cutoff:

- `historical_average / historical_benchmark`
- `point_forecast` with `last_value`
- `point_forecast` with `seasonal_naive_7`
- `point_forecast` with `seasonal_naive_28`
- `point_forecast` with `autoets_7`
- `point_forecast` with `lightgbm_global`
- `probabilistic_forecast` with each of the same five forecast models

The historical benchmark uses pre-cutoff demand only and applies Normal safety stock. Point policies sum point forecasts. Probabilistic policies sum 95% upper prediction interval bounds by default.

The probabilistic policy is intentionally labeled as an approximation: summing marginal daily upper bounds is conservative, but it is not a formally calibrated joint 95% lead-time-demand quantile and it does not guarantee 95% cycle service level.

The locked selected policy for final evaluation is:

- Policy: `probabilistic_forecast_sensitivity`
- Forecast model: `lightgbm_global`
- Interval level: `0.95`
- Service multiplier: `0.50`
- Validation micro fill rate: 95.36%
- Final-holdout micro fill rate: 92.64%
- Final-holdout service target status: missed

The service multiplier interpolates between point-forecast protection demand and upper-interval protection demand. It has no conformal coverage guarantee.

## Simulator Assumptions

- Service mode: lost sales only.
- Horizon: 28 validation days.
- Review cadence: 7 days by default.
- Replications: 50 by default.
- Stochasticity: supplier lead times only.
- Realized validation demand: fixed across replications and policies.
- Common random numbers: enabled across policy/model combinations.
- Purchase value: reported separately from primary operating cost by default.

Daily event order:

1. Receive arrivals.
2. Review and order.
3. Realize demand.
4. Fulfill demand.
5. Record lost units.
6. Calculate end-of-day costs.

## Metrics

Primary service metrics:

- Fill rate: `fulfilled_demand / total_demand`, undefined when total demand is zero.
- Cycle service level: completed review cycles without a stockout divided by completed review cycles.
- Lost units: demand units not fulfilled in lost-sales mode.
- Stockout days: days with positive demand and insufficient on-hand inventory.

Inventory and order metrics:

- Average on hand.
- Max on hand.
- Ending on hand.
- Ending units on order.
- Number of orders.
- Total ordered units.
- Average order quantity.
- Inventory turnover, undefined when average inventory is zero.
- Supplier-capacity-constrained units.

Cost metrics:

- Holding cost.
- Stockout cost.
- Ordering cost.
- Total operating cost: holding plus stockout plus ordering.
- Purchase value, separate by default.

## Outputs

Generated artifacts:

- Logistics scenarios.
- Lead-time draws.
- Replication metrics.
- Summary metrics.
- Representative daily trace.
- Replenishment recommendations.
- Policy/model comparison JSON.
- Inventory manifest.

The final-holdout evaluator writes the selected-policy final inventory outputs under `artifacts/final_evaluation` and records the comparison in `artifacts/final_evaluation/m5_final_inventory_metrics.json`.

Recommendation rows are retrospective validation scenario outputs. They are not current purchase orders or live supplier commitments.

## Limitations

- Demo subset results are not portfolio-wide evidence.
- Final-holdout inventory results cover one locked 28-day temporal period and should not be used for post-holdout policy tuning.
- Synthetic logistics values are not observed M5 variables.
- Lost-sales and backorder assumptions are not mixed; backorder mode is absent.
- Cross-SKU budget and warehouse-capacity allocation are handled only by the separate constrained optimization phase.
- Operating-cost differences are synthetic scenario differences, not measured cost savings.
