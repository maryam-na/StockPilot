# Inventory Design

## Purpose

The inventory layer translates validation-period demand forecasts into synthetic replenishment decisions and lost-sales simulation outcomes. It is scenario analysis over the M5 demo subset, not measured merchant impact and not a final-holdout evaluation. The base simulator produces unconstrained SKU-level recommendations; the constrained optimization phase consumes those same artifacts and solves shared portfolio budget and capacity scenarios separately.

The implemented phase uses precomputed artifacts only:

- Prepared observations and series metadata from `data/processed`.
- Candidate point forecasts from `artifacts/forecasts`.
- Probabilistic forecasts and interval manifests from `artifacts/forecasts` and `artifacts/evaluations`.

It writes generated outputs only under `artifacts/inventory`.

## Original Versus Synthetic Data

Original M5 fields provide demand, calendar, event, SNAP, hierarchy, store, state, and sell price information.

Inventory-specific logistics fields are not present in M5. They are generated deterministically, stored separately, and labeled as synthetic:

- `lead_time_mean_days`
- `lead_time_std_days`
- `initial_on_hand`
- `initial_units_on_order`
- `initial_backorders`
- `holding_cost_per_unit_day`
- `stockout_cost_per_unit`
- `fixed_order_cost`
- `purchase_cost_per_unit`
- `minimum_order_quantity`
- `case_pack_size`
- `supplier_capacity_per_order`
- `review_period_days`
- `target_service_level`

M5 does not contain suppliers, purchase costs, inventory positions, lead times, warehouse capacity, stockouts, lost sales, budgets, or backorders. Any supplier, inventory, budget, or capacity attribute comes from the synthetic scenario configuration, not from M5.

The implemented simulator is lost-sales only. `initial_backorders` is zero, backorders remain zero, and unfulfilled demand is recorded as lost units. Backorder mode requires a separate future scenario and separate service metrics.

## Implemented Policies

The simulator compares 11 policy/model combinations per series and cutoff:

| Policy | Forecast model |
| --- | --- |
| `historical_average` | `historical_benchmark` |
| `point_forecast` | `last_value` |
| `point_forecast` | `seasonal_naive_7` |
| `point_forecast` | `seasonal_naive_28` |
| `point_forecast` | `autoets_7` |
| `point_forecast` | `lightgbm_global` |
| `probabilistic_forecast` | `last_value` |
| `probabilistic_forecast` | `seasonal_naive_7` |
| `probabilistic_forecast` | `seasonal_naive_28` |
| `probabilistic_forecast` | `autoets_7` |
| `probabilistic_forecast` | `lightgbm_global` |

Each policy receives the same initial inventory state, logistics constraints, realized validation demand, and common lead-time random numbers for a given series, cutoff, review event, and replication.

The historical-average benchmark uses only pre-cutoff demand. It calculates expected demand over mean lead time plus review period and adds Normal safety stock:

```text
order_up_to =
  trailing_mean * protection_period
  + z(target_service_level) * trailing_std * sqrt(protection_period)
```

Point-forecast policies sum available daily point forecasts over the protection period. Forecasts are not extended beyond the 28-day validation forecast horizon; truncation is recorded when the requested protection period exceeds available forecast rows.

Probabilistic policies sum available daily upper prediction interval bounds at the configured level, 95% by default. This is a conservative approximation from marginal daily intervals, not a calibrated joint lead-time-demand quantile and not a guaranteed 95% cycle service level.

## Daily Simulator

The simulator runs at daily resolution over the 28-day validation horizon.

Daily event order:

1. Receive arrivals.
2. Review inventory and place orders on review days.
3. Realize demand.
4. Fulfill demand.
5. Record lost sales.
6. Calculate end-of-day costs.
7. Carry remaining on hand and open orders.

Inventory position at review is:

```text
on_hand + units_on_order - backorders
```

With lost sales:

```text
fulfilled = min(on_hand_available, demand)
lost_units = demand - fulfilled
ending_on_hand = on_hand_available - fulfilled
```

Orders arriving after the 28-day simulation horizon remain open and are reported as ending units on order.

## Order Quantity Constraints

Order quantity diagnostics preserve each calculation step:

1. Unconstrained order quantity.
2. Nonnegative quantity after lower bound at zero.
3. MOQ-adjusted quantity.
4. Case-pack-adjusted quantity.
5. Final supplier-capacity-capped quantity.
6. Capacity-constrained units.

Cross-SKU budget, warehouse-capacity allocation, and portfolio optimization are implemented only in the separate constrained optimization phase. The base inventory simulator keeps per-SKU policy proposals unconstrained except for SKU-level MOQ, case pack, and supplier-capacity rules.

## Metrics

Replication metrics include:

- Total demand.
- Fulfilled demand.
- Lost units.
- Fill rate.
- Cycle service level.
- Stockout days.
- Average on hand.
- Max on hand.
- Ending on hand.
- Ending units on order.
- Number of orders.
- Total ordered units.
- Average order quantity.
- Inventory turnover.
- Holding cost.
- Stockout cost.
- Ordering cost.
- Total operating cost.
- Purchase value.
- Supplier-capacity-constrained units.

Fill rate is `fulfilled_demand / total_demand` and is undefined when total demand is zero. Cycle service level is completed review cycles without a stockout divided by completed review cycles. Inventory turnover is fulfilled demand divided by average on-hand inventory and is undefined when average inventory is zero.

Cost definitions:

- Holding cost: `ending_on_hand * holding_cost_per_unit_day`.
- Stockout cost: `lost_units * stockout_cost_per_unit`.
- Ordering cost: fixed order cost when final order quantity is positive.
- Total operating cost: holding plus stockout plus ordering cost.
- Purchase value: final order quantity times purchase cost per unit, reported separately by default.

Summary artifacts report mean, median, standard deviation, p05, and p95 across stochastic lead-time replications.

## Artifacts

For `configs/demo.yaml`, inventory outputs are:

- `artifacts/inventory/m5_demo_logistics_scenarios.parquet`
- `artifacts/inventory/m5_demo_lead_time_draws.parquet`
- `artifacts/inventory/m5_demo_inventory_replication_metrics.parquet`
- `artifacts/inventory/m5_demo_inventory_summary.parquet`
- `artifacts/inventory/m5_demo_inventory_daily_trace.parquet`
- `artifacts/inventory/m5_demo_replenishment_recommendations.parquet`
- `artifacts/inventory/m5_demo_inventory_comparison.json`
- `artifacts/inventory/m5_demo_inventory_manifest.json`

Expected demo dimensions:

```text
replication metrics: 20 * 2 * 11 * 50 = 22,000 rows
summary: 20 * 2 * 11 = 440 rows
representative daily trace: 20 * 2 * 11 * 28 = 12,320 rows
recommendations: 20 * 2 * 11 * 4 = 1,760 rows
```

Expected `configs/portfolio.yaml` dimensions:

```text
replication metrics: 300 * 4 * 11 * 20 = 264,000 rows
summary: 300 * 4 * 11 = 13,200 rows
representative daily trace: 300 * 4 * 11 * 28 = 369,600 rows
recommendations: 300 * 4 * 11 * actual review-date count
```

Portfolio inventory artifacts use the `m5_portfolio` prefix and are generated from existing portfolio forecast and interval artifacts. They do not overwrite `m5_demo` inventory outputs and do not use the final holdout.

The manifest records source artifacts, validation cutoffs, final holdout dates, service mode, horizon, replications, review period, target service level, prediction interval level, models, policy/model combinations, row counts, synthetic field definitions, seed strategy, common-random-number confirmation, event order, metric definitions, cost definitions, output paths, warnings, and final-holdout protection.

Constrained optimization outputs are written separately under `artifacts/optimization`:

- `artifacts/optimization/m5_demo_portfolio_constraints.parquet`
- `artifacts/optimization/m5_demo_optimization_decisions.parquet`
- `artifacts/optimization/m5_demo_optimization_run_summary.parquet`
- `artifacts/optimization/m5_demo_optimized_inventory_replication_metrics.parquet`
- `artifacts/optimization/m5_demo_optimized_inventory_summary.parquet`
- `artifacts/optimization/m5_demo_optimized_inventory_daily_trace.parquet`
- `artifacts/optimization/m5_demo_optimization_comparison.json`
- `artifacts/optimization/m5_demo_optimization_manifest.json`

## Design Controls

- Do not modify `data/raw`.
- Do not write generated inventory data under `data/raw` or `data/processed`.
- Validate required source artifact schemas before simulation.
- Use validation windows only; keep final holdout untouched.
- Generate static synthetic attributes deterministically from project seed and `unique_id`.
- Generate cutoff-specific initial inventory from pre-cutoff demand only.
- Use stable SHA-256 seeds rather than Python's built-in hash.
- Use common random lead-time paths across policy/model combinations.
- Keep realized validation demand fixed across replications.
- Do not mix lost-sales and backorder accounting.
- Do not claim synthetic costs or service differences are real merchant impact.
- Run OR-Tools only from the constrained optimization pipeline after forecasting, inventory simulation, and policy-analysis artifacts exist.
