# Optimization Method

## Scope

The constrained optimization phase implements portfolio-level replenishment allocation for synthetic validation scenarios. It uses Google OR-Tools CP-SAT and writes generated outputs only under `artifacts/optimization`.

The phase consumes existing artifacts:

- `artifacts/forecasts/m5_demo_probabilistic_backtest.parquet`
- `artifacts/inventory/m5_demo_logistics_scenarios.parquet`
- `artifacts/inventory/m5_demo_lead_time_draws.parquet`
- `artifacts/inventory/m5_demo_inventory_manifest.json`
- `artifacts/inventory/m5_demo_inventory_micro_macro_metrics.parquet`
- `artifacts/inventory/m5_demo_service_target_analysis.parquet`
- `artifacts/inventory/m5_demo_pareto_frontier.parquet`
- `artifacts/inventory/m5_demo_policy_sensitivity.parquet`
- `artifacts/inventory/m5_demo_policy_analysis.json`

It does not rerun forecasting models, tune model selection, run final-holdout evaluation, call external APIs, or solve inside Streamlit.

## Optimization Unit

One solver model is created for each:

- `store_id`
- validation cutoff
- simulation replication
- review date
- source policy
- source forecast model
- constraint scenario

All selected SKUs in that store and review event are optimized jointly. The implementation groups by `store_id`, so the current single-store demo supports later multi-store inputs without changing the optimization unit.

## Source Policy/Model Combinations

Default configurable source combinations:

- `historical_average / historical_benchmark`
- `point_forecast / lightgbm_global`
- `probabilistic_forecast / lightgbm_global`

The pipeline validates that configured combinations exist in the inventory implementation. They are not automatically changed based on final-holdout results.

## Synthetic Constraint Scenarios

Default scenarios:

| Scenario | `review_budget_ratio` | `receiving_capacity_ratio` |
| --- | ---: | ---: |
| `nonbinding` | 2.0 | 2.0 |
| `balanced` | 0.80 | 0.80 |
| `tight` | 0.55 | 0.60 |

For each store, cutoff, replication, review date, and scenario, constraints are generated once from the historical-average benchmark's unconstrained valid proposals and then shared across source policy/model combinations.

```text
reference_purchase_value =
  sum(unconstrained_order_quantity_i * purchase_cost_per_unit_i)

reference_order_units =
  sum(unconstrained_order_quantity_i)

review_budget =
  max(minimum_review_budget, reference_purchase_value * review_budget_ratio)

receiving_capacity =
  max(minimum_receiving_capacity_units, ceil(reference_order_units * receiving_capacity_ratio))

available_storage_capacity =
  max(0, warehouse_capacity_units - current_total_on_hand - current_total_units_on_order)

effective_unit_capacity =
  min(receiving_capacity, available_storage_capacity)
```

Warehouse capacity is a conservative unit-count approximation. It does not model item volume, dimensions, locations, dock schedules, or arrival-date-specific storage.

## Decision Variables

For each SKU `i`:

- `pack_count_i`: nonnegative integer
- `order_active_i`: binary
- `target_shortfall_i`: nonnegative integer
- `target_excess_i`: nonnegative integer

Order quantity is represented as:

```text
order_quantity_i = pack_count_i * case_pack_size_i
```

The target gap is forecast-derived:

```text
target_gap_i =
  max(0, order_up_to_level_i - inventory_position_i)
```

Actual validation demand is not used to calculate target gaps.

## Constraints

MOQ:

```text
minimum_pack_count_i = ceil(minimum_order_quantity_i / case_pack_size_i)
pack_count_i >= minimum_pack_count_i * order_active_i
pack_count_i <= maximum_pack_count_i * order_active_i
```

Supplier capacity:

```text
maximum_pack_count_i = floor(supplier_capacity_per_order_i / case_pack_size_i)
```

Shared budget:

```text
sum(purchase_cost_per_unit_i * order_quantity_i) <= review_budget
```

Shared unit capacity:

```text
sum(order_quantity_i) <= effective_unit_capacity
```

Target shortfall and excess:

```text
target_shortfall_i >= target_gap_i - order_quantity_i
target_shortfall_i >= 0

target_excess_i >= order_quantity_i - target_gap_i
target_excess_i >= 0
```

## Objective

The CP-SAT model minimizes:

```text
sum_i (
  target_shortfall_i * stockout_cost_per_unit_i * urgency_multiplier_i
  + target_excess_i * holding_cost_per_unit_day_i * protection_period_days_i
  + order_active_i * fixed_order_cost_i
  + order_quantity_i * purchase_cost_per_unit_i * purchase_value_objective_weight
)
```

The default `purchase_value_objective_weight` is `0.0` because purchase value is already constrained through budget. Target shortfall is an uncertainty-aware inventory-target proxy. It is not realized lost sales, and minimizing it does not guarantee the lowest realized validation operating cost.

## Urgency Multiplier

When enabled:

```text
urgency_multiplier =
  1 + max(0, review_period_days - expected_days_until_stockout) / review_period_days
```

The multiplier is bounded between `1.0` and `2.0`. Expected days until stockout is forecast-derived only. If it cannot be calculated, the multiplier falls back to `1.0`, and the decision row records `urgency_fallback_used = true`.

## Integer Scaling

CP-SAT uses integer coefficients. Monetary objective coefficients and budget values are rounded after multiplying by `cost_scale`, which defaults to `10000`. The pipeline:

- preserves unscaled coefficients in output diagnostics,
- records the scaling rule in the manifest,
- rejects nonfinite or negative objective coefficients,
- rejects coefficients that exceed the configured overflow guard.

## Solver Configuration

The implemented solver is `cp_sat`. Deterministic settings:

- one search worker,
- configured project random seed,
- finite time limit,
- integer-scaled objective coefficients.

The manifest records OR-Tools version, solver type, worker count, random seed, time limit, and cost scale.

Accepted statuses:

- `OPTIMAL`
- `FEASIBLE` with a warning

Rejected statuses:

- `INFEASIBLE`
- `MODEL_INVALID`
- `UNKNOWN`

Zero orders are allowed, so normal demo models should remain feasible.

## Optimized Simulation

After each solver decision, optimized orders are placed with the same lead-time paths used by the unconstrained simulator. Daily order:

1. Receive scheduled arrivals.
2. On review days, calculate unconstrained proposals.
3. Solve one shared portfolio model.
4. Place optimized SKU orders.
5. Realize validation demand.
6. Fulfill demand independently per SKU.
7. Record lost sales and daily costs.
8. Carry on-hand inventory and open orders forward.

Actual validation demand is used only after solver decisions have been made. The optimizer input rows record `optimizer_input_actual_demand_used = false`.

## Metrics and Comparisons

Solver-run metrics include budget utilization, capacity utilization, allocation rate, deferred-unit rate, activated-order count, fully allocated SKU count, partially allocated SKU count, zero-allocation SKU count, supplier-capacity constrained units, objective value, solve time, status, nonbinding exact-match rate, and total absolute order-quantity difference.

Optimized inventory metrics include micro fill rate, macro fill rate, lost units, cycle service level, average inventory, holding cost, stockout cost, ordering cost, total operating cost, purchase value, number of orders, and total ordered units.

Micro fill rate is calculated from aggregate components:

```text
sum(fulfilled_demand) / sum(total_demand)
```

It is not calculated by averaging series-level fill rates.

Pareto frontiers mark dominated and non-dominated combinations for:

- micro fill rate versus total operating cost,
- micro fill rate versus purchase value,
- lost units versus total operating cost,
- total deferred units versus operating cost.

## Artifacts

Generated demo artifacts:

- `artifacts/optimization/m5_demo_portfolio_constraints.parquet`
- `artifacts/optimization/m5_demo_optimization_decisions.parquet`
- `artifacts/optimization/m5_demo_optimization_run_summary.parquet`
- `artifacts/optimization/m5_demo_optimized_inventory_replication_metrics.parquet`
- `artifacts/optimization/m5_demo_optimized_inventory_summary.parquet`
- `artifacts/optimization/m5_demo_optimized_inventory_daily_trace.parquet`
- `artifacts/optimization/m5_demo_optimization_comparison.json`
- `artifacts/optimization/m5_demo_optimization_manifest.json`

Expected `configs/demo.yaml` dimensions:

```text
portfolio constraints: 1,200
optimization decisions: 72,000
optimization run summary: 3,600
optimized inventory replication metrics: 18,000
optimized inventory summary: 360
optimized representative daily trace: 10,080
```

Expected `configs/portfolio.yaml` dimensions:

```text
optimization decisions: 864,000
optimization run summary: 8,640
optimized inventory replication metrics: 216,000
optimized inventory summary: 10,800
optimized representative daily trace: 302,400
```

Those counts derive from 300 series, 4 validation cutoffs, 3 configured source policy/model combinations, 20 replications, 4 review dates, 3 stores, and 3 synthetic constraint scenarios. The portfolio optimization run uses the `m5_portfolio` prefix, consumes precomputed portfolio forecasting, inventory, and policy-analysis artifacts, and does not rerun forecasting models or evaluate the final holdout.

The manifest stores project-relative paths only. It records expected and actual row counts, final-holdout protection, common-random-number confirmation, synthetic warnings, objective definition, solver settings, and nonbinding exact-match diagnostics.

## Limitations

- Budgets and capacities are synthetic.
- Unit capacity is not a physical warehouse model.
- Target shortfall is a forecast-derived proxy, not actual lost demand.
- FEASIBLE solver status is accepted but not proven optimal.
- Validation optimization artifacts are validation backtests; final-holdout optimization results live only under `artifacts/final_evaluation`.
- Results are not real merchant recommendations, live orders, or measured business impact.
