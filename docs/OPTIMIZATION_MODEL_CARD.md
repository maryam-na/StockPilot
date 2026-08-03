# Optimization Model Card

## Model Identity

- Name: StockPilot constrained replenishment optimizer
- Solver: Google OR-Tools CP-SAT
- Implemented solver mode: `cp_sat`
- Scenario type: synthetic validation and final-holdout allocation backtest
- Output root: `artifacts/optimization`

## Intended Use

The optimizer allocates replenishment quantities across selected SKUs in a store under synthetic shared purchasing-budget and unit-capacity constraints. It is intended for local applied-science demonstration, validation-method review, and synthetic service-cost trade-off analysis.

It is not intended for live purchase-order execution, supplier negotiation, financial planning, or claims about real merchant outcomes.

## Inputs

Required existing artifacts:

- probabilistic forecast rows,
- synthetic logistics scenarios,
- common lead-time draws,
- inventory manifest,
- service-cost policy-analysis artifacts.

The optimizer does not use raw M5 files directly and does not rerun forecasting models. It validates schemas before execution and fails clearly for missing artifacts or final-holdout leakage.

## Output Artifacts

- `m5_demo_portfolio_constraints.parquet`
- `m5_demo_optimization_decisions.parquet`
- `m5_demo_optimization_run_summary.parquet`
- `m5_demo_optimized_inventory_replication_metrics.parquet`
- `m5_demo_optimized_inventory_summary.parquet`
- `m5_demo_optimized_inventory_daily_trace.parquet`
- `m5_demo_optimization_comparison.json`
- `m5_demo_optimization_manifest.json`

The representative portfolio configuration writes the same artifact family with the `m5_portfolio` prefix. It is a validation-scenario portfolio run and does not overwrite the demo outputs.

The locked final-holdout evaluation writes final optimization artifacts under `artifacts/final_evaluation` with the `m5_final` prefix. Those artifacts are a separate `point_forecast / lightgbm_global` allocation experiment and are not a constrained version of the selected probabilistic sensitivity inventory policy.

All output paths stored in manifests are project-relative. No generated optimization data is written to `data/raw` or `data/processed`.

## Decision Unit

One shared model is solved per:

- store,
- validation cutoff,
- simulation replication,
- review date,
- source policy/model combination,
- constraint scenario.

All SKUs in the store at that review event are included in one solver model. The implementation must not optimize each SKU independently.

## Objective

The objective minimizes forecast-derived target shortfall, target excess, fixed ordering cost, and an optional purchase-value term. The default purchase-value weight is zero because purchase value is already constrained by budget.

Target shortfall is an inventory-target proxy. It is not realized lost sales, and objective values should not be interpreted as realized operating cost.

## Constraints

Shared constraints:

- purchasing budget,
- effective unit capacity.

SKU constraints:

- case-pack multiples,
- minimum order quantity when active,
- supplier capacity per order.

The effective unit capacity is:

```text
min(receiving_capacity, warehouse_capacity_units - current_on_hand - current_units_on_order)
```

This is a conservative unit-count simplification, not a warehouse volume, dimension, location, or arrival-date-capacity model.

## Solver Configuration

Deterministic defaults:

- one search worker,
- configured random seed,
- finite time limit,
- integer-scaled cost coefficients.

The manifest records OR-Tools version, solver type, random seed, search-worker count, time limit, cost scale, status counts, optimal count, feasible count, budget-binding count, and capacity-binding count.

## Source Policy/Model Defaults

- `historical_average / historical_benchmark`
- `point_forecast / lightgbm_global`
- `probabilistic_forecast / lightgbm_global`

Configured combinations are validated against implemented inventory policy/model combinations. They are not selected or changed using final-holdout results.

## Constraint Scenario Defaults

- `nonbinding`: budget ratio `2.0`, receiving-capacity ratio `2.0`
- `balanced`: budget ratio `0.80`, receiving-capacity ratio `0.80`
- `tight`: budget ratio `0.55`, receiving-capacity ratio `0.60`

The same scenario constraint amounts are used across source policy/model combinations for a given store, cutoff, replication, review date, and scenario.

## Evaluation

The optimized simulation uses:

- the same validation demand paths,
- the same lead-time paths,
- the same logistics scenarios,
- the same random seed,
- the same event order

as the unconstrained simulator.

Actual validation demand is used only after optimizer decisions are made. It is not used to build target gaps, objective coefficients, shared constraints, or allocation priorities.

Metrics include macro fill rate, micro fill rate, lost units, cycle service level, average inventory, holding cost, stockout cost, ordering cost, total operating cost, purchase value, number of orders, total ordered units, budget utilization, capacity utilization, deferred units, and Pareto-efficient combinations.

Micro fill rate is calculated from aggregate components, not by averaging series fill rates.

## Final Holdout Optimization Results

Final holdout optimization used the locked `point_forecast / lightgbm_global` source and synthetic `balanced`, `nonbinding`, and `tight` constraint scenarios.

| Scenario | Micro fill | Macro fill | Operating cost | Lost units | Deferred units | Purchase value |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `balanced` | 76.16% | 79.77% | 279,302.98 | 42,731 | 50,773 | 113,675.95 |
| `nonbinding` | 76.77% | 80.34% | 277,043.10 | 41,627 | 47,672 | 115,845.25 |
| `tight` | 74.48% | 78.46% | 284,763.97 | 45,731 | 59,564 | 111,709.92 |

Solver status summary: `OPTIMAL = 720`.

## Reason Codes

Supported decision reason codes:

- `no_replenishment_need`
- `fully_allocated`
- `partially_allocated_budget_binding`
- `partially_allocated_capacity_binding`
- `partially_allocated_supplier_capacity`
- `deferred_due_to_low_relative_priority`
- `below_moq_not_selected`
- `rounded_to_case_pack`
- `solver_feasible_not_optimal`
- `unavailable_input`

These are heuristic explanations from solver outputs and constraint utilization. They are not dual prices or marginal values because CP-SAT does not provide linear-programming duals.

## Validation Controls

- Final holdout is excluded before optimization begins.
- Forecast target dates must be before the final holdout.
- The inventory manifest must confirm final-holdout protection.
- Solver workers must equal one for deterministic demo execution.
- Unsupported solver names and source combinations fail configuration validation.
- FEASIBLE status is accepted with a warning; INFEASIBLE, MODEL_INVALID, and UNKNOWN fail clearly.
- Row-count contracts are checked before artifact publication.
- Deterministic reruns compare constraints, decisions, statuses, objectives, optimized outcomes, and dimensions.

## Known Limitations

- Synthetic budgets and capacities are not observed M5 data.
- Cost ratios are synthetic assumptions, not measured retailer economics.
- The unit-capacity constraint is coarse.
- The objective optimizes a forecast-derived target proxy, not realized validation demand.
- Validation-period and final-holdout outcomes are retrospective synthetic-scenario evaluations.
- Streamlit displays precomputed artifacts only; it does not solve optimization models on rerun.
- No OR-Tools routing, mixed-integer cost-to-serve network model, cloud deployment, external API, LLM agent, returns forecasting, or backorder optimization is implemented.
