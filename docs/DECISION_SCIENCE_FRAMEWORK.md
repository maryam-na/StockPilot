# Decision Science Framework

## Purpose

StockPilot frames demand forecasting as a B2B replenishment decision problem. The core decision is:

```text
For each item-store and review date, recommend how much to replenish under
uncertain demand, synthetic lead times, service targets, ordering costs,
holding costs, stockout costs, and portfolio constraints.
```

The project is intentionally not just a forecasting benchmark. Forecasts are evaluated both as statistical predictions and as inputs to downstream inventory and constrained-allocation decisions.

## Decision Contract

| Element | Definition |
| --- | --- |
| Decision unit | M5 item-store series |
| Decision cadence | Synthetic periodic review dates aligned to validation and final-holdout windows |
| Forecast horizon | 28 days |
| Primary demand input | Point forecasts and 80% or 95% prediction intervals |
| Candidate action | Replenishment quantity or constrained allocation quantity |
| Service objective | High fulfilled-demand rate under lost-sales semantics |
| Cost objective | Balance holding, ordering, stockout, and purchase-value proxy costs |
| Constraint examples | Synthetic budget, warehouse capacity, supplier capacity, MOQ, and case pack |
| Decision output | Retrospective recommendation artifact, not a live purchase order |

## Objective Hierarchy

The applied-science objective is evaluated in stages:

1. Forecast demand accurately without time-series leakage.
2. Quantify uncertainty with calibrated prediction intervals.
3. Translate forecasts into stochastic lost-sales inventory outcomes.
4. Compare service-cost trade-offs using macro and micro service metrics.
5. Evaluate constrained allocation under synthetic portfolio limits.
6. Preserve final-holdout discipline by avoiding reselection or retuning after target access.

This hierarchy makes the project closer to an operational algorithm than a standalone model leaderboard.

## Offline Metrics and Business KPIs

| Offline metric | Decision meaning | Business KPI it approximates |
| --- | --- | --- |
| WAPE | Portfolio-scale demand forecast error | Planning accuracy |
| Forecast bias | Directional over- or under-forecasting | Excess inventory or stockout pressure |
| Empirical coverage | Whether prediction intervals contain realized demand | Risk calibration |
| Micro fill rate | Total fulfilled demand divided by total demand | Unit-weighted service level |
| Macro fill rate | Mean series-level fill rate | Fairness across SKUs and low-volume items |
| Lost units | Demand not served under lost-sales assumptions | Lost-sales exposure |
| Operating cost | Holding plus ordering plus stockout proxy costs | Scenario-level cost trade-off |
| Deferred units | Demand or replenishment need not allocated under constraints | Constraint pressure |
| Solver status | Whether optimization found an acceptable solution | Operational feasibility |

These are retrospective validation metrics over M5 demand and synthetic logistics scenarios. They are not measured merchant KPIs.

## Synthetic Versus Real Operational Data

M5 provides sales, prices, product identifiers, store identifiers, events, calendar fields, and SNAP indicators. It does not provide:

- on-hand inventory
- open purchase orders
- supplier lead times
- MOQ or case-pack terms
- purchase costs
- holding costs
- stockout costs
- budgets
- warehouse capacities
- planner overrides

StockPilot therefore uses deterministic synthetic logistics and cost assumptions to demonstrate the decision system. In a real B2B deployment, those fields would come from ERP, WMS, purchase-order, supplier, and financial systems. The scientific interpretation should separate M5-observed demand behavior from synthetic operational scenario behavior.

## Human-in-the-Loop Workflow

A practical B2B replenishment workflow would keep planners in the loop:

1. The batch run produces forecasts, uncertainty bands, recommended order quantities, and constraint reason codes.
2. The planner reviews high-risk SKUs, low-service items, budget-constrained items, and large order changes.
3. The planner may approve, reduce, increase, defer, or reject recommendations.
4. Overrides are logged with reason codes such as promotion, supplier issue, display commitment, data quality concern, or strategic stock build.
5. Override data becomes future model and policy evaluation evidence, not an immediate final-holdout tuning signal.

The system should refuse or flag recommendations when required artifacts are missing, checksums change, interval coverage is materially degraded, or synthetic assumptions are being misread as real operations.

## Offline-to-Online Evaluation Plan

A production pilot should use staged evaluation:

| Stage | Goal | Example checks |
| --- | --- | --- |
| Backtest | Validate historical behavior before launch | WAPE, coverage, fill rate, cost, lost units |
| Shadow mode | Run recommendations without acting on them | planner comparison, override reasons, exception volume |
| Limited pilot | Use recommendations for a bounded subset | realized service level, excess inventory, stockout events |
| Monitoring | Detect degradation after deployment | bias drift, demand drift, coverage drift, service degradation |

The final holdout remains an offline scientific assessment. It should not be reused as a tuning set after the fact.

## Monitoring Signals

Production monitoring should track:

- raw-file or upstream-feed freshness
- schema and checksum changes
- missing or stale prices
- demand distribution drift by store, department, and volume segment
- intermittent-demand mix changes
- forecast bias drift
- WAPE and revenue-weighted WAPE drift
- prediction-interval coverage drift
- fill-rate degradation
- lost-unit spikes
- cost-ratio sensitivity
- solver infeasibility or timeout rates
- planner override rate and override reason mix

These monitoring signals connect model quality to operational quality.

## Optimization Interpretation

The OR-Tools phase is a constrained allocation experiment. It answers:

```text
Given a source replenishment proposal and synthetic portfolio constraints,
which item-store quantities should be allocated now, and which quantities
must be deferred?
```

The optimization objective minimizes a forecast-derived allocation proxy under synthetic constraints. Deferred units indicate unmet allocation need under the configured budget or capacity scenario. They are not observed customer backorders and should not be described as realized lost sales.

The constrained optimization experiment is separate from the selected probabilistic inventory policy. It is included to demonstrate how forecast-derived decisions can be adjusted under shared B2B constraints.

## Selection Regret and Next Experiment

The locked final holdout showed that `autoets_7` achieved better WAPE than the selected `lightgbm_global` primary model. That selection regret is retained rather than repaired because the model choice was locked before target access.

A second authorized experiment could investigate:

- whether simpler statistical models are more robust for sparse or intermittent series
- whether LightGBM needs stronger intermittent-demand features
- whether model selection should be segmented by demand-volume class
- whether service-multiplier selection should optimize a cost-constrained target instead of a single global threshold

Those questions belong to a future experiment, not to the completed final-holdout result.

## Scale and Deployment Path

The current project uses a locked 300-series portfolio for reviewable local execution. A larger B2B implementation would partition jobs by customer, store, category, department, validation cutoff, or forecast origin; persist intermediate Parquet datasets; and aggregate metrics after independent batch jobs complete.

The core design is already compatible with this direction because it uses project-relative artifact paths, manifests, schema checks, deterministic seeds, and explicit stage boundaries.

## Non-Goals

- no live merchant deployment
- no automatic purchase-order submission
- no real-time inference endpoint
- no claimed measured business savings
- no final-holdout-driven retuning
- no claim that synthetic logistics fields are observed M5 variables

