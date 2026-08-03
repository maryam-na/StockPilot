# Synthetic Logistics

## Scope

M5 does not include inventory positions, supplier lead times, order constraints, holding costs, stockout penalties, fixed ordering costs, purchase costs, lost sales, or backorders. StockPilot therefore creates deterministic synthetic logistics variables for validation scenario analysis only.

These values are not observed merchant operations data and must not be described as real supplier or inventory facts.

## Implemented Fields

| Field | Meaning |
| --- | --- |
| `lead_time_mean_days` | Synthetic average supplier lead time |
| `lead_time_std_days` | Synthetic supplier lead-time variability |
| `initial_on_hand` | Synthetic starting on-hand inventory at the validation cutoff |
| `initial_units_on_order` | Synthetic open purchase-order units at the validation cutoff |
| `initial_backorders` | Always zero for implemented lost-sales mode |
| `holding_cost_per_unit_day` | Synthetic daily carrying cost per unit |
| `stockout_cost_per_unit` | Synthetic lost-unit penalty |
| `fixed_order_cost` | Synthetic fixed cost when an order is placed |
| `purchase_cost_per_unit` | Synthetic purchase cost using an origin-safe price base and multiplier |
| `minimum_order_quantity` | Synthetic supplier MOQ |
| `case_pack_size` | Synthetic order multiple |
| `supplier_capacity_per_order` | Synthetic supplier cap per order |
| `review_period_days` | Periodic review cadence |
| `target_service_level` | Historical-policy safety-stock input |

## Generation Rules

Static synthetic attributes are deterministic for a project seed and `unique_id`. Stable SHA-256-derived seeds are used; Python's built-in `hash()` is not used.

Default synthetic ranges:

- Lead-time mean: 3 to 10 days.
- Lead-time standard deviation: 0.5 to 3 days.
- Holding cost: 0.005 to 0.03 per unit per day.
- Stockout cost: 1 to 8 per lost unit.
- Fixed order cost: 5 to 40 per order.
- Purchase cost multiplier: 0.45 to 0.75 times an origin-safe historical price base.
- Case pack choices: 1, 2, 4, 6, or 12 units.
- MOQ multipliers: 1, 2, or 3 case packs.
- Supplier capacity multiplier: 2 to 8 times protection-period demand, rounded to case pack and constrained to be positive.

Initial inventory is generated per `unique_id` and cutoff using only history at or before the cutoff. The default lookback is 56 days.

```text
protection_period = lead_time_mean_days + review_period_days
initial_on_hand =
  ceil(trailing_mean_demand * protection_period)
  rounded upward to case pack
```

Initial units on order are usually zero under a deterministic low-probability open-order scenario. Initial backorders are zero because the implemented service mode is lost sales.

## Lead-Time Draws

Supplier lead times are stochastic positive integers generated for every:

- `unique_id`
- cutoff
- replication
- review event

Common random numbers are used across policies and models. The lead-time draw artifact intentionally has no `policy` or `forecast_model` columns.

Actual validation demand is fixed across replications. In the current simulator, supplier lead-time variation is the only stochastic driver.

## Exclusions

The current synthetic logistics generator does not implement these behaviors directly:

- Backorder mode.
- Returns.
- Live replenishment orders.
- Measured business-impact claims.

Purchasing budgets, warehouse-capacity allocation, cross-SKU optimization, and OR-Tools are implemented only in the downstream constrained optimization phase, using the generated logistics scenarios as read-only inputs.
