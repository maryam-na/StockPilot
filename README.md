# StockPilot

I built StockPilot as an end-to-end retail forecasting and inventory decision-support project on the public M5 Forecasting competition data. The goal is practical: estimate uncertain item-store demand over the next 28 days, evaluate service and cost trade-offs, and show how replenishment decisions change when budget and capacity constraints enter the picture.

The observed data are the M5 sales, calendar, and price files. Inventory positions, supplier lead times, purchase costs, stockout costs, budgets, and warehouse capacity are transparent synthetic scenario inputs because M5 does not contain those operational fields. StockPilot is a rigorous offline decision system for applied-science review; it demonstrates decision logic rather than measured merchant savings.

![StockPilot executive overview](docs/screenshots/executive_overview.png)

## Business Problem

Retail planners need to decide what to replenish, when to replenish, and how much to buy while demand uncertainty, price, service risk, cash, and capacity interact. StockPilot connects leakage-safe forecasting to probabilistic intervals, lost-sales inventory simulation, service-cost analysis, and constrained allocation.

The decision contract is described in [docs/DECISION_SCIENCE_FRAMEWORK.md](docs/DECISION_SCIENCE_FRAMEWORK.md): forecast outputs become replenishment recommendations, service-risk diagnostics, constraint stress tests, and planner-review signals.

## What I Built

StockPilot is a source-controlled Python package with batch pipelines, artifact manifests, automated tests, and a Streamlit viewer. The workflow runs from immutable M5 raw files through prepared panels, rolling validation, uncertainty evaluation, inventory simulation, allocation experiments, and a locked final temporal holdout.

## Key Capabilities

- Leakage-safe 28-day rolling-origin validation over a default 300-series item-store portfolio.
- Seasonal-naive baselines, AutoETS, and a global LightGBM forecasting model.
- Split-conformal 80% and 95% prediction intervals, reported as prediction intervals for future demand outcomes.
- Synthetic lost-sales inventory simulation with common random numbers for service-cost comparisons.
- Pareto and target-attainment analysis for macro fill rate, micro fill rate, lost units, and operating cost.
- OR-Tools constrained allocation experiment plus a multipage Streamlit decision-support interface over saved artifacts.

## Final Holdout Findings

<!-- STOCKPILOT:FINAL_METRICS:START -->
The final evaluation used 300 locked item-store series. Training ended on `2016-04-24`; the final holdout was `2016-04-25` through `2016-05-22`. The primary model, benchmark, fallback, inventory policy, interval method, service multiplier, and optimization source were locked before holdout target access.

### Forecast Accuracy

| Model | Holdout WAPE | MAE | RMSE | Forecast bias | Revenue-weighted WAPE |
| --- | ---: | ---: | ---: | ---: | ---: |
| `autoets_7` | 82.11% | 0.875967 | 1.623017 | -13.55% | 89.49% |
| `lightgbm_global` | 83.06% | 0.886100 | 1.625475 | -15.88% | 89.92% |
| `seasonal_naive_7` | 97.12% | 1.036071 | 2.005736 | -16.75% | 103.95% |

`lightgbm_global` was the locked primary model. `autoets_7` had the best final-holdout WAPE, and the selection was not changed afterward.

### Inventory Policy Result

| Selected policy | Interval | Multiplier | Validation micro fill | Holdout micro fill | Target | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `probabilistic_forecast_sensitivity / lightgbm_global` | 0.95 | 0.50 | 95.36% | 92.64% | 95% | missed |

Macro fill rate is the mean of series-level fill rates; micro fill rate is total fulfilled demand divided by total demand.

### Constraint Stress Test

The OR-Tools experiment uses `point_forecast / lightgbm_global` and scenarios `balanced`, `nonbinding`, `tight`. This is a constraint stress test rather than the recommended inventory policy; its purpose is to show how shared budget and capacity restrictions force prioritization across SKUs.

Detailed evaluation tables and methodological definitions are available in `docs/FINAL_HOLDOUT_RESULTS.md`, `docs/MODEL_CARD.md`, `docs/INVENTORY_POLICY_CARD.md`, and `docs/OPTIMIZATION_MODEL_CARD.md`.

## What Did Not Generalize As Expected?

`autoets_7` achieved better final-holdout WAPE than the locked `lightgbm_global` primary model. The selected inventory policy reached 92.64% holdout micro fill against a locked 95% target. No post-holdout model reselection, retuning, interval recalibration, service-multiplier change, or policy replacement was performed.

The scientific takeaway is that the untouched temporal holdout revealed selection regret and a service shortfall that validation did not fully anticipate.
<!-- STOCKPILOT:FINAL_METRICS:END -->

![Final holdout results page](docs/screenshots/final_holdout_results.png)

## Architecture

```mermaid
flowchart LR
  raw["M5 raw CSV files"] --> panel["prepared item-store panel"]
  panel --> validation["rolling-origin validation"]
  validation --> models["seasonal naive, AutoETS, LightGBM"]
  models --> intervals["conformal prediction intervals"]
  intervals --> inventory["lost-sales inventory simulation"]
  inventory --> tradeoff["service-cost trade-off"]
  tradeoff --> optimization["constraint stress test"]
  optimization --> holdout["locked final holdout"]
  holdout --> app["Streamlit artifact viewer"]
```

## Methodology

The forecasting design uses four rolling-origin validation windows and one untouched 28-day final holdout. There is no random split. Demand-derived lag and rolling features are shifted so target-day demand is unavailable to the model. M5 calendar, event, and SNAP fields are treated as known in advance. LightGBM uses a carried-forward price scenario; realized target-period prices are not used as model inputs.

Model and policy selection used validation artifacts only. The final lock selected `lightgbm_global` as the primary model, `seasonal_naive_7` as the benchmark, and `autoets_7` as the statistical fallback. The selected inventory policy was the lowest validation operating-cost sensitivity combination with `micro_fill_rate >= 0.95`: `probabilistic_forecast_sensitivity / lightgbm_global`, 95% interval family, service multiplier `0.50`.

The service multiplier is an operational interpolation between point-forecast protection demand and upper-interval protection demand. It does not create conformal coverage.

![Forecast explorer page](docs/screenshots/forecast_explorer.png)

## Streamlit Application

The Streamlit app is a presentation layer over completed artifacts. It has pages for the executive overview, forecast exploration, model evaluation, uncertainty, inventory simulation, service-cost trade-offs, replenishment recommendations, constrained optimization, final holdout results, and data methodology.

Pages do not fit models, calibrate intervals, run simulations, call OR-Tools, mutate artifacts, or expose hidden holdout information beyond completed result artifacts.

![Service-cost trade-off page](docs/screenshots/service_cost_tradeoff.png)

## Reproducibility

The final evaluation records a locked configuration SHA-256 of `cd0e6757b37cc4c5bbda536da5370e3521d175f6fa42a28752e4407fdc1dc111` and a locked-series checksum of `ac364a1f684a9e35234704d8191857032b7e02b9061e9addd474aee57f0861ec`. Raw-file checksums, validation-artifact hashes, and release-critical artifact checks are stored in `artifacts/final_evaluation/` and `artifacts/release/m5_release_manifest.json` rather than duplicated here.

The first authorized final-holdout execution accessed targets but failed before writing usable result artifacts because of a report-assembly schema mismatch. One explicitly authorized recovery execution completed successfully. No model, feature, policy, interval, inventory, synthetic-scenario, or optimization settings changed between attempts.

## Quickstart

For a clean source checkout:

```bash
uv sync --all-groups
make validate
```

After placing the M5 raw CSV files under `data/raw`, build the small demo prepared-data artifacts:

```bash
make prepare-demo
```

If the artifact bundle is present locally, run the dashboard:

```bash
make app
```

Release documentation checks depend on the final and portfolio artifact bundle:

```bash
make docs-metrics
make release-audit
```

To run the Streamlit artifact viewer in a container after artifacts are present:

```bash
docker build -t stockpilot:local .
docker run --rm -p 8501:8501 stockpilot:local
```

The Docker build excludes `data/raw`; raw M5 files are not packaged into the image.

## Repository Structure

```text
.github/workflows/       CI workflow for quality checks
Dockerfile               Container packaging for the Streamlit artifact viewer
configs/                 Configuration files, including the locked final config
data/raw/                Immutable M5 CSV inputs
data/processed/          Generated prepared panels and manifests
artifacts/               Generated forecasts, metrics, simulations, and manifests
docs/                    Methodology, model cards, release notes, and interview material
src/stockpilot/          Production package and Streamlit app
tests/                   Deterministic unit and integration tests
```

## Data Source

StockPilot uses the public [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) competition dataset:

- `data/raw/calendar.csv`
- `data/raw/sell_prices.csv`
- `data/raw/sales_train_evaluation.csv`

Treat `data/raw` as immutable input. Generated data belongs in `data/processed` or `artifacts`.

## Documentation Map

- [Final holdout results](docs/FINAL_HOLDOUT_RESULTS.md)
- [Methodology](docs/METHODOLOGY.md)
- [Model card](docs/MODEL_CARD.md)
- [Uncertainty method](docs/UNCERTAINTY_METHOD.md)
- [Inventory design](docs/INVENTORY_DESIGN.md)
- [Inventory policy card](docs/INVENTORY_POLICY_CARD.md)
- [Optimization method](docs/OPTIMIZATION_METHOD.md)
- [Optimization model card](docs/OPTIMIZATION_MODEL_CARD.md)
- [Service design](docs/SERVICE_DESIGN.md)
- [Release checklist](docs/RELEASE_CHECKLIST.md)

## Scope and Interpretation

StockPilot focuses on applied-science and decision-system discipline: temporal validation, probabilistic forecasting, synthetic inventory simulation, constrained allocation, artifact governance, and a Streamlit interface. The final holdout is one locked temporal assessment over a 300-series portfolio, useful for showing generalization behavior, selection regret, and service-risk movement after choices are frozen.

The optimization work is a constraint stress test using synthetic budget and capacity assumptions. It is intentionally separate from the selected probabilistic inventory policy and should not be interpreted as a real-world profit or savings estimate.
