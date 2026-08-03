# Batch Service Design

## Purpose

StockPilot is designed as artifact-driven batch decision support for retail forecasting and replenishment analysis. The production boundary is a scheduled batch workflow that validates inputs, writes versioned artifacts, and serves those artifacts through Streamlit. It is not a real-time ordering service and does not mutate the locked final-holdout experiment.

## Service Boundary

| Layer | Responsibility | Inputs | Outputs |
| --- | --- | --- | --- |
| Data preparation | Validate immutable M5 raw files and build item-store panels | `data/raw/*.csv`, configuration | `data/processed/*.parquet`, data-quality manifests |
| Forecast validation | Run leakage-safe rolling-origin model evaluation | prepared panels, validation configuration | forecast and metric artifacts under `artifacts/forecasts` and `artifacts/evaluations` |
| Interval calibration | Calibrate prediction intervals from historical validation residuals | validation forecasts and residuals | interval metrics and probabilistic forecast artifacts |
| Inventory simulation | Evaluate synthetic lost-sales policies with common random numbers | forecast artifacts, synthetic logistics scenarios | inventory traces, summaries, service-cost analyses |
| Optimization | Solve artifact-consuming constrained allocation scenarios | forecast and inventory artifacts, synthetic constraints | optimization decisions and scenario summaries |
| Presentation | Load completed artifacts only | generated artifacts | Streamlit decision-support pages |

## Batch Contract

Each batch stage should be invoked with an explicit configuration file and should write only to `data/processed` or `artifacts`. Stage outputs are treated as immutable inputs to downstream stages once they are selected for validation or final reporting.

Required operational properties:

- deterministic seeds for sampling, lead-time paths, and Monte Carlo-style replications
- project-relative paths in manifests
- raw-file size and SHA-256 metadata
- idempotent artifact writes or atomic replacement of complete outputs
- schema validation before downstream stages consume artifacts
- failure states that do not silently produce partial business-facing reports

## CI/CD Boundary

The CI workflow checks formatting, linting, type safety, unit/integration tests, and generated documentation consistency. It intentionally does not run expensive scientific pipelines, portfolio backtests, inventory simulation, optimization, or the locked final-holdout evaluation.

The Docker image packages the Streamlit artifact viewer and precomputed artifact layer. It excludes `data/raw` from the build context and should not be used as proof that raw M5 data is redistributed.

## Failure Handling

A production batch run should fail closed when required artifacts, schema columns, checksums, or leakage guards do not match expectations. Partial artifacts should remain internal until a manifest marks the stage complete. Final-holdout results require explicit authorization and should never be refreshed by CI, container startup, or ordinary app access.

## Scaling Notes

The current local project uses a locked 300-series portfolio for reviewable execution on a normal laptop. A larger production batch design would split by store, department, or item partition; persist intermediate Parquet datasets; and run independent validation windows as isolated jobs before aggregating metrics.

## Non-Goals

- no live merchant deployment
- no automatic purchase-order submission
- no online feature store
- no real-time inference endpoint
- no holdout-driven model reselection
- no claimed measured business savings

