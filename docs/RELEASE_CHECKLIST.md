# Release Checklist

## Scope

This checklist covers the portfolio-release and presentation audit. It does not authorize rerunning forecasting, interval calibration, inventory simulation, sensitivity analysis, optimization, or final-holdout evaluation.

## Checks

| Check | Status | Evidence |
| --- | --- | --- |
| No secrets in public-facing files | Pass | No credentials are required by the local project; final release manifest records quality checks. |
| No absolute user paths in public-facing files | Pass | Documentation and manifests use project-relative paths. |
| No raw M5 data duplicated outside `data/raw` | Pass | Generated data remains under `data/processed` and `artifacts`; docs contain metadata and aggregate metrics only. |
| Raw files immutable | Pass | Final manifest records raw checksums and `raw_data_modified = false`. |
| Final-holdout pipeline cannot rerun accidentally | Pass | No ordinary Makefile target runs final evaluation; `docs/FINAL_EVALUATION_PLAN.md` labels the command as historical/controlled. |
| Recovery audit remains intact | Pass | Attempt-1 archives, recovery readiness, recovery authorization, and final run state remain under `artifacts/final_evaluation`. |
| Decision-science framing is explicit | Pass | `docs/DECISION_SCIENCE_FRAMEWORK.md` defines the replenishment decision contract, offline-to-online evaluation plan, monitoring signals, planner workflow, synthetic-data boundary, and selection-regret narrative. |
| Metric tables generated from artifacts | Pass | `make docs-metrics` regenerates README and final-doc metric blocks from `artifacts/final_evaluation` and `artifacts/inventory`; `make release-audit` checks that those blocks are current when the artifact bundle is present. |
| CI and container boundaries are non-scientific | Pass | GitHub Actions runs source quality checks on a clean checkout and skips artifact-generated documentation checks when release artifacts are absent; Docker packages the Streamlit artifact viewer and excludes `data/raw`. |
| Streamlit starts without model fitting | Pass | Streamlit started on localhost and all ten registered page URLs returned HTTP 200. Page modules import artifact loaders and plotting utilities, not pipeline or solver modules. |
| Artifact links resolve | Pass | `make release-audit` validates required artifacts, lightweight schemas, project-relative manifest paths, raw checksums, and locked validation hashes, then writes `artifacts/release/m5_release_manifest.json`. |
| No unsupported causal or business-impact claims | Pass | Docs state that inventory, costs, and constraints are synthetic and no real savings are claimed. |

## Large JSON Artifact Audit

Inspected inventory comparison JSON artifacts:

| Artifact | Size | Treatment |
| --- | ---: | --- |
| `artifacts/inventory/m5_portfolio_inventory_comparison.json` | 67,070,901 bytes | Retained for this release because it is one of the locked validation artifacts referenced by `artifacts/final_evaluation/m5_final_validation_artifact_hashes.json`. Reducing it now would invalidate the final-evaluation provenance. Future pipeline work should write a compact aggregate JSON before validation locking, with detailed row-level data stored in Parquet. |
| `artifacts/inventory/m5_demo_inventory_comparison.json` | 2,252,865 bytes | Retained. It is moderate in size and used for demo presentation paths. |

No oversized JSON artifact was reduced during this release audit because the only severe case is part of the locked validation hash set. This is documented as a future artifact-design improvement, not a release-time mutation.

## Required Artifacts

- `artifacts/final_evaluation/m5_final_results_summary.json`
- `artifacts/final_evaluation/m5_final_evaluation_manifest.json`
- `artifacts/final_evaluation/m5_final_point_metrics.parquet`
- `artifacts/final_evaluation/m5_final_interval_metrics.parquet`
- `artifacts/final_evaluation/m5_final_inventory_metrics.json`
- `artifacts/final_evaluation/m5_final_optimization_comparison.json`
- `artifacts/final_evaluation/m5_final_recovery_readiness.json`
- `artifacts/inventory/m5_portfolio_policy_sensitivity.parquet`
- `artifacts/inventory/m5_portfolio_sensitivity_summary.json`

## Release Acceptance Criteria

- Ruff format, Ruff check, mypy, and pytest complete.
- Decision-science documentation states that M5 lacks real inventory, supplier, planner, and cost data.
- Decision-science documentation preserves final-holdout discipline and does not recommend post-holdout retuning.
- CI and Docker files do not invoke final-holdout evaluation, portfolio backtests, inventory simulation, sensitivity simulation, or optimization.
- Docker packaging excludes `data/raw` and does not redistribute raw M5 files.
- `make docs-metrics` completes from existing artifacts before the release audit when the artifact bundle is present.
- `make release-audit` completes without running forecasting, interval calibration, inventory simulation, sensitivity analysis, optimization, or final-holdout evaluation.
- Streamlit starts briefly and serves the app from existing artifacts.
- All ten Streamlit pages are registered.
- The final README contains the requested 15-section structure.
- Final holdout results preserve selection regret and recovery history.
- No scientific or final-evaluation pipeline is rerun during the release audit.
