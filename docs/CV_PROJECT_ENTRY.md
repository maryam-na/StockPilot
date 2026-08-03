# CV Project Entry

## Three-Bullet CV Version

- Built StockPilot, a reproducible Python/Streamlit retail planning system over the public M5 dataset, forecasting 300 locked SKU-store series with leakage-safe rolling-origin validation, AutoETS, global LightGBM, seasonal-naive baselines, and final temporal holdout assessment.
- Added split-conformal 80% and 95% demand prediction intervals, synthetic lost-sales inventory simulation, service-cost sensitivity analysis, and a separate OR-Tools CP-SAT replenishment allocation experiment under synthetic budget and capacity constraints.
- Implemented artifact manifests, raw-file checksums, final-holdout access guards, recovery audit trails, deterministic tests, Ruff, mypy, pytest coverage, and honest validation-to-holdout reporting including model-selection regret and missed holdout service target.

## One-Paragraph Portfolio Version

StockPilot is a portfolio-scale retail forecasting and inventory decision-support project built on the public M5 dataset. It prepares immutable raw demand, calendar, and price files into leakage-safe item-store panels; compares seasonal-naive baselines, AutoETS, and global LightGBM over rolling-origin validation; adds split-conformal prediction intervals; evaluates synthetic lost-sales inventory policies; analyzes service-cost trade-offs; and runs a separate OR-Tools constrained allocation experiment. The final holdout was evaluated only after choices were locked, and the report preserves the important scientific result that AutoETS beat the selected LightGBM model on holdout WAPE while the selected inventory policy missed the 95% holdout micro-fill target.

## LinkedIn Project Version

I built StockPilot, an end-to-end retail forecasting and inventory decision-support project using the M5 dataset. The system covers leakage-safe multi-series forecasting, prediction intervals, synthetic inventory simulation, service-cost trade-off analysis, constrained replenishment allocation, and a Streamlit artifact viewer. The final evaluation is intentionally honest: model and policy choices were locked before holdout access, AutoETS later beat the selected LightGBM model on WAPE, and the selected policy missed the 95% holdout service target. No post-holdout tuning or reselection was performed.

## Technologies

Python 3.12, pandas, pyarrow, StatsForecast, MLForecast, LightGBM, OR-Tools CP-SAT, Streamlit, Plotly, Pydantic, pytest, pytest-cov, Ruff, mypy, uv.
