"""Data and Methodology page for StockPilot."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from stockpilot.ui.artifact_loader import (
    load_final_evaluation_manifest,
    load_final_selection_report,
)


def render() -> None:
    """Render data-source and methodology notes from documented artifacts."""
    st.title("Data and Methodology")
    st.caption(
        "Data contract, temporal validation design, leakage controls, and "
        "synthetic-scenario boundaries."
    )
    manifest = _cached_final_manifest()
    selection = _cached_selection_report()

    st.subheader("Architecture")
    st.code(
        """flowchart LR
  raw[M5 raw files] --> panel[validated prepared panel]
  panel --> validation[rolling-origin validation]
  validation --> models[seasonal naive, AutoETS, LightGBM]
  models --> intervals[conformal prediction intervals]
  intervals --> inventory[policy simulation]
  inventory --> tradeoff[service-cost analysis]
  tradeoff --> optimization[portfolio optimization]
  optimization --> holdout[locked final holdout]
  holdout --> app[Streamlit decision-support interface]""",
        language="mermaid",
    )

    st.subheader("Raw Inputs")
    if manifest is not None:
        integrity = manifest.get("raw_input_integrity", {})
        if isinstance(integrity, dict):
            rows = []
            for name, metadata in integrity.items():
                if isinstance(metadata, dict):
                    rows.append(
                        {
                            "file": name,
                            "relative_path": metadata.get("relative_path"),
                            "byte_size": metadata.get("byte_size"),
                            "sha256": metadata.get("sha256"),
                            "verified": metadata.get("verified"),
                        }
                    )
            st.dataframe(pd.DataFrame(rows), width="stretch")
    st.caption(
        "Raw M5 files remain immutable under data/raw and are not modified by the app."
    )

    st.subheader("Temporal Evaluation")
    st.write(
        {
            "forecast_horizon_days": 28,
            "rolling_origin_windows": 4,
            "final_training_end": manifest.get("training_end") if manifest else None,
            "final_holdout_start": _selection_value(
                selection, "final_holdout", "final_holdout_start"
            ),
            "final_holdout_end": _selection_value(
                selection, "final_holdout", "final_holdout_end"
            ),
        }
    )
    st.write(
        "Model and policy choices were locked using validation artifacts before "
        "final-holdout targets were read. The completed final results are "
        "retrospective and must not be used for reselection or retuning."
    )

    st.subheader("Leakage Controls")
    st.write(
        [
            "No random train/test split for time series.",
            "Lag and rolling demand features are shifted before the forecast "
            "target date.",
            "Demand-volume and intermittent-demand labels are computed from "
            "training history only.",
            "Future realized prices are excluded from model inputs under the "
            "carried-forward price scenario.",
            "Prediction intervals are calibrated from pre-evaluation residuals only.",
            "Inventory and optimization decisions are made before realized "
            "demand is used for scoring.",
        ]
    )

    st.subheader("Original Versus Synthetic Fields")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "classification": "Original M5",
                    "examples": (
                        "demand, item/store identifiers, calendar, events, "
                        "SNAP, sell price"
                    ),
                    "use": (
                        "forecasting inputs or retrospective evaluation fields "
                        "depending on availability"
                    ),
                },
                {
                    "classification": "Derived origin-safe",
                    "examples": (
                        "shifted lags, rolling means, known calendar features, "
                        "carried-forward price"
                    ),
                    "use": "model features available at forecast origin",
                },
                {
                    "classification": "Derived retrospective",
                    "examples": (
                        "realized demand metrics, realized revenue-weighted "
                        "denominators"
                    ),
                    "use": "evaluation only after outcomes are known",
                },
                {
                    "classification": "Synthetic logistics",
                    "examples": (
                        "lead times, inventory state, costs, budgets, "
                        "capacities, MOQ, case pack"
                    ),
                    "use": "inventory simulation and optimization scenarios only",
                },
            ]
        ),
        width="stretch",
    )
    st.warning(
        "The app presents M5 retail demand plus synthetic logistics assumptions. "
        "It does not present real merchant inventory, supplier, cost, or savings data."
    )


@st.cache_data(show_spinner=False)
def _cached_final_manifest() -> dict[str, Any] | None:
    return load_final_evaluation_manifest()


@st.cache_data(show_spinner=False)
def _cached_selection_report() -> dict[str, Any] | None:
    return load_final_selection_report()


def _selection_value(
    selection: dict[str, Any] | None,
    section: str,
    key: str,
) -> object:
    if selection is None:
        return None
    section_value = selection.get(section)
    if not isinstance(section_value, dict):
        return None
    return section_value.get(key)
