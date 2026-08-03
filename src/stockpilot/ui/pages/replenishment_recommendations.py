"""Replenishment Recommendations page over precomputed artifacts."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from stockpilot.ui.artifact_loader import (
    load_inventory_manifest,
    load_replenishment_recommendations,
)


def render() -> None:
    """Render representative replenishment decisions."""
    st.title("Replenishment Recommendations")
    st.caption(
        "Representative synthetic review decisions from validation-period simulation."
    )
    manifest = _cached_manifest()
    recommendations = _cached_recommendations()
    if manifest is None or recommendations is None:
        st.info(
            "Recommendation artifacts are missing. Run "
            "`uv run python -m stockpilot.pipelines.run_inventory_simulation "
            "--config configs/demo.yaml`."
        )
        return

    recommendations = _normalize_dates(
        recommendations,
        "cutoff",
        "review_date",
        "expected_arrival_date",
    )
    cutoff = st.selectbox("Validation cutoff", _date_options(recommendations, "cutoff"))
    policy_options = sorted(recommendations["policy"].astype(str).unique())
    policy = st.selectbox("Policy", policy_options)
    scoped = recommendations.loc[
        (_date_labels(recommendations["cutoff"]) == cutoff)
        & (recommendations["policy"].astype(str) == policy)
    ].copy()
    forecast_model = st.selectbox(
        "Model",
        sorted(scoped["forecast_model"].astype(str).unique()),
    )
    scoped = scoped.loc[scoped["forecast_model"].astype(str) == forecast_model]
    series_filter = st.multiselect(
        "Series",
        sorted(scoped["unique_id"].astype(str).unique()),
        default=[],
    )
    if series_filter:
        scoped = scoped.loc[scoped["unique_id"].astype(str).isin(series_filter)]
    display = scoped[
        [
            "review_date",
            "unique_id",
            "policy",
            "forecast_model",
            "inventory_position",
            "order_up_to_level",
            "unconstrained_order_quantity",
            "moq_adjusted_order_quantity",
            "case_pack_adjusted_order_quantity",
            "final_order_quantity",
            "capacity_constrained_units",
            "case_pack_size",
            "minimum_order_quantity",
            "supplier_capacity_per_order",
            "expected_arrival_date",
            "lead_time_days",
            "forecast_truncated",
            "rationale",
        ]
    ].sort_values(["review_date", "unique_id"])
    st.dataframe(display, width="stretch")
    st.download_button(
        "Download CSV",
        data=display.to_csv(index=False).encode("utf-8"),
        file_name="stockpilot_replenishment_recommendations.csv",
        mime="text/csv",
    )
    st.caption(
        "These rows are retrospective validation scenario recommendations under "
        "synthetic logistics assumptions. They are not current orders, live supplier "
        "commitments, final-holdout results, or business-impact estimates."
    )
    st.write(
        {
            "service_mode": manifest.get("service_mode"),
            "event_order": manifest.get("event_order"),
            "optimization_implemented": manifest.get("optimization_implemented"),
        }
    )


@st.cache_data(show_spinner=False)
def _cached_manifest() -> dict[str, object] | None:
    return load_inventory_manifest()


@st.cache_data(show_spinner=False)
def _cached_recommendations() -> pd.DataFrame | None:
    return load_replenishment_recommendations()


def _normalize_dates(frame: pd.DataFrame, *columns: str) -> pd.DataFrame:
    normalized = frame.copy()
    for column in columns:
        if column in normalized.columns:
            normalized[column] = pd.to_datetime(normalized[column], errors="coerce")
    return normalized


def _date_options(frame: pd.DataFrame, column: str) -> list[str]:
    return sorted(_date_labels(frame[column]).unique().tolist())


def _date_labels(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce").dt.date.astype(str)
