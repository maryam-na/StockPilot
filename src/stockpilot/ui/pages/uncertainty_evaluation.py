"""Uncertainty Evaluation page over precomputed interval artifacts."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from stockpilot.evaluation.metrics import format_number, format_ratio
from stockpilot.ui.artifact_loader import (
    load_calibration_summary,
    load_final_interval_metrics,
    load_interval_metrics_parquet,
    load_interval_metrics_summary,
)


def render() -> None:
    """Render prediction-interval diagnostics from existing artifacts."""
    st.title("Uncertainty Evaluation")
    st.caption(
        "80% and 95% prediction interval diagnostics from validation and final "
        "holdout artifacts."
    )
    mode = st.radio(
        "Evaluation period",
        ["Validation artifacts", "Final holdout artifacts"],
        horizontal=True,
    )
    if mode == "Validation artifacts":
        _render_validation_intervals()
    else:
        _render_final_intervals()
    st.warning(
        "Prediction intervals describe future demand outcomes. They are not "
        "confidence intervals, service-level guarantees, or business-impact claims."
    )


@st.cache_data(show_spinner=False)
def _cached_validation_interval_metrics() -> pd.DataFrame | None:
    return load_interval_metrics_parquet()


@st.cache_data(show_spinner=False)
def _cached_validation_interval_summary() -> dict[str, Any] | None:
    return load_interval_metrics_summary()


@st.cache_data(show_spinner=False)
def _cached_calibration_summary() -> pd.DataFrame | None:
    return load_calibration_summary()


@st.cache_data(show_spinner=False)
def _cached_final_interval_metrics() -> pd.DataFrame | None:
    return load_final_interval_metrics()


def _render_validation_intervals() -> None:
    metrics = _cached_validation_interval_metrics()
    summary = _cached_validation_interval_summary()
    if metrics is None or summary is None:
        st.info("Validation interval artifacts are unavailable.")
        return
    st.subheader("Validation Interval Metrics")
    _render_interval_sections(metrics)
    calibration = _cached_calibration_summary()
    if calibration is not None and not calibration.empty:
        compact = (
            calibration.groupby(["model", "nominal_level"], sort=True)
            .agg(
                minimum_residual_count=("residual_count", "min"),
                median_residual_count=("residual_count", "median"),
                fallback_count=("fallback_used", "sum"),
                minimum_horizon_specific_available=("available_residual_count", "min"),
            )
            .reset_index()
        )
        st.subheader("Calibration Residuals")
        st.dataframe(_format_interval_table(compact), width="stretch")
    definitions = summary.get("metric_definitions", {})
    if isinstance(definitions, dict):
        st.caption(
            " ".join(
                f"{name}: {definition}" for name, definition in definitions.items()
            )
        )


def _render_final_intervals() -> None:
    metrics = _cached_final_interval_metrics()
    if metrics is None:
        st.info("Final interval artifacts are unavailable.")
        return
    st.subheader("Final Holdout Interval Metrics")
    _render_interval_sections(metrics)


def _render_interval_sections(metrics: pd.DataFrame) -> None:
    overall = _level(metrics, "overall")
    if not overall.empty:
        columns = [
            "model",
            "nominal_level",
            "empirical_coverage",
            "coverage_gap",
            "mean_interval_width",
            "median_interval_width",
            "interval_score",
            "observation_count",
        ]
        table = overall[
            [column for column in columns if column in overall]
        ].sort_values(["nominal_level", "model"])
        st.dataframe(_format_interval_table(table), width="stretch")
        figure = px.scatter(
            overall,
            x="mean_interval_width",
            y="empirical_coverage",
            color="model",
            symbol="nominal_level",
            hover_data={"interval_score": ":.3f", "coverage_gap": ":.2%"},
        )
        figure.update_layout(
            xaxis_title="Mean interval width",
            yaxis_title="Empirical coverage",
            yaxis_tickformat=".0%",
        )
        st.plotly_chart(figure, width="stretch")

    by_segment = _level(metrics, "demand_volume_segment")
    if not by_segment.empty:
        st.subheader("Coverage by Demand Segment")
        st.dataframe(
            _format_interval_table(
                by_segment[
                    [
                        column
                        for column in [
                            "model",
                            "nominal_level",
                            "demand_volume_segment",
                            "empirical_coverage",
                            "coverage_gap",
                            "mean_interval_width",
                            "observation_count",
                        ]
                        if column in by_segment
                    ]
                ]
            ),
            width="stretch",
        )

    by_horizon = _level(metrics, "horizon_step")
    if not by_horizon.empty:
        figure = px.line(
            by_horizon,
            x="horizon_step",
            y="empirical_coverage",
            color="model",
            line_dash="nominal_level",
            hover_data={"coverage_gap": ":.2%", "mean_interval_width": ":.3f"},
        )
        figure.update_layout(
            xaxis_title="Horizon step",
            yaxis_title="Empirical coverage",
            yaxis_tickformat=".0%",
        )
        st.plotly_chart(figure, width="stretch")


def _level(metrics: pd.DataFrame, aggregation_level: str) -> pd.DataFrame:
    return metrics.loc[
        metrics["aggregation_level"].astype(str) == aggregation_level
    ].copy()


def _format_interval_table(frame: pd.DataFrame) -> pd.DataFrame:
    display = frame.copy()
    for column in display.columns:
        if "coverage" in column or "rate" in column or column == "nominal_level":
            display[column] = display[column].map(format_ratio)
        elif "width" in column or "score" in column or "count" in column:
            display[column] = display[column].map(format_number)
    return display
