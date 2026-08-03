"""Model Evaluation page for precomputed baseline metrics."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from stockpilot.evaluation.metrics import format_number, format_ratio
from stockpilot.ui.artifact_loader import (
    load_calibration_summary,
    load_candidate_diagnostics,
    load_interval_diagnostics,
    load_interval_metrics_parquet,
    load_interval_metrics_summary,
    load_lightgbm_feature_importance,
    load_preferred_metrics_parquet,
    load_preferred_metrics_summary,
)


def render() -> None:
    """Render model evaluation from precomputed artifacts."""
    st.title("Model Evaluation")
    st.caption(
        "Demo-subset validation metrics from precomputed rolling-origin artifacts."
    )

    summary = _cached_metrics_summary()
    metrics = _cached_metrics_parquet()
    if summary is None or metrics is None:
        st.info(
            "Evaluation artifacts are missing. Run "
            "`uv run python -m stockpilot.pipelines.run_candidate_backtest "
            "--config configs/demo.yaml`."
        )
        return

    view = st.radio(
        "Metric view",
        ["Point metrics", "Interval metrics"],
        horizontal=True,
    )

    if view == "Point metrics":
        _render_point_metrics(summary, metrics)
    else:
        _render_interval_metrics()

    diagnostics = _cached_diagnostics()
    if diagnostics is not None and not diagnostics.empty:
        st.subheader("Runtime and Diagnostics")
        st.dataframe(
            diagnostics[
                [
                    "model",
                    "validation_window",
                    "cutoff",
                    "model_runtime_seconds",
                    "failed_series_count",
                    "clipped_prediction_count",
                    "price_missing_forecast_row_count",
                ]
            ]
        )

    feature_importance = _cached_feature_importance()
    if feature_importance is not None and not feature_importance.empty:
        st.subheader("LightGBM Feature Importance")
        compact = feature_importance.sort_values(
            ["validation_window", "gain_importance"],
            ascending=[True, False],
        ).head(30)
        st.dataframe(compact)
        st.caption(
            "Feature importance is predictive diagnostics only and is not causal "
            "evidence."
        )


def _render_point_metrics(summary: dict[str, Any], metrics: pd.DataFrame) -> None:
    st.subheader("Metric Definitions")
    definitions = summary.get("metric_definitions", {})
    if not isinstance(definitions, dict):
        definitions = {}
    for metric_name, definition in definitions.items():
        st.write(f"{metric_name}: {definition}")
    st.caption("Undefined ratio metrics are shown as undefined, never as zero.")

    st.subheader("Overall")
    st.dataframe(_format_metric_table(_level(metrics, "overall")))

    st.subheader("By Validation Window")
    st.dataframe(_format_metric_table(_level(metrics, "validation_window")))

    st.subheader("WAPE by Horizon Step")
    horizon_step = _level(metrics, "horizon_step")[
        ["model", "horizon_step", "wape", "wape_denominator"]
    ]
    horizon_step = horizon_step.copy()
    horizon_step["wape"] = horizon_step["wape"].map(format_ratio)
    st.dataframe(horizon_step)

    st.subheader("By Demand-Volume Segment")
    st.dataframe(_format_metric_table(_level(metrics, "demand_volume_segment")))


def _render_interval_metrics() -> None:
    interval_summary = _cached_interval_summary()
    interval_metrics = _cached_interval_metrics()
    if interval_summary is None or interval_metrics is None:
        st.info(
            "Interval artifacts are missing. Run "
            "`uv run python -m stockpilot.pipelines.run_probabilistic_backtest "
            "--config configs/demo.yaml`."
        )
        return

    st.subheader("Interval Metric Definitions")
    definitions = interval_summary.get("metric_definitions", {})
    if not isinstance(definitions, dict):
        definitions = {}
    for metric_name, definition in definitions.items():
        st.write(f"{metric_name}: {definition}")
    st.caption(
        "Interval quality requires both empirical calibration and useful width; "
        "narrow intervals are not automatically better when coverage is poor."
    )

    st.subheader("Overall Interval Metrics")
    st.dataframe(_format_interval_table(_level(interval_metrics, "overall")))

    st.subheader("Coverage by Horizon Step")
    st.dataframe(
        _format_interval_table(
            _level(interval_metrics, "horizon_step")[
                [
                    "model",
                    "nominal_level",
                    "horizon_step",
                    "empirical_coverage",
                    "coverage_gap",
                    "mean_interval_width",
                    "interval_score",
                ]
            ]
        )
    )

    st.subheader("Coverage by Demand-Volume Segment")
    st.dataframe(
        _format_interval_table(_level(interval_metrics, "demand_volume_segment"))
    )

    calibration_summary = _cached_calibration_summary()
    if calibration_summary is not None and not calibration_summary.empty:
        st.subheader("Calibration Residuals and Fallbacks")
        compact = (
            calibration_summary.groupby(["model", "nominal_level"], sort=True)
            .agg(
                minimum_residual_count=("residual_count", "min"),
                median_residual_count=("residual_count", "median"),
                fallback_count=("fallback_used", "sum"),
                minimum_horizon_specific_available=(
                    "available_residual_count",
                    "min",
                ),
            )
            .reset_index()
        )
        st.dataframe(compact)

    diagnostics = _cached_interval_diagnostics()
    if diagnostics is not None:
        st.caption(
            "Model comparison diagnostics are report-only; no production model is "
            "automatically selected."
        )


@st.cache_data(show_spinner=False)
def _cached_metrics_summary() -> dict[str, Any] | None:
    return load_preferred_metrics_summary()


@st.cache_data(show_spinner=False)
def _cached_metrics_parquet() -> pd.DataFrame | None:
    return load_preferred_metrics_parquet()


@st.cache_data(show_spinner=False)
def _cached_diagnostics() -> pd.DataFrame | None:
    return load_candidate_diagnostics()


@st.cache_data(show_spinner=False)
def _cached_feature_importance() -> pd.DataFrame | None:
    return load_lightgbm_feature_importance()


@st.cache_data(show_spinner=False)
def _cached_interval_summary() -> dict[str, Any] | None:
    return load_interval_metrics_summary()


@st.cache_data(show_spinner=False)
def _cached_interval_metrics() -> pd.DataFrame | None:
    return load_interval_metrics_parquet()


@st.cache_data(show_spinner=False)
def _cached_calibration_summary() -> pd.DataFrame | None:
    return load_calibration_summary()


@st.cache_data(show_spinner=False)
def _cached_interval_diagnostics() -> dict[str, Any] | None:
    return load_interval_diagnostics()


def _level(metrics: pd.DataFrame, aggregation_level: str) -> pd.DataFrame:
    return metrics.loc[metrics["aggregation_level"] == aggregation_level].copy()


def _format_metric_table(metrics: pd.DataFrame) -> pd.DataFrame:
    display = metrics.copy()
    for column in ("mae", "rmse"):
        if column in display:
            display[column] = display[column].map(format_number)
    for column in ("wape", "forecast_bias", "revenue_weighted_wape"):
        if column in display:
            display[column] = display[column].map(format_ratio)
    return display


def _format_interval_table(metrics: pd.DataFrame) -> pd.DataFrame:
    display = metrics.copy()
    for column in (
        "empirical_coverage",
        "coverage_gap",
        "lower_miss_rate",
        "upper_miss_rate",
        "lower_bound_clipping_rate",
    ):
        if column in display:
            display[column] = display[column].map(format_ratio)
    for column in (
        "mean_interval_width",
        "median_interval_width",
        "interval_score",
    ):
        if column in display:
            display[column] = display[column].map(format_number)
    return display
