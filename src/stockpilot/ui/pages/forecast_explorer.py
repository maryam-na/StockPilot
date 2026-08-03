"""Forecast Explorer page for precomputed baseline forecasts."""

from __future__ import annotations

from typing import Any, cast

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from stockpilot.ui.artifact_loader import (
    load_final_selection_report,
    load_final_series_forecasts,
    load_preferred_backtest_manifest,
    load_series_forecasts,
    load_series_metadata,
    load_series_observations,
)


def render() -> None:
    """Render one-series baseline forecast diagnostics."""
    st.title("Forecast Explorer")
    st.caption("Validation and final-holdout forecasts from precomputed artifacts.")
    mode = st.radio(
        "Forecast period",
        ["Validation forecasts", "Final holdout forecasts"],
        horizontal=True,
    )
    if mode == "Final holdout forecasts":
        _render_final_holdout_mode()
        return
    _render_validation_mode()


def _render_validation_mode() -> None:
    """Render validation-period forecast diagnostics."""

    manifest = _cached_manifest()
    metadata = _cached_series_metadata()
    if manifest is None or metadata is None:
        st.info(
            "Forecast artifacts are missing. Run "
            "`uv run python -m stockpilot.pipelines.run_candidate_backtest "
            "--config configs/demo.yaml`."
        )
        return

    unique_ids = sorted(metadata["unique_id"].astype(str).tolist())
    selected_series = st.selectbox("Series", unique_ids)
    validation_windows = cast(
        list[dict[str, Any]],
        manifest.get("validation_windows", []),
    )
    cutoffs = [str(window["cutoff"]) for window in validation_windows]
    selected_cutoff = st.selectbox("Validation cutoff", cutoffs)

    forecasts = _cached_series_forecasts(selected_series)
    observations = _cached_series_observations(
        selected_series,
        str(manifest["final_holdout_start"]),
    )
    if forecasts is None or observations is None:
        st.info("Selected series artifacts are unavailable.")
        return

    selected_forecasts = forecasts.loc[
        forecasts["cutoff"].astype(str).str.startswith(selected_cutoff)
    ].copy()
    models = sorted(selected_forecasts["model"].astype(str).unique())
    selected_model = st.selectbox("Model", models)
    selected_model_forecasts = selected_forecasts.loc[
        selected_forecasts["model"].astype(str) == selected_model
    ].copy()
    selected_metadata = metadata.loc[metadata["unique_id"] == selected_series].iloc[0]

    st.subheader("Series Metadata")
    st.write(
        {
            "unique_id": selected_series,
            "store_id": selected_metadata["store_id"],
            "dept_id": selected_metadata["dept_id"],
            "cat_id": selected_metadata["cat_id"],
            "state_id": selected_metadata["state_id"],
        }
    )
    if not selected_forecasts.empty:
        segment_row = selected_model_forecasts.iloc[0]
        st.write(
            {
                "demand_volume_segment": segment_row["demand_volume_segment"],
                "is_intermittent": bool(segment_row["is_intermittent"]),
            }
        )
        lightgbm_rows = selected_model_forecasts.loc[
            selected_model_forecasts["model"] == "lightgbm_global"
        ]
        if not lightgbm_rows.empty:
            price_known = bool(lightgbm_rows["price_was_available_at_cutoff"].iloc[0])
            price_value = lightgbm_rows["forecast_sell_price"].iloc[0]
            st.write(
                {
                    "price_was_known_at_cutoff": price_known,
                    "carried_forward_forecast_price": price_value,
                }
            )

    cutoff = pd.Timestamp(selected_cutoff)
    history_start = cutoff - pd.Timedelta(days=84)
    chart_observations = observations.loc[observations["ds"] >= history_start]
    st.info(f"Cutoff: {cutoff.date().isoformat()}; validation starts the next day.")
    st.plotly_chart(
        _forecast_figure(chart_observations, selected_model_forecasts, cutoff),
        width="stretch",
    )
    if _has_interval_columns(selected_model_forecasts):
        st.write(
            {
                "selected_series_window_80pct_coverage": _selected_coverage(
                    selected_model_forecasts,
                    "80",
                ),
                "selected_series_window_95pct_coverage": _selected_coverage(
                    selected_model_forecasts,
                    "95",
                ),
            }
        )
    st.dataframe(
        _display_forecast_columns(selected_model_forecasts).sort_values(["ds", "model"])
    )
    st.caption(
        "Final holdout actuals are excluded. Forecast prices, when shown, are "
        "carried forward from values available at the validation cutoff. Prediction "
        "intervals are loaded from precomputed probabilistic artifacts when present."
    )


def _render_final_holdout_mode() -> None:
    """Render completed final-holdout forecast diagnostics."""
    selection = _cached_final_selection()
    unique_ids = _final_unique_ids(selection)
    if not unique_ids:
        st.info("Final-holdout selection artifacts are unavailable.")
        return
    selected_series = st.selectbox("Series", unique_ids)
    forecasts = _cached_final_series_forecasts(selected_series)
    if forecasts is None or forecasts.empty:
        st.info("Selected final-holdout forecast rows are unavailable.")
        return
    forecasts = forecasts.copy()
    forecasts["ds"] = pd.to_datetime(forecasts["ds"], errors="coerce")
    locked_models = ["seasonal_naive_7", "autoets_7", "lightgbm_global"]
    available_models = [
        model
        for model in locked_models
        if model in set(forecasts["model"].astype(str).unique())
    ]
    selected_model = st.selectbox("Locked model", available_models)
    selected_rows = forecasts.loc[
        forecasts["model"].astype(str) == selected_model
    ].sort_values("ds")
    selected_row = selected_rows.iloc[0]
    selected_primary = _selected_primary_model(selection)
    st.write(
        {
            "unique_id": selected_series,
            "store_id": selected_row.get("store_id"),
            "dept_id": selected_row.get("dept_id"),
            "cat_id": selected_row.get("cat_id"),
            "pre_holdout_selected_model": selected_primary,
            "displayed_model": selected_model,
            "final_holdout_used_for_evaluation": bool(
                selected_row.get("final_holdout_used_for_evaluation")
            ),
            "target_used_for_prediction": bool(
                selected_row.get("target_used_for_prediction")
            ),
            "future_price_used_as_model_input": bool(
                selected_row.get("future_price_used_as_model_input")
            ),
        }
    )
    st.plotly_chart(
        _final_forecast_figure(
            selected_rows, pd.Timestamp(selected_rows["cutoff"].iloc[0])
        ),
        width="stretch",
    )
    st.dataframe(_display_forecast_columns(selected_rows), width="stretch")
    st.caption(
        "Final-holdout actual demand is shown only because the completed final "
        "evaluation artifacts already exist. Model choice remains the pre-holdout "
        "selection; AutoETS outperforming LightGBM did not cause reselection."
    )


@st.cache_data(show_spinner=False)
def _cached_manifest() -> dict[str, Any] | None:
    return load_preferred_backtest_manifest()


@st.cache_data(show_spinner=False)
def _cached_series_metadata() -> pd.DataFrame | None:
    return load_series_metadata()


@st.cache_data(show_spinner=False)
def _cached_series_forecasts(unique_id: str) -> pd.DataFrame | None:
    return load_series_forecasts(unique_id)


@st.cache_data(show_spinner=False)
def _cached_series_observations(
    unique_id: str,
    final_holdout_start: str,
) -> pd.DataFrame | None:
    return load_series_observations(unique_id, final_holdout_start)


@st.cache_data(show_spinner=False)
def _cached_final_selection() -> dict[str, Any] | None:
    return load_final_selection_report()


@st.cache_data(show_spinner=False)
def _cached_final_series_forecasts(unique_id: str) -> pd.DataFrame | None:
    return load_final_series_forecasts(unique_id)


def _forecast_figure(
    observations: pd.DataFrame,
    forecasts: pd.DataFrame,
    cutoff: pd.Timestamp,
) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=observations["ds"],
            y=observations["y"],
            mode="lines",
            name="historical and validation actuals",
            line={"color": "#2f4858", "width": 2},
        )
    )
    forecast_rows = forecasts.sort_values("ds")
    if _has_interval_columns(forecast_rows):
        _add_interval_band(figure, forecast_rows, "95", "rgba(64, 105, 166, 0.18)")
        _add_interval_band(figure, forecast_rows, "80", "rgba(64, 105, 166, 0.30)")
    figure.add_trace(
        go.Scatter(
            x=forecast_rows["ds"],
            y=forecast_rows["y"],
            mode="lines+markers",
            name="validation actual",
            line={"color": "#178f6d", "width": 2},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=forecast_rows["ds"],
            y=forecast_rows["prediction"],
            mode="lines+markers",
            name="point forecast",
            line={"color": "#c44900", "width": 2},
        )
    )
    figure.add_vline(x=cutoff, line_dash="dash", line_color="#555")
    figure.update_layout(
        xaxis_title="Date",
        yaxis_title="Units",
        hovermode="x unified",
        legend_title_text="Series",
    )
    return figure


def _final_forecast_figure(
    forecasts: pd.DataFrame,
    cutoff: pd.Timestamp,
) -> go.Figure:
    figure = go.Figure()
    forecast_rows = forecasts.sort_values("ds")
    if _has_interval_columns(forecast_rows):
        _add_interval_band(figure, forecast_rows, "95", "rgba(64, 105, 166, 0.18)")
        _add_interval_band(figure, forecast_rows, "80", "rgba(64, 105, 166, 0.30)")
    figure.add_trace(
        go.Scatter(
            x=forecast_rows["ds"],
            y=forecast_rows["y"],
            mode="lines+markers",
            name="final holdout actual",
            line={"color": "#178f6d", "width": 2},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=forecast_rows["ds"],
            y=forecast_rows["prediction"],
            mode="lines+markers",
            name="point forecast",
            line={"color": "#c44900", "width": 2},
        )
    )
    figure.add_vline(x=cutoff, line_dash="dash", line_color="#555")
    figure.update_layout(
        xaxis_title="Date",
        yaxis_title="Units",
        hovermode="x unified",
        legend_title_text="Series",
    )
    return figure


def _final_unique_ids(selection: dict[str, Any] | None) -> list[str]:
    if selection is None:
        return []
    selected = selection.get("selected_unique_ids", [])
    if not isinstance(selected, list):
        return []
    return sorted(str(unique_id) for unique_id in selected)


def _selected_primary_model(selection: dict[str, Any] | None) -> str:
    if selection is None:
        return "unavailable"
    forecast_selection = selection.get("forecast_selection", {})
    if isinstance(forecast_selection, dict):
        value = forecast_selection.get("primary_forecast_model")
        if value is not None:
            return str(value)
    return "unavailable"


def _add_interval_band(
    figure: go.Figure,
    forecasts: pd.DataFrame,
    label: str,
    fill_color: str,
) -> None:
    figure.add_trace(
        go.Scatter(
            x=forecasts["ds"],
            y=forecasts[f"upper_{label}"],
            mode="lines",
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=forecasts["ds"],
            y=forecasts[f"lower_{label}"],
            mode="lines",
            fill="tonexty",
            fillcolor=fill_color,
            line={"width": 0},
            name=f"{label}% prediction interval",
            hoverinfo="skip",
        )
    )


def _has_interval_columns(forecasts: pd.DataFrame) -> bool:
    return {"lower_80", "upper_80", "lower_95", "upper_95"} <= set(forecasts.columns)


def _selected_coverage(forecasts: pd.DataFrame, label: str) -> str:
    covered = (forecasts[f"lower_{label}"] <= forecasts["y"]) & (
        forecasts["y"] <= forecasts[f"upper_{label}"]
    )
    return f"{float(covered.mean()):.2%}"


def _display_forecast_columns(forecasts: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "ds",
        "model",
        "horizon_step",
        "prediction",
        "y",
        "forecast_sell_price",
        "price_was_available_at_cutoff",
        "demand_volume_segment",
    ]
    for column in (
        "lower_80",
        "upper_80",
        "lower_95",
        "upper_95",
        "calibration_sample_count_80",
        "calibration_scope_80",
    ):
        if column in forecasts.columns:
            columns.append(column)
    return forecasts[[column for column in columns if column in forecasts.columns]]
