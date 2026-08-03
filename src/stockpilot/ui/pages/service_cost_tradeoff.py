"""Service-Cost Trade-off page over precomputed inventory artifacts."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from stockpilot.evaluation.metrics import format_number, format_ratio
from stockpilot.ui.artifact_loader import (
    load_final_inventory_metrics,
    load_policy_sensitivity,
    load_sensitivity_summary,
)

PORTFOLIO_PREFIX = "m5_portfolio"
TARGET_SERVICE_LEVEL = 0.95


def render() -> None:
    """Render service-cost trade-off analysis from existing artifacts."""
    st.title("Service–Cost Trade-off")
    st.caption(
        "Validation sensitivity frontier and final selected-policy outcome from "
        "precomputed artifacts only."
    )
    sensitivity = _cached_policy_sensitivity()
    summary = _cached_sensitivity_summary()
    final_inventory = _cached_final_inventory()
    if sensitivity is None or summary is None:
        st.info("Portfolio service-cost sensitivity artifacts are unavailable.")
        return

    st.warning(
        "Synthetic scenario: logistics variables, costs, inventory positions, "
        "budgets, capacities, and lead times are not observed M5 fields. "
        "Interpolated service multipliers do not have conformal coverage guarantees."
    )
    _render_key_takeaway(summary)
    _render_validation_frontier(sensitivity)
    _render_selected_points(summary, final_inventory)
    _render_pareto(summary)
    _render_target_attainment(summary)
    _render_macro_micro(summary)
    _render_marginal_cost(summary)


@st.cache_data(show_spinner=False)
def _cached_policy_sensitivity() -> pd.DataFrame | None:
    return load_policy_sensitivity(PORTFOLIO_PREFIX)


@st.cache_data(show_spinner=False)
def _cached_sensitivity_summary() -> dict[str, Any] | None:
    return load_sensitivity_summary(PORTFOLIO_PREFIX)


@st.cache_data(show_spinner=False)
def _cached_final_inventory() -> dict[str, Any] | None:
    return load_final_inventory_metrics()


def _render_validation_frontier(sensitivity: pd.DataFrame) -> None:
    st.subheader("Validation Sensitivity Frontier")
    display = sensitivity.copy()
    display["interval_label"] = display["interval_level"].map(
        lambda value: f"{float(value):.0%}"
    )
    figure = px.scatter(
        display,
        x="total_operating_cost",
        y="micro_fill_rate",
        color="forecast_model",
        symbol="interval_label",
        size="total_purchase_value",
        hover_data={
            "service_multiplier": ":.2f",
            "macro_fill_rate": ":.2%",
            "total_lost_units": ":.0f",
            "total_purchase_value": ":.2f",
        },
    )
    figure.add_hline(
        y=TARGET_SERVICE_LEVEL,
        line_dash="dash",
        line_color="#555",
        annotation_text="95% target",
    )
    figure.update_layout(
        xaxis_title="Validation total operating cost",
        yaxis_title="Validation micro fill rate",
        yaxis_tickformat=".0%",
        legend_title_text="Model",
    )
    st.plotly_chart(figure, width="stretch")
    st.caption(
        "Micro fill is total fulfilled demand divided by total demand. It is not "
        "an average of series-level fill rates."
    )


def _render_selected_points(
    summary: dict[str, Any],
    final_inventory: dict[str, Any] | None,
) -> None:
    st.subheader("Selected Operating Points")
    validation = summary.get("overall_lowest_cost_micro_fill_at_least_95", {})
    holdout = (
        final_inventory.get("selected_policy_results", {})
        if final_inventory is not None
        else {}
    )
    columns = st.columns(4)
    if isinstance(validation, dict) and validation.get("feasible"):
        columns[0].metric(
            "Validation selected micro fill",
            format_ratio(validation.get("micro_fill_rate")),
        )
        columns[1].metric(
            "Validation operating cost",
            _format_money(validation.get("total_operating_cost")),
        )
    else:
        columns[0].metric("Validation selected micro fill", "not met")
        columns[1].metric("Validation operating cost", "not met")
    if isinstance(holdout, dict) and holdout:
        columns[2].metric(
            "Holdout selected micro fill",
            format_ratio(holdout.get("micro_fill_rate")),
        )
        columns[3].metric(
            "Holdout target status",
            "missed"
            if holdout.get("average_fill_rate_ge_target") is False
            else "review",
        )
    else:
        columns[2].metric("Holdout selected micro fill", "unavailable")
        columns[3].metric("Holdout target status", "unavailable")
    st.caption(
        "Validation and final-holdout operating costs are displayed separately "
        "because their aggregation scope and scale differ."
    )


def _render_pareto(summary: dict[str, Any]) -> None:
    st.subheader("Pareto-Efficient Sensitivity Combinations")
    pareto = summary.get("multiobjective_pareto", {})
    if not isinstance(pareto, dict):
        st.info("Pareto summary is unavailable.")
        return
    efficient = pareto.get("efficient_combinations", [])
    dominated = pareto.get("dominated_count")
    total = pareto.get("combination_count")
    metric_columns = st.columns(3)
    metric_columns[0].metric(
        "Efficient", _format_count(len(efficient) if isinstance(efficient, list) else 0)
    )
    metric_columns[1].metric("Dominated", _format_count(dominated))
    metric_columns[2].metric("Total", _format_count(total))
    if isinstance(efficient, list) and efficient:
        table = pd.DataFrame(efficient)
        columns = [
            "forecast_model",
            "interval_level",
            "service_multiplier",
            "micro_fill_rate",
            "total_operating_cost",
            "total_lost_units",
            "total_purchase_value",
        ]
        st.dataframe(
            _format_table(table[[col for col in columns if col in table]]),
            width="stretch",
        )


def _render_target_attainment(summary: dict[str, Any]) -> None:
    st.subheader("Lowest Cost by Service Target")
    rows = summary.get("lowest_total_operating_cost_by_model_and_target", [])
    if isinstance(rows, list) and rows:
        table = pd.DataFrame(rows)
        columns = [
            "forecast_model",
            "target_micro_fill_rate",
            "feasible",
            "interval_level",
            "service_multiplier",
            "micro_fill_rate",
            "total_operating_cost",
            "total_lost_units",
            "total_purchase_value",
        ]
        st.dataframe(
            _format_table(table[[col for col in columns if col in table]]),
            width="stretch",
        )


def _render_macro_micro(summary: dict[str, Any]) -> None:
    st.subheader("Macro Versus Micro Fill Rate")
    macro_micro = summary.get("macro_micro_fill_rate_comparison", {})
    if not isinstance(macro_micro, dict):
        return
    columns = st.columns(2)
    columns[0].metric(
        "Flagged combinations",
        _format_count(macro_micro.get("material_difference_count")),
    )
    columns[1].metric(
        "Difference threshold",
        format_ratio(macro_micro.get("material_difference_threshold")),
    )
    flagged = macro_micro.get("flagged_combinations", [])
    if isinstance(flagged, list) and flagged:
        table = pd.DataFrame(flagged).head(15)
        st.dataframe(_format_table(table), width="stretch")


def _render_marginal_cost(summary: dict[str, Any]) -> None:
    st.subheader("Marginal Cost of Additional Micro Fill")
    rows = summary.get(
        "marginal_operating_cost_per_additional_fill_rate_percentage_point",
        [],
    )
    if isinstance(rows, list) and rows:
        table = pd.DataFrame(rows)
        st.dataframe(_format_table(table), width="stretch")


def _render_key_takeaway(summary: dict[str, Any]) -> None:
    validation = summary.get("overall_lowest_cost_micro_fill_at_least_95", {})
    if not isinstance(validation, dict) or not validation.get("feasible"):
        return
    st.info(
        "Key takeaway: the lowest validation-cost combination that clears "
        "95% micro fill is "
        f"{validation.get('forecast_model')} at multiplier "
        f"{_format_compact_number(validation.get('service_multiplier'))}, "
        f"with {format_ratio(validation.get('micro_fill_rate'))} micro fill "
        f"and {_format_money(validation.get('total_operating_cost'))} "
        "operating cost."
    )


def _format_table(frame: pd.DataFrame) -> pd.DataFrame:
    display = frame.copy()
    for column in display.columns:
        if "fill_rate" in column or "level" in column or "threshold" in column:
            display[column] = display[column].map(format_ratio)
        elif "cost" in column or "units" in column or "value" in column:
            display[column] = display[column].map(_format_numeric_display)
    return display


def _format_numeric_display(value: object) -> str:
    if not isinstance(value, int | float):
        return format_number(value)
    if str(float(value)).lower() == "nan":
        return format_number(value)
    if float(value).is_integer():
        return f"{float(value):,.0f}"
    return f"{float(value):,.2f}"


def _format_money(value: object) -> str:
    if not isinstance(value, int | float):
        return "unavailable"
    return f"{float(value):,.2f}"


def _format_count(value: object) -> str:
    if not isinstance(value, int | float):
        return "unavailable"
    return f"{float(value):,.0f}"


def _format_compact_number(value: object) -> str:
    if not isinstance(value, int | float):
        return "unavailable"
    numeric = float(value)
    if numeric.is_integer():
        return f"{numeric:,.0f}"
    return f"{numeric:,.2f}".rstrip("0").rstrip(".")
