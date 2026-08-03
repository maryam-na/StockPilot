"""Inventory Simulator page over precomputed simulation artifacts."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from stockpilot.evaluation.metrics import format_number, format_ratio
from stockpilot.ui.artifact_loader import (
    load_inventory_daily_trace,
    load_inventory_manifest,
    load_inventory_micro_macro_metrics,
    load_inventory_policy_analysis,
    load_inventory_replication_metrics,
    load_inventory_summary,
    load_pareto_frontier,
    load_policy_sensitivity,
    load_sensitivity_summary,
    load_service_target_analysis,
)

PORTFOLIO_PREFIX = "m5_portfolio"


def render() -> None:
    """Render precomputed synthetic inventory simulation results."""
    st.title("Inventory Simulator")
    st.caption(
        "Synthetic lost-sales inventory simulation over historical validation windows."
    )
    manifest = _cached_manifest()
    summary = _cached_summary()
    trace = _cached_trace()
    replication_metrics = _cached_replication_metrics()
    micro_macro = _cached_micro_macro_metrics()
    service_target = _cached_service_target_analysis()
    pareto = _cached_pareto_frontier()
    sensitivity = _cached_policy_sensitivity()
    policy_analysis = _cached_policy_analysis()
    portfolio_sensitivity_summary = _cached_portfolio_sensitivity_summary()
    if (
        manifest is None
        or summary is None
        or trace is None
        or replication_metrics is None
    ):
        st.info(
            "Inventory artifacts are missing. Run "
            "`uv run python -m stockpilot.pipelines.run_inventory_simulation "
            "--config configs/demo.yaml`."
        )
        return

    summary = _normalize_dates(summary, "cutoff")
    trace = _normalize_dates(trace, "cutoff", "ds", "expected_arrival_date")
    replication_metrics = _normalize_dates(replication_metrics, "cutoff")
    _render_service_cost_tradeoff(
        micro_macro=micro_macro,
        service_target=service_target,
        pareto=pareto,
        sensitivity=sensitivity,
        policy_analysis=policy_analysis,
        portfolio_sensitivity_summary=portfolio_sensitivity_summary,
    )

    unique_id = st.selectbox(
        "Series", sorted(summary["unique_id"].astype(str).unique())
    )
    cutoff = st.selectbox("Validation cutoff", _date_options(summary, "cutoff"))
    scoped = summary.loc[
        (summary["unique_id"].astype(str) == unique_id)
        & (_date_labels(summary["cutoff"]) == cutoff)
    ].copy()
    policy = st.selectbox("Policy", sorted(scoped["policy"].astype(str).unique()))
    model_options = sorted(
        scoped.loc[scoped["policy"].astype(str) == policy, "forecast_model"]
        .astype(str)
        .unique()
    )
    forecast_model = st.selectbox("Model", model_options)
    selected_summary = scoped.loc[
        (scoped["policy"].astype(str) == policy)
        & (scoped["forecast_model"].astype(str) == forecast_model)
    ].iloc[0]

    st.subheader("Representative Replication")
    st.caption(
        "Trace rows show the configured representative replication only; "
        "summary metrics aggregate across all stochastic lead-time replications."
    )
    columns = st.columns(5)
    columns[0].metric("Fill rate", format_ratio(selected_summary["fill_rate_mean"]))
    columns[1].metric(
        "Cycle service",
        format_ratio(selected_summary["cycle_service_level_mean"]),
    )
    columns[2].metric("Lost units", format_number(selected_summary["lost_units_mean"]))
    columns[3].metric(
        "Avg on hand",
        format_number(selected_summary["avg_on_hand_mean"]),
    )
    columns[4].metric(
        "Operating cost",
        format_number(selected_summary["total_operating_cost_mean"]),
    )

    selected_trace = trace.loc[
        (trace["unique_id"].astype(str) == unique_id)
        & (_date_labels(trace["cutoff"]) == cutoff)
        & (trace["policy"].astype(str) == policy)
        & (trace["forecast_model"].astype(str) == forecast_model)
    ].sort_values("ds")
    st.plotly_chart(_trace_figure(selected_trace), width="stretch")

    metric = st.selectbox(
        "Replication distribution",
        ["fill_rate", "lost_units", "avg_on_hand", "total_operating_cost"],
    )
    selected_replications = replication_metrics.loc[
        (replication_metrics["unique_id"].astype(str) == unique_id)
        & (_date_labels(replication_metrics["cutoff"]) == cutoff)
        & (replication_metrics["policy"].astype(str) == policy)
        & (replication_metrics["forecast_model"].astype(str) == forecast_model)
    ]
    st.plotly_chart(
        px.histogram(selected_replications, x=metric, nbins=20),
        width="stretch",
    )
    st.dataframe(
        selected_trace[
            [
                "ds",
                "starting_on_hand",
                "arrival_units",
                "demand",
                "fulfilled_demand",
                "lost_units",
                "final_order_quantity",
                "expected_arrival_date",
                "ending_on_hand",
                "ending_units_on_order",
                "holding_cost",
                "stockout_cost",
                "ordering_cost",
                "total_operating_cost",
            ]
        ]
    )
    st.caption(
        "M5 provides realized validation demand only. Lead times, costs, inventory "
        "state, MOQ, case pack, and supplier capacity are synthetic scenario fields."
    )


@st.cache_data(show_spinner=False)
def _cached_manifest() -> dict[str, object] | None:
    return load_inventory_manifest()


@st.cache_data(show_spinner=False)
def _cached_summary() -> pd.DataFrame | None:
    return load_inventory_summary()


@st.cache_data(show_spinner=False)
def _cached_trace() -> pd.DataFrame | None:
    return load_inventory_daily_trace()


@st.cache_data(show_spinner=False)
def _cached_replication_metrics() -> pd.DataFrame | None:
    return load_inventory_replication_metrics()


@st.cache_data(show_spinner=False)
def _cached_micro_macro_metrics() -> pd.DataFrame | None:
    return load_inventory_micro_macro_metrics()


@st.cache_data(show_spinner=False)
def _cached_service_target_analysis() -> pd.DataFrame | None:
    return load_service_target_analysis()


@st.cache_data(show_spinner=False)
def _cached_pareto_frontier() -> pd.DataFrame | None:
    return load_pareto_frontier()


@st.cache_data(show_spinner=False)
def _cached_policy_sensitivity() -> pd.DataFrame | None:
    return load_policy_sensitivity()


@st.cache_data(show_spinner=False)
def _cached_policy_analysis() -> dict[str, object] | None:
    return load_inventory_policy_analysis()


@st.cache_data(show_spinner=False)
def _cached_portfolio_sensitivity_summary() -> dict[str, object] | None:
    return load_sensitivity_summary(PORTFOLIO_PREFIX)


def _render_service_cost_tradeoff(
    *,
    micro_macro: pd.DataFrame | None,
    service_target: pd.DataFrame | None,
    pareto: pd.DataFrame | None,
    sensitivity: pd.DataFrame | None,
    policy_analysis: dict[str, object] | None,
    portfolio_sensitivity_summary: dict[str, object] | None,
) -> None:
    st.subheader("Service-Cost Trade-off")
    if portfolio_sensitivity_summary is not None:
        _render_portfolio_sensitivity_summary(portfolio_sensitivity_summary)

    if (
        micro_macro is None
        or service_target is None
        or pareto is None
        or sensitivity is None
        or policy_analysis is None
    ):
        st.info(
            "Service-cost analysis artifacts are missing. Run "
            "`uv run python -m "
            "stockpilot.pipelines.run_inventory_policy_analysis "
            "--config configs/demo.yaml`."
        )
        st.warning(
            "Inventory costs, lead times, inventory states, MOQ, case pack, and "
            "supplier capacity are synthetic scenario values."
        )
        return

    policy_model = micro_macro.loc[
        micro_macro["aggregation_level"] == "policy_model"
    ].copy()
    policy_model["policy_model"] = (
        policy_model["policy"].astype(str)
        + " / "
        + policy_model["forecast_model"].astype(str)
    )
    macro_pareto = pareto.loc[
        pareto["frontier_name"] == "macro_fill_rate_vs_mean_operating_cost",
        ["policy", "forecast_model", "is_pareto_efficient"],
    ].copy()
    policy_model = policy_model.merge(
        macro_pareto,
        on=["policy", "forecast_model"],
        how="left",
        validate="one_to_one",
    )
    policy_model["is_pareto_efficient"] = (
        policy_model["is_pareto_efficient"].fillna(False).astype(bool)
    )
    st.warning(
        "Synthetic scenario: M5 supplies realized demand and prices only. "
        "Lead times, inventory positions, costs, MOQ, case pack, and supplier "
        "capacity are synthetic and should not be interpreted as retailer facts."
    )
    figure = px.scatter(
        policy_model,
        x="macro_mean_series_operating_cost",
        y="macro_mean_series_fill_rate",
        color="policy",
        symbol="is_pareto_efficient",
        hover_name="policy_model",
        hover_data={
            "macro_mean_series_operating_cost": ":.2f",
            "macro_mean_series_fill_rate": ":.2%",
            "micro_fill_rate": ":.2%",
            "micro_total_operating_cost": ":.2f",
        },
    )
    figure.update_layout(
        xaxis_title="Mean operating cost",
        yaxis_title="Macro fill rate",
        yaxis_tickformat=".0%",
        legend_title_text="Policy",
    )
    st.plotly_chart(figure, width="stretch")

    efficient = pareto.loc[pareto["is_pareto_efficient"]].copy()
    st.dataframe(
        _display_table(
            efficient[
                [
                    "frontier_name",
                    "policy",
                    "forecast_model",
                    "x_metric_name",
                    "x_metric_value",
                    "y_metric_name",
                    "y_metric_value",
                ]
            ]
        ),
        width="stretch",
    )

    columns = st.columns(2)
    columns[0].dataframe(
        _display_table(
            policy_model[
                [
                    "policy",
                    "forecast_model",
                    "macro_mean_series_fill_rate",
                    "micro_fill_rate",
                    "macro_mean_series_operating_cost",
                    "micro_total_operating_cost",
                ]
            ]
        ),
        width="stretch",
    )
    target_display = service_target[
        [
            "policy",
            "forecast_model",
            "macro_fill_rate",
            "micro_fill_rate",
            "series_cutoff_fill_rate_attainment_rate",
            "replication_fill_rate_attainment_rate",
            "fill_rate_p05",
            "fill_rate_median",
            "fill_rate_p95",
        ]
    ].copy()
    columns[1].dataframe(_display_table(target_display), width="stretch")

    sensitivity_chart = sensitivity.copy()
    sensitivity_chart["interval"] = (
        sensitivity_chart["interval_level"].astype(float) * 100
    ).round(0).astype(int).astype(str) + "%"
    sensitivity_chart["model_interval"] = (
        sensitivity_chart["forecast_model"].astype(str)
        + " "
        + sensitivity_chart["interval"]
    )
    sensitivity_figure = px.line(
        sensitivity_chart,
        x="service_multiplier",
        y="micro_fill_rate",
        color="model_interval",
        markers=True,
        hover_data={
            "total_operating_cost": ":.2f",
            "total_lost_units": ":.0f",
            "replication_fill_rate_attainment_rate": ":.2%",
        },
    )
    sensitivity_figure.update_layout(
        xaxis_title="Service multiplier",
        yaxis_title="Micro fill rate",
        yaxis_tickformat=".0%",
        legend_title_text="Model and interval",
    )
    st.plotly_chart(sensitivity_figure, width="stretch")
    warnings = policy_analysis.get("warnings")
    if isinstance(warnings, list):
        st.caption(" ".join(str(warning) for warning in warnings))


def _render_portfolio_sensitivity_summary(summary: dict[str, object]) -> None:
    st.caption(
        "Portfolio sensitivity summary loaded from existing artifacts only; "
        "no forecasting, inventory simulation, or sensitivity simulation runs in "
        "Streamlit."
    )
    qualifications = summary.get("qualifications")
    if isinstance(qualifications, list):
        st.warning(" ".join(str(item) for item in qualifications))

    metrics = st.columns(4)
    metrics[0].metric("Portfolio combinations", str(summary.get("combination_count")))

    best_95 = summary.get("overall_lowest_cost_micro_fill_at_least_95", {})
    if isinstance(best_95, dict) and best_95.get("feasible"):
        metrics[1].metric(
            "Lowest cost at 95%", format_number(best_95["total_operating_cost"])
        )
        metrics[2].metric("Micro fill", format_ratio(best_95["micro_fill_rate"]))
        metrics[3].metric("Lost units", format_number(best_95["total_lost_units"]))
        st.write(
            "Lowest-cost 95% portfolio setting: "
            f"{best_95['forecast_model']} "
            f"{float(best_95['interval_level']):.0%} interval, "
            f"lambda {float(best_95['service_multiplier']):.2f}."
        )
    else:
        metrics[1].metric("Lowest cost at 95%", "not met")
        metrics[2].metric("Micro fill", "not met")
        metrics[3].metric("Lost units", "not met")

    lowest = summary.get("lowest_total_operating_cost_by_model_and_target", [])
    if isinstance(lowest, list) and lowest:
        st.dataframe(
            _display_table(
                pd.DataFrame(lowest)[
                    [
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
                ]
            ),
            width="stretch",
        )

    pareto = summary.get("multiobjective_pareto", {})
    if isinstance(pareto, dict):
        efficient = pareto.get("efficient_combinations", [])
        if isinstance(efficient, list) and efficient:
            st.write("Pareto-efficient sensitivity combinations")
            st.dataframe(
                _display_table(pd.DataFrame(efficient)),
                width="stretch",
            )

    macro_micro = summary.get("macro_micro_fill_rate_comparison", {})
    if isinstance(macro_micro, dict):
        flagged = macro_micro.get("flagged_combinations", [])
        count = macro_micro.get("material_difference_count", 0)
        st.write(f"Material macro/micro fill-rate differences: {count}")
        if isinstance(flagged, list) and flagged:
            st.dataframe(
                _display_table(pd.DataFrame(flagged).head(12)),
                width="stretch",
            )

    marginal = summary.get(
        "marginal_operating_cost_per_additional_fill_rate_percentage_point",
        [],
    )
    if isinstance(marginal, list) and marginal:
        st.write("Marginal operating cost per additional micro-fill percentage point")
        st.dataframe(
            _display_table(pd.DataFrame(marginal)),
            width="stretch",
        )


def _trace_figure(trace: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    for column, label, color in (
        ("ending_on_hand", "ending on hand", "#2f4858"),
        ("demand", "demand", "#c44900"),
        ("fulfilled_demand", "fulfilled", "#178f6d"),
        ("lost_units", "lost", "#8f1d2c"),
        ("final_order_quantity", "orders placed", "#4069a6"),
        ("arrival_units", "arrivals", "#7a5c00"),
    ):
        figure.add_trace(
            go.Scatter(
                x=trace["ds"],
                y=trace[column],
                mode="lines+markers",
                name=label,
                line={"color": color, "width": 2},
            )
        )
    figure.update_layout(
        xaxis_title="Date",
        yaxis_title="Units",
        hovermode="x unified",
        legend_title_text="Trace",
    )
    return figure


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


def _display_table(frame: pd.DataFrame) -> pd.DataFrame:
    display = frame.copy()
    for column in display.columns:
        if "fill_rate" in column or "service_level" in column:
            display[column] = display[column].apply(format_ratio)
        elif column.endswith("_cost") or "cost" in column or "value" in column:
            display[column] = display[column].apply(format_number)
    return display
