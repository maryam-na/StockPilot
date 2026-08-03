"""Constrained Optimization page over precomputed optimization artifacts."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from stockpilot.evaluation.metrics import format_number, format_ratio
from stockpilot.ui.artifact_loader import (
    load_optimization_comparison,
    load_optimization_constraints,
    load_optimization_decisions,
    load_optimization_manifest,
    load_optimization_run_summary,
)


def render() -> None:
    """Render precomputed constrained optimization results."""
    st.title("Constrained Optimization")
    st.caption(
        "Portfolio-level synthetic budget and capacity allocation over validation "
        "windows."
    )
    manifest = _cached_manifest()
    constraints = _cached_constraints()
    decisions = _cached_decisions()
    run_summary = _cached_run_summary()
    comparison = _cached_comparison()
    if (
        manifest is None
        or constraints is None
        or decisions is None
        or run_summary is None
        or comparison is None
    ):
        st.info(
            "Constrained optimization artifacts are missing. Run "
            "`uv run python -m stockpilot.pipelines.run_replenishment_optimization "
            "--config configs/demo.yaml`."
        )
        st.warning(
            "Budgets, capacities, lead times, costs, inventory positions, MOQ, "
            "case packs, and supplier caps are synthetic scenario values."
        )
        return

    decisions = _normalize_dates(decisions, "cutoff", "review_date")
    run_summary = _normalize_dates(run_summary, "cutoff", "review_date")
    constraints = _normalize_dates(constraints, "cutoff", "review_date")
    _render_warnings(manifest)
    _render_portfolio_charts(comparison)

    stores = sorted(run_summary["store_id"].astype(str).unique())
    store = st.selectbox("Store", stores)
    scoped_runs = run_summary.loc[run_summary["store_id"].astype(str) == store].copy()
    cutoff = st.selectbox("Validation cutoff", _date_options(scoped_runs, "cutoff"))
    scoped_runs = scoped_runs.loc[_date_labels(scoped_runs["cutoff"]) == cutoff]
    source_policy = st.selectbox(
        "Source policy",
        sorted(scoped_runs["source_policy"].astype(str).unique()),
    )
    scoped_runs = scoped_runs.loc[
        scoped_runs["source_policy"].astype(str) == source_policy
    ]
    source_model = st.selectbox(
        "Source model",
        sorted(scoped_runs["source_forecast_model"].astype(str).unique()),
    )
    scoped_runs = scoped_runs.loc[
        scoped_runs["source_forecast_model"].astype(str) == source_model
    ]
    scenario = st.selectbox(
        "Constraint scenario",
        sorted(scoped_runs["constraint_scenario"].astype(str).unique()),
    )
    scoped_runs = scoped_runs.loc[
        scoped_runs["constraint_scenario"].astype(str) == scenario
    ]
    replication = st.selectbox(
        "Replication",
        sorted(scoped_runs["replication"].astype(int).unique()),
    )
    scoped_runs = scoped_runs.loc[scoped_runs["replication"].astype(int) == replication]
    review_date = st.selectbox("Review date", _date_options(scoped_runs, "review_date"))
    selected_run = scoped_runs.loc[
        _date_labels(scoped_runs["review_date"]) == review_date
    ].iloc[0]
    selected_decisions = _selected_decisions(
        decisions=decisions,
        selected_run=selected_run,
    )
    _render_run_metrics(selected_run)
    _render_constraint_detail(constraints, selected_run)
    _render_decision_charts(selected_decisions)
    display = _decision_display(selected_decisions)
    st.dataframe(display, width="stretch")
    st.download_button(
        "Download CSV",
        data=display.to_csv(index=False).encode("utf-8"),
        file_name="stockpilot_constrained_optimization_decisions.csv",
        mime="text/csv",
    )


@st.cache_data(show_spinner=False)
def _cached_manifest() -> dict[str, object] | None:
    return load_optimization_manifest()


@st.cache_data(show_spinner=False)
def _cached_constraints() -> pd.DataFrame | None:
    return load_optimization_constraints()


@st.cache_data(show_spinner=False)
def _cached_decisions() -> pd.DataFrame | None:
    return load_optimization_decisions()


@st.cache_data(show_spinner=False)
def _cached_run_summary() -> pd.DataFrame | None:
    return load_optimization_run_summary()


@st.cache_data(show_spinner=False)
def _cached_comparison() -> dict[str, object] | None:
    return load_optimization_comparison()


def _render_warnings(manifest: dict[str, object]) -> None:
    st.warning(
        "Synthetic scenario: budgets, unit capacities, costs, inventory states, "
        "MOQ, case packs, supplier caps, and lead times are synthetic. Results "
        "are validation backtests, not live merchant outcomes."
    )
    st.caption(
        "The optimizer uses forecast-derived target gaps and target-shortfall "
        "proxies. Realized validation demand is used only after decisions for "
        "retrospective evaluation."
    )
    warnings = manifest.get("warnings")
    if isinstance(warnings, list):
        st.caption(" ".join(str(warning) for warning in warnings))


def _render_portfolio_charts(comparison: dict[str, object]) -> None:
    metrics = pd.DataFrame(comparison.get("scenario_source_metrics", []))
    pareto = pd.DataFrame(comparison.get("constrained_pareto_frontier", []))
    if metrics.empty:
        return
    metrics["source"] = (
        metrics["source_policy"].astype(str)
        + " / "
        + metrics["source_forecast_model"].astype(str)
    )
    st.subheader("Service and Cost")
    figure = px.scatter(
        metrics,
        x="total_operating_cost",
        y="micro_fill_rate",
        color="constraint_scenario",
        symbol="source_policy",
        hover_name="source",
        hover_data={
            "macro_fill_rate": ":.2%",
            "lost_units": ":.0f",
            "purchase_value": ":.2f",
            "total_deferred_units": ":.0f",
        },
    )
    figure.update_layout(
        xaxis_title="Total operating cost",
        yaxis_title="Micro fill rate",
        yaxis_tickformat=".0%",
    )
    st.plotly_chart(figure, width="stretch")

    columns = st.columns(2)
    columns[0].dataframe(
        _format_metric_table(
            metrics[
                [
                    "constraint_scenario",
                    "source_policy",
                    "source_forecast_model",
                    "macro_fill_rate",
                    "micro_fill_rate",
                    "lost_units",
                    "total_operating_cost",
                    "purchase_value",
                    "total_deferred_units",
                ]
            ]
        ),
        width="stretch",
    )
    if not pareto.empty:
        efficient = pareto.loc[pareto["is_pareto_efficient"]].copy()
        columns[1].dataframe(
            _format_metric_table(
                efficient[
                    [
                        "frontier_name",
                        "constraint_scenario",
                        "source_policy",
                        "source_forecast_model",
                        "x_metric_name",
                        "x_metric_value",
                        "y_metric_name",
                        "y_metric_value",
                    ]
                ]
            ),
            width="stretch",
        )

    service = _service_impact(metrics)
    if not service.empty:
        impact_figure = px.bar(
            service,
            x="source",
            y="micro_fill_rate_delta",
            color="constraint_scenario",
            barmode="group",
            hover_data={
                "total_operating_cost_delta": ":.2f",
                "lost_units_delta": ":.0f",
                "total_deferred_units": ":.0f",
            },
        )
        impact_figure.update_layout(
            xaxis_title="Source policy/model",
            yaxis_title="Micro fill-rate change versus nonbinding",
            yaxis_tickformat=".0%",
        )
        st.plotly_chart(impact_figure, width="stretch")


def _render_run_metrics(selected_run: pd.Series) -> None:
    st.subheader("Selected Solver Run")
    columns = st.columns(6)
    columns[0].metric("Solver status", str(selected_run["solver_status"]))
    columns[1].metric("Objective", format_number(selected_run["objective_value"]))
    columns[2].metric("Budget used", format_number(selected_run["budget_used"]))
    columns[3].metric(
        "Budget utilization",
        format_ratio(selected_run["budget_utilization"]),
    )
    columns[4].metric(
        "Capacity utilization",
        format_ratio(selected_run["capacity_utilization"]),
    )
    columns[5].metric("Solve time", f"{float(selected_run['solve_time_seconds']):.4f}s")
    columns = st.columns(5)
    columns[0].metric(
        "Unconstrained units",
        format_number(selected_run["total_unconstrained_units"]),
    )
    columns[1].metric(
        "Optimized units",
        format_number(selected_run["total_optimized_units"]),
    )
    columns[2].metric(
        "Deferred units", format_number(selected_run["total_deferred_units"])
    )
    columns[3].metric(
        "Activated orders", format_number(selected_run["activated_order_count"])
    )
    columns[4].metric("SKU count", format_number(selected_run["sku_count"]))


def _render_constraint_detail(
    constraints: pd.DataFrame,
    selected_run: pd.Series,
) -> None:
    constraint = constraints.loc[
        (constraints["store_id"].astype(str) == str(selected_run["store_id"]))
        & (_date_labels(constraints["cutoff"]) == _date_label(selected_run["cutoff"]))
        & (constraints["replication"].astype(int) == int(selected_run["replication"]))
        & (
            constraints["review_event_index"].astype(int)
            == int(selected_run["review_event_index"])
        )
        & (
            constraints["constraint_scenario"].astype(str)
            == str(selected_run["constraint_scenario"])
        )
    ].iloc[0]
    st.write(
        {
            "review_budget": format_number(constraint["review_budget"]),
            "receiving_capacity": format_number(constraint["receiving_capacity"]),
            "warehouse_capacity_units": format_number(
                constraint["warehouse_capacity_units"]
            ),
            "available_storage_capacity": format_number(
                constraint["available_storage_capacity"]
            ),
            "effective_unit_capacity": format_number(
                constraint["effective_unit_capacity"]
            ),
        }
    )


def _render_decision_charts(selected_decisions: pd.DataFrame) -> None:
    chart_rows = selected_decisions.sort_values(
        "deferred_units",
        ascending=False,
    ).head(30)
    quantity_chart = chart_rows.melt(
        id_vars=["unique_id"],
        value_vars=["unconstrained_order_quantity", "optimized_order_quantity"],
        var_name="quantity_type",
        value_name="units",
    )
    figure = px.bar(
        quantity_chart,
        x="unique_id",
        y="units",
        color="quantity_type",
        barmode="group",
    )
    figure.update_layout(
        xaxis_title="SKU",
        yaxis_title="Units",
        legend_title_text="Quantity",
    )
    st.plotly_chart(figure, width="stretch")

    budget = chart_rows.loc[chart_rows["allocated_purchase_value"] > 0]
    if not budget.empty:
        budget_figure = px.bar(
            budget,
            x="unique_id",
            y="allocated_purchase_value",
            color="reason_code",
        )
        budget_figure.update_layout(
            xaxis_title="SKU",
            yaxis_title="Allocated purchase value",
            legend_title_text="Reason",
        )
        st.plotly_chart(budget_figure, width="stretch")


def _selected_decisions(
    *,
    decisions: pd.DataFrame,
    selected_run: pd.Series,
) -> pd.DataFrame:
    return decisions.loc[
        (decisions["store_id"].astype(str) == str(selected_run["store_id"]))
        & (_date_labels(decisions["cutoff"]) == _date_label(selected_run["cutoff"]))
        & (decisions["replication"].astype(int) == int(selected_run["replication"]))
        & (
            decisions["review_event_index"].astype(int)
            == int(selected_run["review_event_index"])
        )
        & (decisions["source_policy"].astype(str) == str(selected_run["source_policy"]))
        & (
            decisions["source_forecast_model"].astype(str)
            == str(selected_run["source_forecast_model"])
        )
        & (
            decisions["constraint_scenario"].astype(str)
            == str(selected_run["constraint_scenario"])
        )
    ].sort_values(["deferred_units", "unique_id"], ascending=[False, True])


def _decision_display(decisions: pd.DataFrame) -> pd.DataFrame:
    display = decisions[
        [
            "unique_id",
            "inventory_position",
            "target_gap",
            "unconstrained_order_quantity",
            "optimized_order_quantity",
            "allocation_ratio",
            "deferred_units",
            "purchase_cost_per_unit",
            "allocated_purchase_value",
            "urgency_multiplier",
            "reason_code",
            "solver_status",
        ]
    ].copy()
    display["allocation_ratio"] = display["allocation_ratio"].apply(format_ratio)
    for column in (
        "purchase_cost_per_unit",
        "allocated_purchase_value",
        "urgency_multiplier",
    ):
        display[column] = display[column].apply(format_number)
    return display


def _service_impact(metrics: pd.DataFrame) -> pd.DataFrame:
    baseline = metrics.loc[metrics["constraint_scenario"] == "nonbinding"].copy()
    if baseline.empty:
        return pd.DataFrame()
    baseline = baseline[
        [
            "source_policy",
            "source_forecast_model",
            "micro_fill_rate",
            "total_operating_cost",
            "lost_units",
        ]
    ].rename(
        columns={
            "micro_fill_rate": "baseline_micro_fill_rate",
            "total_operating_cost": "baseline_total_operating_cost",
            "lost_units": "baseline_lost_units",
        }
    )
    constrained = metrics.loc[
        metrics["constraint_scenario"].isin(["balanced", "tight"])
    ].copy()
    if constrained.empty:
        return pd.DataFrame()
    constrained = constrained.merge(
        baseline,
        on=["source_policy", "source_forecast_model"],
        how="left",
        validate="many_to_one",
    )
    constrained["micro_fill_rate_delta"] = (
        constrained["micro_fill_rate"] - constrained["baseline_micro_fill_rate"]
    )
    constrained["total_operating_cost_delta"] = (
        constrained["total_operating_cost"]
        - constrained["baseline_total_operating_cost"]
    )
    constrained["lost_units_delta"] = (
        constrained["lost_units"] - constrained["baseline_lost_units"]
    )
    return constrained


def _normalize_dates(frame: pd.DataFrame, *columns: str) -> pd.DataFrame:
    normalized = frame.copy()
    for column in columns:
        if column in normalized.columns:
            normalized[column] = pd.to_datetime(normalized[column], errors="coerce")
    return normalized


def _date_options(frame: pd.DataFrame, column: str) -> list[str]:
    return sorted(_date_labels(frame[column]).unique().tolist())


def _date_label(value: object) -> str:
    return str(pd.Timestamp(value).date())


def _date_labels(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce").dt.date.astype(str)


def _format_metric_table(frame: pd.DataFrame) -> pd.DataFrame:
    display = frame.copy()
    for column in display.columns:
        if "fill_rate" in column or "utilization" in column:
            display[column] = display[column].apply(format_ratio)
        elif (
            column.endswith("_cost")
            or "cost" in column
            or "value" in column
            or "units" in column
        ):
            display[column] = display[column].apply(format_number)
    return display
