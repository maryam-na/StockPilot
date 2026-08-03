"""Final Holdout Results page over completed final-evaluation artifacts."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from stockpilot.evaluation.metrics import format_number, format_ratio
from stockpilot.ui.artifact_loader import (
    load_final_evaluation_manifest,
    load_final_interval_metrics,
    load_final_inventory_metrics,
    load_final_optimization_comparison,
    load_final_point_metrics,
    load_final_recovery_readiness,
    load_final_results_summary,
    load_final_selection_report,
    load_final_validation_holdout_comparison,
)


def render() -> None:
    """Render the locked final-holdout report."""
    st.title("Final Holdout Results")
    st.caption(
        "Completed 28-day final temporal holdout, scored after choices were "
        "locked from validation artifacts."
    )
    summary = _cached_summary()
    manifest = _cached_manifest()
    selection = _cached_selection()
    comparison = _cached_comparison()
    point_metrics = _cached_point_metrics()
    interval_metrics = _cached_interval_metrics()
    inventory = _cached_inventory_metrics()
    optimization = _cached_optimization_comparison()
    recovery = _cached_recovery_readiness()
    if (
        summary is None
        or manifest is None
        or selection is None
        or point_metrics is None
        or interval_metrics is None
        or inventory is None
        or optimization is None
    ):
        st.info("Final-holdout result artifacts are incomplete or unavailable.")
        return

    _render_run_cards(summary, manifest, selection)
    _render_key_takeaway(summary)
    _render_locked_choices(manifest)
    _render_validation_holdout(comparison)
    _render_point_models(point_metrics, manifest)
    _render_intervals(interval_metrics)
    _render_inventory(inventory)
    _render_optimization(optimization)
    _render_regret(summary)
    _render_recovery(summary, recovery)


@st.cache_data(show_spinner=False)
def _cached_summary() -> dict[str, Any] | None:
    return load_final_results_summary()


@st.cache_data(show_spinner=False)
def _cached_manifest() -> dict[str, Any] | None:
    return load_final_evaluation_manifest()


@st.cache_data(show_spinner=False)
def _cached_selection() -> dict[str, Any] | None:
    return load_final_selection_report()


@st.cache_data(show_spinner=False)
def _cached_comparison() -> dict[str, Any] | None:
    return load_final_validation_holdout_comparison()


@st.cache_data(show_spinner=False)
def _cached_point_metrics() -> pd.DataFrame | None:
    return load_final_point_metrics()


@st.cache_data(show_spinner=False)
def _cached_interval_metrics() -> pd.DataFrame | None:
    return load_final_interval_metrics()


@st.cache_data(show_spinner=False)
def _cached_inventory_metrics() -> dict[str, Any] | None:
    return load_final_inventory_metrics()


@st.cache_data(show_spinner=False)
def _cached_optimization_comparison() -> dict[str, Any] | None:
    return load_final_optimization_comparison()


@st.cache_data(show_spinner=False)
def _cached_recovery_readiness() -> dict[str, Any] | None:
    return load_final_recovery_readiness()


def _render_run_cards(
    summary: dict[str, Any],
    manifest: dict[str, Any],
    selection: dict[str, Any],
) -> None:
    columns = st.columns(3)
    columns[0].metric("Series", _format_count(selection.get("locked_series_count")))
    columns[1].metric(
        "Artifacts", _format_count(selection.get("validation_artifact_hash_count"))
    )
    columns[2].metric("Final run", _run_state_label(summary.get("run_state")))
    _render_key_value_table(
        [
            ("Training end", summary.get("training_end")),
            (
                "Holdout window",
                (
                    f"{summary.get('final_holdout_start')} to "
                    f"{summary.get('final_holdout_end')}"
                ),
            ),
            ("Run state", summary.get("run_state")),
            ("Configuration SHA-256", manifest.get("configuration_sha256")),
            (
                "Locked-series checksum",
                summary.get("locked_series_checksum_sha256"),
            ),
        ],
        label_column="Run field",
    )


def _render_key_takeaway(summary: dict[str, Any]) -> None:
    selected_policy = summary.get("inventory_selected_policy", {})
    if isinstance(selected_policy, dict):
        micro_fill = format_ratio(selected_policy.get("micro_fill_rate"))
        target = format_ratio(selected_policy.get("target_service_level"))
        status = _service_status(selected_policy.get("average_fill_rate_ge_target"))
        st.info(
            "Key takeaway: this locked final holdout reports the selected policy "
            f"at {micro_fill} micro fill versus the {target} target; service "
            f"status is {status}, with no post-holdout retuning."
        )


def _render_locked_choices(manifest: dict[str, Any]) -> None:
    st.subheader("Locked Choices")
    selected = manifest.get("selected_model_and_benchmarks", {})
    policy = manifest.get("selected_unconstrained_inventory_policy", {})
    optimization_source = manifest.get("separate_optimization_source", {})
    _render_key_value_table(
        [
            ("Primary model", _dict_value(selected, "primary")),
            ("Benchmark model", _dict_value(selected, "benchmark")),
            ("Fallback model", _dict_value(selected, "fallback")),
            ("Inventory policy", _dict_value(policy, "policy")),
            ("Inventory forecast model", _dict_value(policy, "forecast_model")),
            (
                "Interval level",
                _format_ratio_value(_dict_value(policy, "interval_level")),
            ),
            (
                "Service multiplier",
                _format_compact_number(_dict_value(policy, "service_multiplier")),
            ),
            ("Optimization source", _optimization_source_text(optimization_source)),
        ],
        label_column="Locked choice",
    )
    st.caption(
        "The constrained optimization experiment is separate from the selected "
        "probabilistic sensitivity inventory policy."
    )


def _render_validation_holdout(comparison: dict[str, Any] | None) -> None:
    st.subheader("Validation Versus Holdout")
    if comparison is None:
        st.info("Validation-to-holdout comparison artifact is unavailable.")
        return
    point_changes = pd.DataFrame(comparison.get("point_metric_changes", []))
    if not point_changes.empty:
        scoped = point_changes.loc[
            point_changes["metric"].isin(["wape", "revenue_weighted_wape"])
        ].copy()
        st.dataframe(_format_comparison(scoped), width="stretch")
    service_change = comparison.get("inventory_service_level_change", {})
    if isinstance(service_change, dict):
        columns = st.columns(3)
        columns[0].metric(
            "Validation fill",
            format_ratio(service_change.get("validation_selected_micro_fill_rate")),
        )
        columns[1].metric(
            "Holdout fill",
            format_ratio(service_change.get("holdout_selected_micro_fill_rate")),
        )
        columns[2].metric(
            "Target status",
            "missed"
            if service_change.get("holdout_selected_policy_failed_target") is True
            else "met"
            if service_change.get("holdout_selected_policy_failed_target") is False
            else "review",
        )


def _render_point_models(
    point_metrics: pd.DataFrame,
    manifest: dict[str, Any],
) -> None:
    st.subheader("Point Model Comparison")
    overall = point_metrics.loc[
        point_metrics["aggregation_level"].astype(str) == "overall",
        [
            "model",
            "mae",
            "rmse",
            "wape",
            "forecast_bias",
            "revenue_weighted_wape",
            "observation_count",
        ],
    ].sort_values("wape")
    st.dataframe(_format_point_table(overall), width="stretch")
    selected = manifest.get("selected_model_and_benchmarks", {})
    primary_model = _dict_value(selected, "primary")
    if not overall.empty and primary_model is not None:
        best_row = overall.iloc[0]
        best_model = str(best_row["model"])
        primary_text = str(primary_model)
        if best_model != primary_text:
            st.warning(
                f"{best_model} had the best holdout WAPE. {primary_text} remains "
                "the selected primary model because selection was locked before "
                "holdout access."
            )
        else:
            st.success(
                f"{primary_text} remained the best holdout WAPE model after the "
                "locked final evaluation."
            )


def _render_intervals(interval_metrics: pd.DataFrame) -> None:
    st.subheader("Prediction Interval Evaluation")
    overall = interval_metrics.loc[
        interval_metrics["aggregation_level"].astype(str) == "overall",
        [
            "model",
            "nominal_level",
            "empirical_coverage",
            "coverage_gap",
            "mean_interval_width",
            "interval_score",
            "observation_count",
        ],
    ].sort_values(["nominal_level", "model"])
    st.dataframe(_format_interval_table(overall), width="stretch")
    st.caption(
        "These are prediction intervals for demand outcomes, not confidence "
        "intervals for a mean forecast."
    )


def _render_inventory(inventory: dict[str, Any]) -> None:
    st.subheader("Inventory Policy Comparison")
    rows = inventory.get("service_target_analysis", [])
    if isinstance(rows, list):
        table = pd.DataFrame(rows)
        if not table.empty:
            columns = [
                "policy",
                "forecast_model",
                "macro_fill_rate",
                "micro_fill_rate",
                "series_cutoff_fill_rate_attainment_rate",
                "replication_fill_rate_attainment_rate",
                "micro_total_operating_cost",
                "micro_total_lost_units",
            ]
            st.dataframe(
                _format_inventory_table(
                    table[[col for col in columns if col in table]]
                ),
                width="stretch",
            )
    selected = inventory.get("selected_policy_results", {})
    if isinstance(selected, dict):
        service_columns = st.columns(3)
        service_columns[0].metric(
            "Micro fill", format_ratio(selected.get("micro_fill_rate"))
        )
        service_columns[1].metric(
            "Macro fill", format_ratio(selected.get("macro_fill_rate"))
        )
        service_columns[2].metric(
            "Target", _service_status(selected.get("average_fill_rate_ge_target"))
        )
        cost_columns = st.columns(3)
        cost_columns[0].metric(
            "Lost units", _format_count(selected.get("micro_total_lost_units"))
        )
        cost_columns[1].metric(
            "Operating cost",
            _format_money(selected.get("micro_total_operating_cost")),
        )
        cost_columns[2].metric(
            "Purchase value",
            _format_money(selected.get("micro_total_purchase_value")),
        )
    st.warning(
        "Inventory outputs are synthetic lost-sales scenario results, not live "
        "inventory positions or measured merchant costs."
    )


def _render_optimization(optimization: dict[str, Any]) -> None:
    st.subheader("Optimization Scenario Comparison")
    metrics = pd.DataFrame(optimization.get("scenario_source_metrics", []))
    if not metrics.empty:
        columns = [
            "constraint_scenario",
            "source_policy",
            "source_forecast_model",
            "micro_fill_rate",
            "macro_fill_rate",
            "total_operating_cost",
            "lost_units",
            "total_deferred_units",
            "purchase_value",
        ]
        st.dataframe(
            _format_optimization_table(
                metrics[[col for col in columns if col in metrics]]
            ),
            width="stretch",
        )
    solver_status_counts = optimization.get("solver_status_counts")
    if isinstance(solver_status_counts, dict):
        st.dataframe(
            pd.DataFrame(
                [
                    {"solver_status": str(status), "runs": _format_count(count)}
                    for status, count in solver_status_counts.items()
                ]
            ),
            hide_index=True,
            width="stretch",
        )
    st.caption(
        "Optimization uses point_forecast / lightgbm_global allocation under "
        "synthetic constraints. It is not the selected probabilistic policy under "
        "constraints."
    )


def _render_regret(summary: dict[str, Any]) -> None:
    st.subheader("What Did Not Generalize As Expected?")
    selected_policy = summary.get("inventory_selected_policy", {})
    if isinstance(selected_policy, dict):
        micro_fill = format_ratio(selected_policy.get("micro_fill_rate"))
        target = format_ratio(selected_policy.get("target_service_level"))
        status = (
            "missed"
            if selected_policy.get("average_fill_rate_ge_target") is False
            else "met"
            if selected_policy.get("average_fill_rate_ge_target") is True
            else "requires review"
        )
        st.write(
            "The selected inventory policy recorded final-holdout micro fill "
            f"of {micro_fill} against the locked {target} service target; "
            f"target status: {status}."
        )
    st.write(
        "No reselection, retuning, service-multiplier change, or policy adjustment "
        "was made after observing holdout results."
    )
    for note in _selection_regret_notes(summary):
        st.info(note)


def _render_recovery(
    summary: dict[str, Any],
    recovery: dict[str, Any] | None,
) -> None:
    st.subheader("Recovery Execution Disclosure")
    attempt_history = summary.get("attempt_history", [])
    if isinstance(attempt_history, list):
        st.dataframe(pd.DataFrame(attempt_history), width="stretch")
    if recovery is not None:
        cause = recovery.get("exact_failure_cause", {})
        exposure = recovery.get("holdout_results_exposure", {})
        scientific_settings = recovery.get("scientific_settings_unchanged", {})
        _render_key_value_table(
            [
                ("First attempt failure stage", _dict_value(cause, "failed_stage")),
                ("First attempt exception", _dict_value(cause, "message")),
                (
                    "Holdout results exposed before recovery",
                    _holdout_results_exposed(exposure),
                ),
                (
                    "Scientific settings changed between attempts",
                    _dict_value(scientific_settings, "unchanged_confirmation") is False,
                ),
            ],
            label_column="Recovery field",
        )
    st.caption(
        "The first authorized execution failed after target access without usable "
        "or exposed result artifacts. One explicitly authorized controlled "
        "recovery completed successfully."
    )


def _format_point_table(frame: pd.DataFrame) -> pd.DataFrame:
    display = frame.copy()
    for column in ("wape", "forecast_bias", "revenue_weighted_wape"):
        display[column] = display[column].map(format_ratio)
    for column in ("mae", "rmse"):
        display[column] = display[column].map(format_number)
    return display


def _format_interval_table(frame: pd.DataFrame) -> pd.DataFrame:
    display = frame.copy()
    for column in ("nominal_level", "empirical_coverage", "coverage_gap"):
        display[column] = display[column].map(format_ratio)
    for column in ("mean_interval_width", "interval_score"):
        display[column] = display[column].map(format_number)
    return display


def _format_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    display = frame.copy()
    for column in ("validation_value", "holdout_value", "absolute_difference"):
        display[column] = display[column].map(format_ratio)
    return display


def _format_inventory_table(frame: pd.DataFrame) -> pd.DataFrame:
    display = frame.copy()
    for column in display.columns:
        if "fill" in column or "rate" in column:
            display[column] = display[column].map(format_ratio)
        elif "cost" in column or "units" in column:
            display[column] = display[column].map(format_number)
    return display


def _format_optimization_table(frame: pd.DataFrame) -> pd.DataFrame:
    display = frame.copy()
    for column in display.columns:
        if "fill_rate" in column:
            display[column] = display[column].map(format_ratio)
        elif "cost" in column or "units" in column or "value" in column:
            display[column] = display[column].map(format_number)
    return display


def _render_key_value_table(
    rows: list[tuple[str, object]],
    *,
    label_column: str = "Field",
    value_column: str = "Value",
) -> None:
    st.dataframe(
        pd.DataFrame(
            [
                {label_column: label, value_column: _display_value(value)}
                for label, value in rows
            ]
        ),
        hide_index=True,
        width="stretch",
    )


def _display_value(value: object) -> str:
    if value is None:
        return "unavailable"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int | float):
        return _format_compact_number(value)
    return str(value)


def _format_ratio_value(value: object) -> str:
    return format_ratio(value) if isinstance(value, int | float) else "unavailable"


def _format_compact_number(value: object) -> str:
    if not isinstance(value, int | float):
        return "unavailable"
    numeric = float(value)
    if numeric.is_integer():
        return f"{numeric:,.0f}"
    return f"{numeric:,.2f}".rstrip("0").rstrip(".")


def _format_count(value: object) -> str:
    if not isinstance(value, int | float):
        return "unavailable"
    return f"{float(value):,.0f}"


def _format_money(value: object) -> str:
    if not isinstance(value, int | float):
        return "unavailable"
    return f"{float(value):,.2f}"


def _service_status(value: object) -> str:
    if value is True:
        return "met"
    if value is False:
        return "missed"
    return "review"


def _run_state_label(value: object) -> str:
    labels = {
        "evaluation_complete": "complete",
        "recovery_evaluation_complete": "complete",
    }
    return labels.get(str(value), str(value))


def _optimization_source_text(value: object) -> str:
    if not isinstance(value, dict):
        return "unavailable"
    policy = value.get("source_policy")
    model = value.get("source_forecast_model")
    if policy is None and model is None:
        return "unavailable"
    return f"{policy or 'unknown policy'} / {model or 'unknown model'}"


def _selection_regret_notes(summary: dict[str, Any]) -> list[str]:
    regret = summary.get("selection_regret", [])
    if isinstance(regret, list):
        return [str(note) for note in regret]
    if isinstance(regret, dict):
        notes = regret.get("notes", [])
        if isinstance(notes, list):
            return [str(note) for note in notes]
    return []


def _holdout_results_exposed(exposure: object) -> bool | str:
    if not isinstance(exposure, dict):
        return "unavailable"
    result_keys = (
        "holdout_interval_metrics_written",
        "holdout_point_metrics_written",
        "inventory_metrics_written",
        "model_rankings_written",
        "optimization_metrics_written",
        "partial_result_summaries_written",
        "terminal_output_contained_holdout_results",
        "usable_holdout_results_produced",
    )
    return any(bool(exposure.get(key)) for key in result_keys)


def _dict_value(value: object, key: str) -> object:
    if isinstance(value, dict):
        return value.get(key)
    return None
