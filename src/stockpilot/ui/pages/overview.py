"""Executive Overview page for the StockPilot Streamlit app."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pandas as pd
import streamlit as st

from stockpilot.data.quality import format_percentage
from stockpilot.evaluation.metrics import format_ratio
from stockpilot.paths import expected_raw_file_paths, processed_data_dir, project_root
from stockpilot.ui.artifact_loader import (
    final_evaluation_artifact_status,
    inventory_analysis_artifact_status,
    load_backtest_manifest,
    load_candidate_manifest,
    load_final_evaluation_manifest,
    load_final_point_metrics,
    load_final_results_summary,
    load_final_run_state,
    load_final_selection_report,
    load_inventory_manifest,
    load_optimization_manifest,
    load_probabilistic_manifest,
    load_release_manifest,
)


@dataclass(frozen=True)
class RawFileStatus:
    """Presence status for one immutable raw input file."""

    name: str
    path: Path
    exists: bool


def raw_file_statuses() -> tuple[RawFileStatus, ...]:
    """Check required raw file presence without reading CSV contents."""
    return tuple(
        RawFileStatus(name=path.name, path=path, exists=path.exists())
        for path in expected_raw_file_paths()
    )


def demo_manifest_path() -> Path:
    """Return the expected prepared demo manifest path."""
    return processed_data_dir() / "m5_demo_manifest.json"


def load_demo_manifest() -> dict[str, Any] | None:
    """Load the small demo manifest JSON if it exists."""
    manifest_path = demo_manifest_path()
    if not manifest_path.exists():
        return None
    return cast(dict[str, Any], json.loads(manifest_path.read_text(encoding="utf-8")))


def application_status(manifest: dict[str, Any] | None) -> dict[str, bool]:
    """Derive user-facing application status from raw and artifact presence."""
    raw_data_available = all(status.exists for status in raw_file_statuses())
    baseline_manifest = load_backtest_manifest()
    candidate_manifest = load_candidate_manifest()
    probabilistic_manifest = load_probabilistic_manifest()
    inventory_manifest = load_inventory_manifest()
    optimization_manifest = load_optimization_manifest()
    final_run_state = load_final_run_state()
    final_state = str(final_run_state.get("state", "")) if final_run_state else ""
    final_complete = (
        final_state in {"evaluation_complete", "recovery_evaluation_complete"}
        and final_evaluation_artifact_status().exists
    )
    return {
        "raw_data_available": raw_data_available,
        "data_prepared": _prepared_artifacts_exist(manifest),
        "baseline_backtesting_complete": _baseline_artifacts_exist(baseline_manifest),
        "candidate_model_backtesting_complete": _candidate_artifacts_exist(
            candidate_manifest
        ),
        "probabilistic_backtesting_complete": _probabilistic_artifacts_exist(
            probabilistic_manifest
        ),
        "forecasting_artifacts_available": _candidate_artifacts_exist(
            candidate_manifest
        ),
        "prediction_intervals_available": _probabilistic_artifacts_exist(
            probabilistic_manifest
        ),
        "inventory_simulation_complete": _inventory_artifacts_exist(inventory_manifest),
        "replenishment_recommendations_complete": _inventory_artifacts_exist(
            inventory_manifest
        ),
        "service_cost_analysis_complete": inventory_analysis_artifact_status().exists,
        "constrained_optimization_complete": _optimization_artifacts_exist(
            optimization_manifest
        ),
        "final_evaluation_complete": final_complete,
    }


def render() -> None:
    """Render the executive release overview."""
    st.title("StockPilot")
    st.caption(
        "Portfolio-scale multi-SKU demand forecasting and inventory "
        "decision-support on M5 retail data with synthetic logistics scenarios."
    )

    final_summary = _cached_final_results_summary()
    final_manifest = _cached_final_manifest()
    selection_report = _cached_selection_report()
    final_point_metrics = _cached_final_point_metrics()
    release_manifest = _cached_release_manifest()
    status = application_status(load_demo_manifest())

    st.markdown(
        "`M5 retail data`  `synthetic logistics assumptions`  "
        "`final temporal holdout`  `no post-holdout tuning`"
    )
    _render_status_cards(
        status=status,
        final_summary=final_summary,
        final_manifest=final_manifest,
        selection_report=selection_report,
        final_point_metrics=final_point_metrics,
        release_manifest=release_manifest,
    )
    if final_summary is not None:
        _render_key_takeaway(final_summary)

    st.subheader("Locked Scientific Narrative")
    if final_manifest is None or final_summary is None:
        st.info("Final result artifacts are not available.")
    else:
        selected = final_manifest.get("selected_model_and_benchmarks", {})
        policy = final_manifest.get("selected_unconstrained_inventory_policy", {})
        _render_key_value_table(
            [
                (
                    "Primary model selected before holdout",
                    _dict_value(selected, "primary"),
                ),
                ("Benchmark model", _dict_value(selected, "benchmark")),
                ("Fallback model", _dict_value(selected, "fallback")),
                ("Selected inventory policy", _dict_value(policy, "policy")),
                ("Selected inventory model", _dict_value(policy, "forecast_model")),
                ("Interval level", _ratio_text(_dict_value(policy, "interval_level"))),
                (
                    "Service multiplier",
                    _compact_number(_dict_value(policy, "service_multiplier")),
                ),
            ],
            label_column="Locked choice",
        )
        for note in _selection_regret_notes(final_summary):
            st.warning(note)
        st.caption(
            "Holdout differences are shown as locked evaluation results, not as "
            "post-holdout model or policy changes."
        )

    st.subheader("Artifact Status")
    st.dataframe(
        pd.DataFrame(
            [{"state": key, "available": value} for key, value in status.items()]
        ),
        width="stretch",
    )
    st.caption(
        "The app reads prepared artifacts only. It does not fit models, calibrate "
        "intervals, run inventory simulations, call OR-Tools, or mutate artifacts "
        "during page reruns."
    )

    st.subheader("Raw Input Guardrails")
    for raw_status in raw_file_statuses():
        if raw_status.exists:
            st.success(f"{raw_status.name} is present and treated as immutable.")
        else:
            st.error(f"{raw_status.name} is missing.")

    manifest = load_demo_manifest()
    if manifest is not None:
        quality_metrics = manifest.get("data_quality_metrics", {})
        if isinstance(quality_metrics, dict):
            missing_price_rate = quality_metrics.get("missing_price_rate")
            if isinstance(missing_price_rate, int | float):
                st.metric(
                    "Demo missing price",
                    format_percentage(float(missing_price_rate)),
                )
                st.caption(
                    "Stored as `missing_price_rate`, a fraction from 0 to 1; "
                    "displayed here as a human-readable percentage."
                )

    st.warning(
        "Inventory, lead-time, cost, budget, capacity, and optimization fields are "
        "synthetic scenario variables. They are not observed M5 or merchant "
        "operations data."
    )


@st.cache_data(show_spinner=False)
def _cached_final_results_summary() -> dict[str, Any] | None:
    return load_final_results_summary()


@st.cache_data(show_spinner=False)
def _cached_final_manifest() -> dict[str, Any] | None:
    return load_final_evaluation_manifest()


@st.cache_data(show_spinner=False)
def _cached_selection_report() -> dict[str, Any] | None:
    return load_final_selection_report()


@st.cache_data(show_spinner=False)
def _cached_final_point_metrics() -> pd.DataFrame | None:
    return load_final_point_metrics()


@st.cache_data(show_spinner=False)
def _cached_release_manifest() -> dict[str, Any] | None:
    return load_release_manifest()


def _render_status_cards(
    *,
    status: dict[str, bool],
    final_summary: dict[str, Any] | None,
    final_manifest: dict[str, Any] | None,
    selection_report: dict[str, Any] | None,
    final_point_metrics: pd.DataFrame | None,
    release_manifest: dict[str, Any] | None,
) -> None:
    selected_policy = _selected_policy_results(final_summary)
    lightgbm_wape = _overall_metric(final_point_metrics, "lightgbm_global", "wape")
    store_count = _store_count(selection_report)
    validation_windows = _validation_window_count(selection_report)
    primary_model = _nested_text(
        final_manifest,
        "selected_model_and_benchmarks",
        "primary",
        default="unavailable",
    )
    final_state = (
        str(final_summary.get("run_state", "unavailable"))
        if final_summary
        else "unavailable"
    )
    tests = _test_count(release_manifest)

    row_one = st.columns(4)
    row_one[0].metric("Series", _integer_text(_locked_series_count(selection_report)))
    row_one[1].metric("Stores", _integer_text(store_count))
    row_one[2].metric("Windows", _integer_text(validation_windows))
    row_one[3].metric("Primary", _model_label(primary_model))

    row_two = st.columns(5)
    row_two[0].metric("Holdout WAPE", format_ratio(lightgbm_wape))
    row_two[1].metric(
        "Policy fill",
        format_ratio(selected_policy.get("micro_fill_rate")),
    )
    row_two[2].metric(
        "Service target",
        "missed"
        if selected_policy.get("average_fill_rate_ge_target") is False
        else "review",
    )
    row_two[3].metric("Tests", tests)
    row_two[4].metric("Final run", _run_state_label(final_state))
    st.caption(
        f"Primary model: `{primary_model}`. Final evaluation state: `{final_state}`."
    )
    if not status["final_evaluation_complete"]:
        st.warning("Final-evaluation artifacts are incomplete or unavailable.")


def _render_key_takeaway(final_summary: dict[str, Any]) -> None:
    selected_policy = _selected_policy_results(final_summary)
    micro_fill = format_ratio(selected_policy.get("micro_fill_rate"))
    target = format_ratio(selected_policy.get("target_service_level"))
    notes = _selection_regret_notes(final_summary)
    if notes:
        st.info(f"Key takeaway: {notes[0]}")
    elif micro_fill != "undefined" and target != "undefined":
        st.info(
            "Key takeaway: final holdout keeps the locked selections visible; "
            f"the selected policy recorded {micro_fill} micro fill against the "
            f"{target} target without post-holdout retuning."
        )


def _selected_policy_results(
    final_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    if final_summary is None:
        return {}
    selected = final_summary.get("inventory_selected_policy")
    if isinstance(selected, dict):
        return selected
    return {}


def _selection_regret_notes(final_summary: dict[str, Any]) -> list[str]:
    regret = final_summary.get("selection_regret", [])
    if isinstance(regret, list):
        return [str(note) for note in regret]
    if isinstance(regret, dict):
        notes = regret.get("notes", [])
        if isinstance(notes, list):
            return [str(note) for note in notes]
    return []


def _overall_metric(
    metrics: pd.DataFrame | None,
    model: str,
    column: str,
) -> float | None:
    if metrics is None or metrics.empty or column not in metrics.columns:
        return None
    rows = metrics.loc[
        (metrics["aggregation_level"].astype(str) == "overall")
        & (metrics["model"].astype(str) == model)
    ]
    if rows.empty:
        return None
    value = rows.iloc[0][column]
    if isinstance(value, int | float):
        return float(value)
    return None


def _store_count(selection_report: dict[str, Any] | None) -> int | None:
    selected = _selected_unique_ids(selection_report)
    if not selected:
        return None
    stores = {unique_id.rsplit("__", maxsplit=1)[-1] for unique_id in selected}
    return len(stores)


def _validation_window_count(selection_report: dict[str, Any] | None) -> int | None:
    forecast_metrics = (
        selection_report.get("forecast_validation_metrics")
        if selection_report is not None
        else None
    )
    if isinstance(forecast_metrics, list) and forecast_metrics:
        windows = {
            row.get("validation_window")
            for row in forecast_metrics
            if isinstance(row, dict) and row.get("validation_window") is not None
        }
        if windows:
            return len(windows)
    return 4 if selection_report is not None else None


def _locked_series_count(selection_report: dict[str, Any] | None) -> int | None:
    if selection_report is None:
        return None
    count = selection_report.get("locked_series_count")
    return int(count) if isinstance(count, int | float) else None


def _selected_unique_ids(selection_report: dict[str, Any] | None) -> list[str]:
    if selection_report is None:
        return []
    selected = selection_report.get("selected_unique_ids", [])
    if not isinstance(selected, list):
        return []
    return [str(unique_id) for unique_id in selected]


def _nested_text(
    payload: dict[str, Any] | None,
    section: str,
    key: str,
    *,
    default: str,
) -> str:
    if payload is None:
        return default
    section_value = payload.get(section)
    if not isinstance(section_value, dict):
        return default
    value = section_value.get(key)
    return str(value) if value is not None else default


def _integer_text(value: int | None) -> str:
    return "unavailable" if value is None else str(value)


def _dict_value(value: object, key: str) -> object:
    if isinstance(value, dict):
        return value.get(key)
    return None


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
        return _compact_number(value)
    return str(value)


def _ratio_text(value: object) -> str:
    return format_ratio(value) if isinstance(value, int | float) else "unavailable"


def _compact_number(value: object) -> str:
    if not isinstance(value, int | float):
        return "unavailable"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return f"{float(value):,.2f}".rstrip("0").rstrip(".")


def _model_label(model: object) -> str:
    labels = {
        "lightgbm_global": "LightGBM",
        "autoets_7": "AutoETS",
        "seasonal_naive_7": "Seasonal naive",
    }
    return labels.get(str(model), str(model))


def _run_state_label(state: object) -> str:
    labels = {
        "evaluation_complete": "complete",
        "recovery_evaluation_complete": "complete",
    }
    return labels.get(str(state), str(state))


def _test_count(release_manifest: dict[str, Any] | None) -> str:
    if release_manifest is None:
        return "pending release check"
    count = release_manifest.get("test_count")
    if isinstance(count, int):
        return str(count)
    quality = release_manifest.get("quality_check_results")
    if isinstance(quality, dict):
        pytest_result = quality.get("pytest")
        if isinstance(pytest_result, dict):
            parsed_count = pytest_result.get("test_count")
            if isinstance(parsed_count, int):
                return str(parsed_count)
    return "recorded"


def _prepared_artifacts_exist(manifest: dict[str, Any] | None) -> bool:
    return _manifest_output_paths_exist(
        manifest,
        {"observations", "series_metadata", "data_quality", "manifest"},
    )


def _baseline_artifacts_exist(manifest: dict[str, Any] | None) -> bool:
    return _manifest_output_paths_exist(
        manifest,
        {
            "forecasts",
            "metrics_parquet",
            "metrics_json",
            "manifest",
            "series_segments",
        },
    )


def _candidate_artifacts_exist(manifest: dict[str, Any] | None) -> bool:
    return _manifest_output_paths_exist(
        manifest,
        {
            "forecasts",
            "metrics_parquet",
            "metrics_json",
            "manifest",
            "diagnostics",
            "feature_contract",
            "feature_importance",
        },
    )


def _probabilistic_artifacts_exist(manifest: dict[str, Any] | None) -> bool:
    return _manifest_output_paths_exist(
        manifest,
        {
            "forecasts",
            "interval_metrics_parquet",
            "interval_metrics_json",
            "calibration_summary",
            "manifest",
            "diagnostics",
        },
    )


def _inventory_artifacts_exist(manifest: dict[str, Any] | None) -> bool:
    return _manifest_output_paths_exist(
        manifest,
        {
            "logistics_scenarios",
            "lead_time_draws",
            "replication_metrics",
            "summary",
            "daily_trace",
            "replenishment_recommendations",
            "comparison",
            "manifest",
        },
    )


def _optimization_artifacts_exist(manifest: dict[str, Any] | None) -> bool:
    return _manifest_output_paths_exist(
        manifest,
        {
            "portfolio_constraints",
            "decisions",
            "run_summary",
            "optimized_replication_metrics",
            "optimized_summary",
            "optimized_daily_trace",
            "comparison",
            "manifest",
        },
    )


def _manifest_output_paths_exist(
    manifest: dict[str, Any] | None,
    required_keys: set[str],
) -> bool:
    if manifest is None:
        return False
    output_paths = manifest.get("output_paths")
    if not isinstance(output_paths, dict):
        return False
    if set(output_paths) < required_keys:
        return False
    root = project_root()
    resolved_root = root.resolve()
    for value in output_paths.values():
        relative_path = Path(str(value))
        if relative_path.is_absolute():
            return False
        candidate = (root / relative_path).resolve()
        try:
            candidate.relative_to(resolved_root)
        except ValueError:
            return False
        if not candidate.exists():
            return False
    return True
