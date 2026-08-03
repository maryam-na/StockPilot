"""Lightweight artifact readers for Streamlit pages."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pandas as pd

from stockpilot.paths import artifacts_dir, processed_data_dir, project_root

DEMO_PREFIX = "m5_demo"
FINAL_PREFIX = "m5_final"
METRIC_SUMMARY_SECTIONS = (
    "overall",
    "by_validation_window",
    "by_horizon_step",
    "by_demand_volume_segment",
    "by_intermittent_status",
)


@dataclass(frozen=True)
class BaselineArtifactStatus:
    """Presence status for baseline backtest artifacts."""

    forecasts: Path
    metrics_json: Path
    metrics_parquet: Path
    manifest: Path
    series_segments: Path

    @property
    def exists(self) -> bool:
        """Return whether every baseline artifact exists."""
        return all(
            path.exists()
            for path in (
                self.forecasts,
                self.metrics_json,
                self.metrics_parquet,
                self.manifest,
                self.series_segments,
            )
        )


@dataclass(frozen=True)
class CandidateArtifactStatus:
    """Presence status for candidate model backtest artifacts."""

    forecasts: Path
    metrics_json: Path
    metrics_parquet: Path
    manifest: Path
    diagnostics: Path
    feature_contract: Path
    feature_importance: Path

    @property
    def exists(self) -> bool:
        """Return whether every candidate artifact exists."""
        return all(
            path.exists()
            for path in (
                self.forecasts,
                self.metrics_json,
                self.metrics_parquet,
                self.manifest,
                self.diagnostics,
                self.feature_contract,
                self.feature_importance,
            )
        )


@dataclass(frozen=True)
class ProbabilisticArtifactStatus:
    """Presence status for probabilistic backtest artifacts."""

    forecasts: Path
    interval_metrics_json: Path
    interval_metrics_parquet: Path
    calibration_summary: Path
    manifest: Path
    diagnostics: Path

    @property
    def exists(self) -> bool:
        """Return whether every probabilistic artifact exists."""
        return all(
            path.exists()
            for path in (
                self.forecasts,
                self.interval_metrics_json,
                self.interval_metrics_parquet,
                self.calibration_summary,
                self.manifest,
                self.diagnostics,
            )
        )


@dataclass(frozen=True)
class InventoryArtifactStatus:
    """Presence status for inventory simulation artifacts."""

    logistics_scenarios: Path
    lead_time_draws: Path
    replication_metrics: Path
    summary: Path
    daily_trace: Path
    replenishment_recommendations: Path
    comparison: Path
    manifest: Path

    @property
    def exists(self) -> bool:
        """Return whether every inventory artifact exists."""
        return all(
            path.exists()
            for path in (
                self.logistics_scenarios,
                self.lead_time_draws,
                self.replication_metrics,
                self.summary,
                self.daily_trace,
                self.replenishment_recommendations,
                self.comparison,
                self.manifest,
            )
        )


@dataclass(frozen=True)
class InventoryAnalysisArtifactStatus:
    """Presence status for inventory service-cost analysis artifacts."""

    micro_macro_metrics: Path
    service_target_analysis: Path
    pareto_frontier: Path
    policy_sensitivity: Path
    policy_analysis: Path

    @property
    def exists(self) -> bool:
        """Return whether every inventory analysis artifact exists."""
        return all(
            path.exists()
            for path in (
                self.micro_macro_metrics,
                self.service_target_analysis,
                self.pareto_frontier,
                self.policy_sensitivity,
                self.policy_analysis,
            )
        )


@dataclass(frozen=True)
class OptimizationArtifactStatus:
    """Presence status for constrained optimization artifacts."""

    portfolio_constraints: Path
    decisions: Path
    run_summary: Path
    optimized_replication_metrics: Path
    optimized_summary: Path
    optimized_daily_trace: Path
    comparison: Path
    manifest: Path

    @property
    def exists(self) -> bool:
        """Return whether every optimization artifact exists."""
        return all(
            path.exists()
            for path in (
                self.portfolio_constraints,
                self.decisions,
                self.run_summary,
                self.optimized_replication_metrics,
                self.optimized_summary,
                self.optimized_daily_trace,
                self.comparison,
                self.manifest,
            )
        )


@dataclass(frozen=True)
class FinalEvaluationArtifactStatus:
    """Presence status for locked final-holdout result artifacts."""

    results_summary: Path
    manifest: Path
    run_state: Path
    point_forecasts: Path
    probabilistic_forecasts: Path
    point_metrics: Path
    point_metrics_json: Path
    interval_metrics: Path
    interval_metrics_json: Path
    inventory_metrics: Path
    optimization_comparison: Path
    validation_holdout_comparison: Path
    recovery_readiness: Path
    selection_report: Path

    @property
    def exists(self) -> bool:
        """Return whether every final presentation artifact exists."""
        return all(
            path.exists()
            for path in (
                self.results_summary,
                self.manifest,
                self.run_state,
                self.point_forecasts,
                self.probabilistic_forecasts,
                self.point_metrics,
                self.point_metrics_json,
                self.interval_metrics,
                self.interval_metrics_json,
                self.inventory_metrics,
                self.optimization_comparison,
                self.validation_holdout_comparison,
                self.recovery_readiness,
                self.selection_report,
            )
        )


def baseline_artifact_status(prefix: str = DEMO_PREFIX) -> BaselineArtifactStatus:
    """Return expected baseline artifact paths for the Streamlit demo."""
    root = artifacts_dir()
    return BaselineArtifactStatus(
        forecasts=root / "forecasts" / f"{prefix}_baseline_backtest.parquet",
        metrics_json=root / "evaluations" / f"{prefix}_baseline_metrics.json",
        metrics_parquet=root / "evaluations" / f"{prefix}_baseline_metrics.parquet",
        manifest=root / "evaluations" / f"{prefix}_backtest_manifest.json",
        series_segments=root / "evaluations" / f"{prefix}_series_segments.parquet",
    )


def candidate_artifact_status(prefix: str = DEMO_PREFIX) -> CandidateArtifactStatus:
    """Return expected candidate artifact paths for the Streamlit demo."""
    root = artifacts_dir()
    return CandidateArtifactStatus(
        forecasts=root / "forecasts" / f"{prefix}_candidate_backtest.parquet",
        metrics_json=root / "evaluations" / f"{prefix}_candidate_metrics.json",
        metrics_parquet=root / "evaluations" / f"{prefix}_candidate_metrics.parquet",
        manifest=root / "evaluations" / f"{prefix}_candidate_manifest.json",
        diagnostics=root / "evaluations" / f"{prefix}_model_diagnostics.json",
        feature_contract=root / "evaluations" / f"{prefix}_feature_contract.json",
        feature_importance=root
        / "evaluations"
        / f"{prefix}_lightgbm_feature_importance.json",
    )


def probabilistic_artifact_status(
    prefix: str = DEMO_PREFIX,
) -> ProbabilisticArtifactStatus:
    """Return expected probabilistic artifact paths for the Streamlit demo."""
    root = artifacts_dir()
    return ProbabilisticArtifactStatus(
        forecasts=root / "forecasts" / f"{prefix}_probabilistic_backtest.parquet",
        interval_metrics_json=root / "evaluations" / f"{prefix}_interval_metrics.json",
        interval_metrics_parquet=root
        / "evaluations"
        / f"{prefix}_interval_metrics.parquet",
        calibration_summary=root
        / "evaluations"
        / f"{prefix}_calibration_summary.parquet",
        manifest=root / "evaluations" / f"{prefix}_interval_manifest.json",
        diagnostics=root / "evaluations" / f"{prefix}_interval_diagnostics.json",
    )


def inventory_artifact_status(prefix: str = DEMO_PREFIX) -> InventoryArtifactStatus:
    """Return expected inventory artifact paths for the Streamlit demo."""
    root = artifacts_dir() / "inventory"
    return InventoryArtifactStatus(
        logistics_scenarios=root / f"{prefix}_logistics_scenarios.parquet",
        lead_time_draws=root / f"{prefix}_lead_time_draws.parquet",
        replication_metrics=root / f"{prefix}_inventory_replication_metrics.parquet",
        summary=root / f"{prefix}_inventory_summary.parquet",
        daily_trace=root / f"{prefix}_inventory_daily_trace.parquet",
        replenishment_recommendations=root
        / f"{prefix}_replenishment_recommendations.parquet",
        comparison=root / f"{prefix}_inventory_comparison.json",
        manifest=root / f"{prefix}_inventory_manifest.json",
    )


def inventory_analysis_artifact_status(
    prefix: str = DEMO_PREFIX,
) -> InventoryAnalysisArtifactStatus:
    """Return expected inventory service-cost analysis paths."""
    root = artifacts_dir() / "inventory"
    return InventoryAnalysisArtifactStatus(
        micro_macro_metrics=root / f"{prefix}_inventory_micro_macro_metrics.parquet",
        service_target_analysis=root / f"{prefix}_service_target_analysis.parquet",
        pareto_frontier=root / f"{prefix}_pareto_frontier.parquet",
        policy_sensitivity=root / f"{prefix}_policy_sensitivity.parquet",
        policy_analysis=root / f"{prefix}_policy_analysis.json",
    )


def optimization_artifact_status(
    prefix: str = DEMO_PREFIX,
) -> OptimizationArtifactStatus:
    """Return expected constrained optimization artifact paths."""
    root = artifacts_dir() / "optimization"
    return OptimizationArtifactStatus(
        portfolio_constraints=root / f"{prefix}_portfolio_constraints.parquet",
        decisions=root / f"{prefix}_optimization_decisions.parquet",
        run_summary=root / f"{prefix}_optimization_run_summary.parquet",
        optimized_replication_metrics=root
        / f"{prefix}_optimized_inventory_replication_metrics.parquet",
        optimized_summary=root / f"{prefix}_optimized_inventory_summary.parquet",
        optimized_daily_trace=root
        / f"{prefix}_optimized_inventory_daily_trace.parquet",
        comparison=root / f"{prefix}_optimization_comparison.json",
        manifest=root / f"{prefix}_optimization_manifest.json",
    )


def final_evaluation_artifact_status(
    prefix: str = FINAL_PREFIX,
) -> FinalEvaluationArtifactStatus:
    """Return expected locked final-holdout artifact paths."""
    root = artifacts_dir() / "final_evaluation"
    return FinalEvaluationArtifactStatus(
        results_summary=root / f"{prefix}_results_summary.json",
        manifest=root / f"{prefix}_evaluation_manifest.json",
        run_state=root / f"{prefix}_run_state.json",
        point_forecasts=root / f"{prefix}_point_forecasts.parquet",
        probabilistic_forecasts=root / f"{prefix}_probabilistic_forecasts.parquet",
        point_metrics=root / f"{prefix}_point_metrics.parquet",
        point_metrics_json=root / f"{prefix}_point_metrics.json",
        interval_metrics=root / f"{prefix}_interval_metrics.parquet",
        interval_metrics_json=root / f"{prefix}_interval_metrics.json",
        inventory_metrics=root / f"{prefix}_inventory_metrics.json",
        optimization_comparison=root / f"{prefix}_optimization_comparison.json",
        validation_holdout_comparison=root
        / f"{prefix}_validation_holdout_comparison.json",
        recovery_readiness=root / f"{prefix}_recovery_readiness.json",
        selection_report=root / f"{prefix}_selection_report.json",
    )


def prepared_observations_path(prefix: str = DEMO_PREFIX) -> Path:
    """Return the prepared observation artifact path."""
    return processed_data_dir() / f"{prefix}_observations.parquet"


def prepared_series_metadata_path(prefix: str = DEMO_PREFIX) -> Path:
    """Return the prepared series metadata artifact path."""
    return processed_data_dir() / f"{prefix}_series_metadata.parquet"


def load_backtest_manifest(prefix: str = DEMO_PREFIX) -> dict[str, Any] | None:
    """Load the baseline backtest manifest if present."""
    path = baseline_artifact_status(prefix).manifest
    if not path.exists():
        return None
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def load_candidate_manifest(prefix: str = DEMO_PREFIX) -> dict[str, Any] | None:
    """Load the candidate backtest manifest if present."""
    path = candidate_artifact_status(prefix).manifest
    if not path.exists():
        return None
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def load_probabilistic_manifest(prefix: str = DEMO_PREFIX) -> dict[str, Any] | None:
    """Load the probabilistic backtest manifest if present."""
    path = probabilistic_artifact_status(prefix).manifest
    if not path.exists():
        return None
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def load_inventory_manifest(prefix: str = DEMO_PREFIX) -> dict[str, Any] | None:
    """Load the inventory manifest if present."""
    path = inventory_artifact_status(prefix).manifest
    if not path.exists():
        return None
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def load_inventory_policy_analysis(
    prefix: str = DEMO_PREFIX,
) -> dict[str, Any] | None:
    """Load the inventory service-cost analysis JSON if present."""
    path = inventory_analysis_artifact_status(prefix).policy_analysis
    if not path.exists():
        return None
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def sensitivity_summary_path(prefix: str = "m5_portfolio") -> Path:
    """Return the portfolio policy-sensitivity summary JSON path."""
    return artifacts_dir() / "inventory" / f"{prefix}_sensitivity_summary.json"


def release_manifest_path(prefix: str = "m5") -> Path:
    """Return the release manifest path."""
    return artifacts_dir() / "release" / f"{prefix}_release_manifest.json"


def load_release_manifest(prefix: str = "m5") -> dict[str, Any] | None:
    """Load the release manifest if present."""
    path = release_manifest_path(prefix)
    if not path.exists():
        return None
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def load_sensitivity_summary(
    prefix: str = "m5_portfolio",
) -> dict[str, Any] | None:
    """Load the portfolio sensitivity summary JSON if present."""
    path = sensitivity_summary_path(prefix)
    if not path.exists():
        return None
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def load_optimization_manifest(prefix: str = DEMO_PREFIX) -> dict[str, Any] | None:
    """Load the constrained optimization manifest if present."""
    path = optimization_artifact_status(prefix).manifest
    if not path.exists():
        return None
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def load_optimization_comparison(
    prefix: str = DEMO_PREFIX,
) -> dict[str, Any] | None:
    """Load constrained-versus-unconstrained comparison JSON if present."""
    path = optimization_artifact_status(prefix).comparison
    if not path.exists():
        return None
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def load_final_results_summary(
    prefix: str = FINAL_PREFIX,
) -> dict[str, Any] | None:
    """Load the final-holdout results summary if present."""
    path = final_evaluation_artifact_status(prefix).results_summary
    if not path.exists():
        return None
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def load_final_evaluation_manifest(
    prefix: str = FINAL_PREFIX,
) -> dict[str, Any] | None:
    """Load the final-holdout manifest if present."""
    path = final_evaluation_artifact_status(prefix).manifest
    if not path.exists():
        return None
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def load_final_run_state(prefix: str = FINAL_PREFIX) -> dict[str, Any] | None:
    """Load the final-holdout run-state JSON if present."""
    path = final_evaluation_artifact_status(prefix).run_state
    if not path.exists():
        return None
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def load_final_recovery_readiness(
    prefix: str = FINAL_PREFIX,
) -> dict[str, Any] | None:
    """Load the final-holdout recovery-readiness audit if present."""
    path = final_evaluation_artifact_status(prefix).recovery_readiness
    if not path.exists():
        return None
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def load_final_selection_report(
    prefix: str = FINAL_PREFIX,
) -> dict[str, Any] | None:
    """Load the pre-holdout selection report if present."""
    path = final_evaluation_artifact_status(prefix).selection_report
    if not path.exists():
        return None
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def load_final_validation_holdout_comparison(
    prefix: str = FINAL_PREFIX,
) -> dict[str, Any] | None:
    """Load validation-to-final-holdout comparison JSON if present."""
    path = final_evaluation_artifact_status(prefix).validation_holdout_comparison
    if not path.exists():
        return None
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def load_final_inventory_metrics(
    prefix: str = FINAL_PREFIX,
) -> dict[str, Any] | None:
    """Load final-holdout inventory metrics if present."""
    path = final_evaluation_artifact_status(prefix).inventory_metrics
    if not path.exists():
        return None
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def load_final_optimization_comparison(
    prefix: str = FINAL_PREFIX,
) -> dict[str, Any] | None:
    """Load final-holdout optimization comparison if present."""
    path = final_evaluation_artifact_status(prefix).optimization_comparison
    if not path.exists():
        return None
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def _load_metric_summary_frame(path: Path) -> pd.DataFrame | None:
    """Load standard metrics-summary JSON sections into a display DataFrame."""
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return None
    rows: list[dict[str, Any]] = []
    for section in METRIC_SUMMARY_SECTIONS:
        records = payload.get(section, [])
        if not isinstance(records, list):
            continue
        rows.extend(
            cast(dict[str, Any], record)
            for record in records
            if isinstance(record, dict)
        )
    if not rows:
        return None
    return pd.DataFrame(rows)


def _read_parquet_for_ui(path: Path) -> pd.DataFrame:
    """Read a Parquet artifact for Streamlit without PyArrow worker threads."""
    return pd.read_parquet(path, engine="pyarrow", use_threads=False)


def load_preferred_backtest_manifest(
    prefix: str = DEMO_PREFIX,
) -> dict[str, Any] | None:
    """Load the richest available forecast manifest."""
    return (
        load_probabilistic_manifest(prefix)
        or load_candidate_manifest(prefix)
        or load_backtest_manifest(prefix)
    )


def load_baseline_metrics_summary(prefix: str = DEMO_PREFIX) -> dict[str, Any] | None:
    """Load the concise baseline metrics JSON summary if present."""
    path = baseline_artifact_status(prefix).metrics_json
    if not path.exists():
        return None
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def load_candidate_metrics_summary(prefix: str = DEMO_PREFIX) -> dict[str, Any] | None:
    """Load the concise candidate metrics JSON summary if present."""
    path = candidate_artifact_status(prefix).metrics_json
    if not path.exists():
        return None
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def load_interval_metrics_summary(prefix: str = DEMO_PREFIX) -> dict[str, Any] | None:
    """Load the concise interval metrics JSON summary if present."""
    path = probabilistic_artifact_status(prefix).interval_metrics_json
    if not path.exists():
        return None
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def load_preferred_metrics_summary(
    prefix: str = DEMO_PREFIX,
) -> dict[str, Any] | None:
    """Load candidate metric summary when present, otherwise baseline summary."""
    return load_candidate_metrics_summary(prefix) or load_baseline_metrics_summary(
        prefix
    )


def load_metrics_parquet(prefix: str = DEMO_PREFIX) -> pd.DataFrame | None:
    """Load the precomputed metric table if present."""
    path = baseline_artifact_status(prefix).metrics_parquet
    if not path.exists():
        return None
    return _read_parquet_for_ui(path)


def load_candidate_metrics_parquet(prefix: str = DEMO_PREFIX) -> pd.DataFrame | None:
    """Load the candidate metric table if present."""
    path = candidate_artifact_status(prefix).metrics_parquet
    if not path.exists():
        return None
    return _read_parquet_for_ui(path)


def load_interval_metrics_parquet(prefix: str = DEMO_PREFIX) -> pd.DataFrame | None:
    """Load the interval metric table if present."""
    path = probabilistic_artifact_status(prefix).interval_metrics_parquet
    if not path.exists():
        return None
    return _read_parquet_for_ui(path)


def load_final_point_metrics(prefix: str = FINAL_PREFIX) -> pd.DataFrame | None:
    """Load final-holdout point metrics if present.

    Prefer the compact JSON summary for the live Streamlit dashboard. The
    Parquet artifact remains the authoritative table for offline analysis.
    """
    status = final_evaluation_artifact_status(prefix)
    json_frame = _load_metric_summary_frame(status.point_metrics_json)
    if json_frame is not None:
        return json_frame
    if not status.point_metrics.exists():
        return None
    return _read_parquet_for_ui(status.point_metrics)


def load_final_interval_metrics(prefix: str = FINAL_PREFIX) -> pd.DataFrame | None:
    """Load final-holdout prediction-interval metrics if present.

    Prefer the compact JSON summary for the live Streamlit dashboard. The
    Parquet artifact remains the authoritative table for offline analysis.
    """
    status = final_evaluation_artifact_status(prefix)
    json_frame = _load_metric_summary_frame(status.interval_metrics_json)
    if json_frame is not None:
        return json_frame
    if not status.interval_metrics.exists():
        return None
    return _read_parquet_for_ui(status.interval_metrics)


def load_final_point_forecasts(prefix: str = FINAL_PREFIX) -> pd.DataFrame | None:
    """Load final-holdout point forecasts if present."""
    path = final_evaluation_artifact_status(prefix).point_forecasts
    if not path.exists():
        return None
    return _read_parquet_for_ui(path)


def load_final_probabilistic_forecasts(
    prefix: str = FINAL_PREFIX,
) -> pd.DataFrame | None:
    """Load final-holdout probabilistic forecasts if present."""
    path = final_evaluation_artifact_status(prefix).probabilistic_forecasts
    if not path.exists():
        return None
    return _read_parquet_for_ui(path)


def load_preferred_metrics_parquet(prefix: str = DEMO_PREFIX) -> pd.DataFrame | None:
    """Load candidate metrics when present, otherwise baseline metrics."""
    candidate_metrics = load_candidate_metrics_parquet(prefix)
    if candidate_metrics is not None:
        return candidate_metrics
    return load_metrics_parquet(prefix)


def load_calibration_summary(prefix: str = DEMO_PREFIX) -> pd.DataFrame | None:
    """Load conformal calibration summary rows if present."""
    path = probabilistic_artifact_status(prefix).calibration_summary
    if not path.exists():
        return None
    return _read_parquet_for_ui(path)


def load_interval_diagnostics(prefix: str = DEMO_PREFIX) -> dict[str, Any] | None:
    """Load interval diagnostics JSON if present."""
    path = probabilistic_artifact_status(prefix).diagnostics
    if not path.exists():
        return None
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def load_inventory_comparison(prefix: str = DEMO_PREFIX) -> dict[str, Any] | None:
    """Load the inventory comparison JSON if present."""
    path = inventory_artifact_status(prefix).comparison
    if not path.exists():
        return None
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def load_candidate_diagnostics(prefix: str = DEMO_PREFIX) -> pd.DataFrame | None:
    """Load candidate model diagnostics if present."""
    path = candidate_artifact_status(prefix).diagnostics
    if not path.exists():
        return None
    return pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))


def load_lightgbm_feature_importance(
    prefix: str = DEMO_PREFIX,
) -> pd.DataFrame | None:
    """Load LightGBM feature importance diagnostics if present."""
    path = candidate_artifact_status(prefix).feature_importance
    if not path.exists():
        return None
    return pd.read_json(path)


def load_series_segments(prefix: str = DEMO_PREFIX) -> pd.DataFrame | None:
    """Load precomputed demand-volume and intermittency segments."""
    path = baseline_artifact_status(prefix).series_segments
    if not path.exists():
        return None
    return _read_parquet_for_ui(path)


def load_series_metadata(prefix: str = DEMO_PREFIX) -> pd.DataFrame | None:
    """Load prepared series metadata."""
    path = prepared_series_metadata_path(prefix)
    if not path.exists():
        return None
    return _read_parquet_for_ui(path)


def load_inventory_summary(prefix: str = DEMO_PREFIX) -> pd.DataFrame | None:
    """Load inventory summary rows."""
    path = inventory_artifact_status(prefix).summary
    if not path.exists():
        return None
    return _read_parquet_for_ui(path)


def load_inventory_replication_metrics(
    prefix: str = DEMO_PREFIX,
) -> pd.DataFrame | None:
    """Load inventory replication metric rows."""
    path = inventory_artifact_status(prefix).replication_metrics
    if not path.exists():
        return None
    return _read_parquet_for_ui(path)


def load_inventory_daily_trace(prefix: str = DEMO_PREFIX) -> pd.DataFrame | None:
    """Load representative inventory daily traces."""
    path = inventory_artifact_status(prefix).daily_trace
    if not path.exists():
        return None
    return _read_parquet_for_ui(path)


def load_inventory_micro_macro_metrics(
    prefix: str = DEMO_PREFIX,
) -> pd.DataFrame | None:
    """Load inventory macro/micro aggregate metrics."""
    path = inventory_analysis_artifact_status(prefix).micro_macro_metrics
    if not path.exists():
        return None
    return _read_parquet_for_ui(path)


def load_service_target_analysis(prefix: str = DEMO_PREFIX) -> pd.DataFrame | None:
    """Load inventory 95% service-target analysis rows."""
    path = inventory_analysis_artifact_status(prefix).service_target_analysis
    if not path.exists():
        return None
    return _read_parquet_for_ui(path)


def load_pareto_frontier(prefix: str = DEMO_PREFIX) -> pd.DataFrame | None:
    """Load inventory Pareto-frontier rows."""
    path = inventory_analysis_artifact_status(prefix).pareto_frontier
    if not path.exists():
        return None
    return _read_parquet_for_ui(path)


def load_policy_sensitivity(prefix: str = DEMO_PREFIX) -> pd.DataFrame | None:
    """Load inventory policy-sensitivity rows."""
    path = inventory_analysis_artifact_status(prefix).policy_sensitivity
    if not path.exists():
        return None
    return _read_parquet_for_ui(path)


def load_optimization_constraints(prefix: str = DEMO_PREFIX) -> pd.DataFrame | None:
    """Load portfolio constraint rows."""
    path = optimization_artifact_status(prefix).portfolio_constraints
    if not path.exists():
        return None
    return _read_parquet_for_ui(path)


def load_optimization_decisions(prefix: str = DEMO_PREFIX) -> pd.DataFrame | None:
    """Load constrained optimization decision rows."""
    path = optimization_artifact_status(prefix).decisions
    if not path.exists():
        return None
    return _read_parquet_for_ui(path)


def load_optimization_run_summary(prefix: str = DEMO_PREFIX) -> pd.DataFrame | None:
    """Load solver-run summary rows."""
    path = optimization_artifact_status(prefix).run_summary
    if not path.exists():
        return None
    return _read_parquet_for_ui(path)


def load_optimized_inventory_replication_metrics(
    prefix: str = DEMO_PREFIX,
) -> pd.DataFrame | None:
    """Load optimized inventory replication metric rows."""
    path = optimization_artifact_status(prefix).optimized_replication_metrics
    if not path.exists():
        return None
    return _read_parquet_for_ui(path)


def load_optimized_inventory_summary(
    prefix: str = DEMO_PREFIX,
) -> pd.DataFrame | None:
    """Load optimized inventory summary rows."""
    path = optimization_artifact_status(prefix).optimized_summary
    if not path.exists():
        return None
    return _read_parquet_for_ui(path)


def load_optimized_inventory_daily_trace(
    prefix: str = DEMO_PREFIX,
) -> pd.DataFrame | None:
    """Load representative optimized inventory daily trace rows."""
    path = optimization_artifact_status(prefix).optimized_daily_trace
    if not path.exists():
        return None
    return _read_parquet_for_ui(path)


def load_replenishment_recommendations(
    prefix: str = DEMO_PREFIX,
) -> pd.DataFrame | None:
    """Load representative replenishment recommendation rows."""
    path = inventory_artifact_status(prefix).replenishment_recommendations
    if not path.exists():
        return None
    return _read_parquet_for_ui(path)


def load_series_forecasts(
    unique_id: str, prefix: str = DEMO_PREFIX
) -> pd.DataFrame | None:
    """Load forecast rows for one series from precomputed artifacts."""
    probabilistic_path = probabilistic_artifact_status(prefix).forecasts
    candidate_path = candidate_artifact_status(prefix).forecasts
    path = (
        probabilistic_path
        if probabilistic_path.exists()
        else candidate_path
        if candidate_path.exists()
        else baseline_artifact_status(prefix).forecasts
    )
    if not path.exists():
        return None
    forecasts = _read_parquet_for_ui(path)
    forecasts = _ensure_optional_forecast_columns(forecasts)
    return forecasts.loc[forecasts["unique_id"] == unique_id].copy()


def load_final_series_forecasts(
    unique_id: str,
    prefix: str = FINAL_PREFIX,
) -> pd.DataFrame | None:
    """Load final-holdout forecast rows for one locked series."""
    forecasts = load_final_probabilistic_forecasts(prefix)
    if forecasts is None:
        return None
    forecasts = _ensure_optional_forecast_columns(forecasts)
    return forecasts.loc[forecasts["unique_id"] == unique_id].copy()


def load_series_observations(
    unique_id: str,
    final_holdout_start: str,
    prefix: str = DEMO_PREFIX,
) -> pd.DataFrame | None:
    """Load one series' prepared observations while excluding final holdout actuals."""
    path = prepared_observations_path(prefix)
    if not path.exists():
        return None
    observations = _read_parquet_for_ui(path)
    observations = observations.loc[observations["unique_id"] == unique_id].copy()
    observations["ds"] = pd.to_datetime(observations["ds"], errors="coerce")
    return observations.loc[
        observations["ds"] < pd.Timestamp(final_holdout_start)
    ].copy()


def artifact_paths_are_project_relative(paths: dict[str, str]) -> bool:
    """Return whether artifact path strings avoid absolute user-specific paths."""
    return all(not Path(value).is_absolute() for value in paths.values())


def path_exists_from_project(relative_path: str) -> bool:
    """Check a project-relative artifact path."""
    return (project_root() / relative_path).exists()


def _ensure_optional_forecast_columns(forecasts: pd.DataFrame) -> pd.DataFrame:
    normalized = forecasts.copy()
    for column in (
        "raw_prediction",
        "prediction_was_clipped",
        "forecast_sell_price",
        "price_was_available_at_cutoff",
        "forecast_sell_price_missing",
        "days_since_last_known_price",
    ):
        if column not in normalized.columns:
            normalized[column] = pd.NA
    return normalized
