"""One-time locked final-holdout evaluation pipeline."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import pandas as pd

from stockpilot import __version__
from stockpilot.config import StockPilotConfig, load_config
from stockpilot.evaluation.backtesting import (
    run_single_origin_backtest,
    validate_prepared_panel,
)
from stockpilot.evaluation.holdout_guard import (
    FinalHoldoutAccessError,
    FinalHoldoutAccessGuard,
    FinalHoldoutWindow,
)
from stockpilot.evaluation.metrics import compute_all_metrics, metrics_summary
from stockpilot.evaluation.windows import ValidationWindow
from stockpilot.final_evaluation import (
    FINAL_EVALUATION_PREFIX,
    VALIDATION_PREFIX,
    locked_series_checksum,
    validate_locked_series_checksum,
    verify_artifact_hashes,
)
from stockpilot.forecasting.baselines import SeasonalNaiveBaseline
from stockpilot.forecasting.diagnostics import (
    diagnostics_summary,
    forecasting_package_versions,
)
from stockpilot.forecasting.mlforecast_model import LightGBMGlobalModel
from stockpilot.forecasting.statistical import AutoETSModel
from stockpilot.inventory.analysis import (
    compute_micro_macro_metrics,
    compute_pareto_frontiers,
    compute_service_target_analysis,
    enrich_inventory_metrics,
    sensitivity_order_up_to,
    synthetic_cost_distributions,
)
from stockpilot.inventory.metrics import summarize_replication_metrics
from stockpilot.inventory.models import HISTORICAL_BENCHMARK_MODEL
from stockpilot.inventory.ordering import order_quantity_diagnostics
from stockpilot.inventory.policies import calculate_order_up_to_level
from stockpilot.logistics.scenarios import (
    build_lead_time_draws,
    build_logistics_scenarios,
)
from stockpilot.optimization.metrics import aggregate_scenario_source_metrics
from stockpilot.optimization.portfolio_simulator import (
    run_portfolio_optimization_simulation,
)
from stockpilot.paths import project_root
from stockpilot.uncertainty.artifacts import (
    residual_count_summary,
)
from stockpilot.uncertainty.calibration import (
    build_calibration_summary,
    build_probabilistic_forecasts,
)
from stockpilot.uncertainty.metrics import (
    compute_all_interval_metrics,
    interval_metrics_summary,
)

RunState = Literal[
    "preflight_complete",
    "evaluation_started",
    "evaluation_complete",
    "evaluation_failed",
    "recovery_preflight_complete",
    "recovery_evaluation_started",
    "recovery_evaluation_complete",
    "recovery_evaluation_failed",
]

FINAL_HOLDOUT_START = pd.Timestamp("2016-04-25")
FINAL_HOLDOUT_END = pd.Timestamp("2016-05-22")
FINAL_TRAINING_END = pd.Timestamp("2016-04-24")
FINAL_WINDOW_NUMBER = 5
EXPECTED_LOCKED_SERIES_COUNT = 300
EXPECTED_VALIDATION_ARTIFACT_HASH_COUNT = 43
EXPECTED_LOCKED_SERIES_CHECKSUM = (
    "ac364a1f684a9e35234704d8191857032b7e02b9061e9addd474aee57f0861ec"
)
LOCKED_FINAL_MODELS = ("lightgbm_global", "seasonal_naive_7", "autoets_7")
PLACEHOLDER_MARKERS = ("todo", "tbd", "placeholder", "<", ">")
RECOVERY_OPERATIONAL_FILES_CHANGED = (
    "src/stockpilot/final_holdout_evaluation.py",
    "src/stockpilot/pipelines/run_final_evaluation.py",
    "tests/unit/test_final_holdout_evaluation.py",
    "README.md",
    "docs/FINAL_EVALUATION_PLAN.md",
    "docs/DATA_CONTRACT.md",
    "artifacts/final_evaluation/m5_final_recovery_readiness.json",
)


class FinalHoldoutEvaluationError(RuntimeError):
    """Raised when the one-time final evaluation cannot proceed safely."""


@dataclass(frozen=True)
class FinalInventoryPolicySpec:
    """One final inventory policy/model combination."""

    policy: str
    forecast_model: str
    role: str
    interval_level: float | None = None
    service_multiplier: float | None = None


@dataclass(frozen=True)
class _OpenOrder:
    quantity: int
    arrival_date: pd.Timestamp


@dataclass(frozen=True)
class FinalEvaluationArtifactPaths:
    """Exact final-evaluation output paths."""

    preflight_report: Path
    run_state: Path
    recovery_readiness: Path
    recovery_authorization: Path
    attempt1_run_state_archive: Path
    attempt1_preflight_report_archive: Path
    point_forecasts: Path
    point_metrics_parquet: Path
    point_metrics_json: Path
    forecast_diagnostics: Path
    probabilistic_forecasts: Path
    interval_metrics_parquet: Path
    interval_metrics_json: Path
    calibration_summary: Path
    inventory_replication_metrics: Path
    inventory_summary: Path
    inventory_daily_trace: Path
    inventory_recommendations: Path
    inventory_metrics_json: Path
    portfolio_constraints: Path
    optimization_decisions: Path
    optimization_run_summary: Path
    optimized_inventory_metrics: Path
    optimization_comparison: Path
    validation_holdout_comparison: Path
    manifest: Path
    results_summary: Path
    results_document: Path

    def final_result_paths(self) -> tuple[Path, ...]:
        """Return output paths that must not pre-exist before target access."""
        return (
            self.point_forecasts,
            self.point_metrics_parquet,
            self.point_metrics_json,
            self.forecast_diagnostics,
            self.probabilistic_forecasts,
            self.interval_metrics_parquet,
            self.interval_metrics_json,
            self.calibration_summary,
            self.inventory_replication_metrics,
            self.inventory_summary,
            self.inventory_daily_trace,
            self.inventory_recommendations,
            self.inventory_metrics_json,
            self.portfolio_constraints,
            self.optimization_decisions,
            self.optimization_run_summary,
            self.optimized_inventory_metrics,
            self.optimization_comparison,
            self.validation_holdout_comparison,
            self.manifest,
            self.results_summary,
            self.results_document,
        )

    def as_relative_strings(self, *, root: Path | None = None) -> dict[str, str]:
        """Return project-relative paths without user-specific prefixes."""
        base = project_root() if root is None else root
        return {
            field: _relative_to(path, base) for field, path in self.__dict__.items()
        }


@dataclass(frozen=True)
class FinalEvaluationResult:
    """Frames and payloads from the completed final evaluation."""

    run_id: str
    run_state: dict[str, Any]
    preflight_report: dict[str, Any]
    point_forecasts: pd.DataFrame
    point_metrics: pd.DataFrame
    probabilistic_forecasts: pd.DataFrame
    interval_metrics: pd.DataFrame
    inventory_replication_metrics: pd.DataFrame
    inventory_summary: pd.DataFrame
    inventory_metrics: dict[str, Any]
    optimization_scenario_metrics: pd.DataFrame
    optimization_comparison: dict[str, Any]
    validation_holdout_comparison: dict[str, Any]
    manifest: dict[str, Any]
    results_summary: dict[str, Any]
    artifact_paths: FinalEvaluationArtifactPaths


def final_evaluation_artifact_paths(
    root: Path | None = None,
) -> FinalEvaluationArtifactPaths:
    """Return exact final-evaluation artifact paths."""
    base = project_root() if root is None else root
    final_dir = base / "artifacts" / "final_evaluation"
    docs_dir = base / "docs"
    prefix = FINAL_EVALUATION_PREFIX
    return FinalEvaluationArtifactPaths(
        preflight_report=final_dir / f"{prefix}_preflight_report.json",
        run_state=final_dir / f"{prefix}_run_state.json",
        recovery_readiness=final_dir / f"{prefix}_recovery_readiness.json",
        recovery_authorization=final_dir / f"{prefix}_recovery_authorization.json",
        attempt1_run_state_archive=(
            final_dir / f"{prefix}_run_state_attempt1_failed_after_target_access.json"
        ),
        attempt1_preflight_report_archive=(
            final_dir
            / f"{prefix}_preflight_report_attempt1_failed_after_target_access.json"
        ),
        point_forecasts=final_dir / f"{prefix}_point_forecasts.parquet",
        point_metrics_parquet=final_dir / f"{prefix}_point_metrics.parquet",
        point_metrics_json=final_dir / f"{prefix}_point_metrics.json",
        forecast_diagnostics=final_dir / f"{prefix}_forecast_diagnostics.json",
        probabilistic_forecasts=final_dir / f"{prefix}_probabilistic_forecasts.parquet",
        interval_metrics_parquet=final_dir / f"{prefix}_interval_metrics.parquet",
        interval_metrics_json=final_dir / f"{prefix}_interval_metrics.json",
        calibration_summary=final_dir / f"{prefix}_calibration_summary.parquet",
        inventory_replication_metrics=(
            final_dir / f"{prefix}_inventory_replication_metrics.parquet"
        ),
        inventory_summary=final_dir / f"{prefix}_inventory_summary.parquet",
        inventory_daily_trace=final_dir / f"{prefix}_inventory_daily_trace.parquet",
        inventory_recommendations=(
            final_dir / f"{prefix}_inventory_recommendations.parquet"
        ),
        inventory_metrics_json=final_dir / f"{prefix}_inventory_metrics.json",
        portfolio_constraints=final_dir / f"{prefix}_portfolio_constraints.parquet",
        optimization_decisions=final_dir / f"{prefix}_optimization_decisions.parquet",
        optimization_run_summary=(
            final_dir / f"{prefix}_optimization_run_summary.parquet"
        ),
        optimized_inventory_metrics=(
            final_dir / f"{prefix}_optimized_inventory_metrics.parquet"
        ),
        optimization_comparison=final_dir / f"{prefix}_optimization_comparison.json",
        validation_holdout_comparison=(
            final_dir / f"{prefix}_validation_holdout_comparison.json"
        ),
        manifest=final_dir / f"{prefix}_evaluation_manifest.json",
        results_summary=final_dir / f"{prefix}_results_summary.json",
        results_document=docs_dir / "FINAL_HOLDOUT_RESULTS.md",
    )


def run_final_evaluation_pipeline(
    *,
    config_path: str | Path,
    root: Path | None = None,
    run_id: str | None = None,
    authorized_recovery: bool = False,
    progress_callback: Callable[[str], None] | None = None,
) -> FinalEvaluationResult:
    """Run the final holdout evaluation once after all preflight checks pass."""
    base = project_root() if root is None else root
    paths = final_evaluation_artifact_paths(base)
    final_run_id = run_id or _new_run_id()
    resolved_config_path = _resolve_project_path(config_path, base)
    config = load_config(resolved_config_path)
    config_hash = _sha256_file(resolved_config_path)
    started_at = _utc_now()
    preflight = run_final_preflight(
        config_path=resolved_config_path,
        root=base,
        run_id=final_run_id,
        started_at=started_at,
        authorized_recovery=authorized_recovery,
    )
    _emit_progress(progress_callback, "preflight complete")
    started_state: RunState = (
        "recovery_evaluation_started" if authorized_recovery else "evaluation_started"
    )
    completed_state_name: RunState = (
        "recovery_evaluation_complete" if authorized_recovery else "evaluation_complete"
    )
    failed_state_name: RunState = (
        "recovery_evaluation_failed" if authorized_recovery else "evaluation_failed"
    )
    recovery_authorization = (
        _read_json_object(paths.recovery_authorization) if authorized_recovery else None
    )

    try:
        _write_run_state(
            paths.run_state,
            _run_state_payload(
                state=started_state,
                run_id=final_run_id,
                started_at=started_at,
                config_hash=config_hash,
                locked_series_checksum=EXPECTED_LOCKED_SERIES_CHECKSUM,
                holdout_targets_accessed=True,
                preflight_report_path=_relative_to(paths.preflight_report, base),
            ),
        )
        panel = _load_locked_observations_with_targets(
            config=config,
            root=base,
            state=_read_run_state(paths.run_state),
        )
        window = final_holdout_window(config)
        point_forecasts, diagnostics = build_final_point_forecasts(
            observations=panel,
            config=config,
            window=window,
        )
        point_metrics = compute_all_metrics(point_forecasts)
        _validate_final_point_rows(point_forecasts, config)
        _emit_progress(progress_callback, "forecasting complete")

        calibration_summary, probabilistic_forecasts = build_final_intervals(
            point_forecasts=point_forecasts,
            config=config,
            root=base,
        )
        interval_metrics = compute_all_interval_metrics(
            probabilistic_forecasts,
            config.uncertainty.nominal_levels,
        )
        _emit_progress(progress_callback, "interval evaluation complete")

        inventory_outputs = run_final_inventory_evaluation(
            observations=panel,
            probabilistic_forecasts=probabilistic_forecasts,
            config=config,
        )
        _emit_progress(progress_callback, "inventory evaluation complete")
        optimization_outputs = run_final_optimization_evaluation(
            scenarios=inventory_outputs["scenarios"],
            lead_time_draws=inventory_outputs["lead_time_draws"],
            probabilistic_forecasts=probabilistic_forecasts,
            config=config,
        )
        _emit_progress(progress_callback, "optimization evaluation complete")

        validation_holdout_comparison = build_validation_holdout_comparison(
            point_metrics=point_metrics,
            interval_metrics=interval_metrics,
            inventory_metrics=cast(dict[str, Any], inventory_outputs["metrics_json"]),
            optimization_comparison=cast(
                dict[str, Any],
                optimization_outputs["comparison"],
            ),
            config=config,
            root=base,
        )
        manifest = build_final_manifest(
            run_id=final_run_id,
            config=config,
            config_path=resolved_config_path,
            preflight_report=preflight,
            point_metrics=point_metrics,
            interval_metrics=interval_metrics,
            calibration_summary=calibration_summary,
            inventory_metrics=cast(dict[str, Any], inventory_outputs["metrics_json"]),
            optimization_comparison=cast(
                dict[str, Any],
                optimization_outputs["comparison"],
            ),
            validation_holdout_comparison=validation_holdout_comparison,
            artifact_paths=paths,
            authorized_recovery=authorized_recovery,
            recovery_authorization=recovery_authorization,
            root=base,
        )
        results_summary = build_final_results_summary(
            manifest=manifest,
            point_metrics=point_metrics,
            interval_metrics=interval_metrics,
            inventory_metrics=cast(dict[str, Any], inventory_outputs["metrics_json"]),
            optimization_comparison=cast(
                dict[str, Any],
                optimization_outputs["comparison"],
            ),
            validation_holdout_comparison=validation_holdout_comparison,
        )

        validate_final_outputs_before_write(
            paths=paths,
            point_forecasts=point_forecasts,
            probabilistic_forecasts=probabilistic_forecasts,
            calibration_summary=calibration_summary,
            interval_metrics=interval_metrics,
            inventory_replication_metrics=cast(
                pd.DataFrame,
                inventory_outputs["replication_metrics"],
            ),
            optimization_run_summary=cast(
                pd.DataFrame,
                optimization_outputs["run_summary"],
            ),
            config=config,
        )
        _write_final_outputs(
            paths=paths,
            root=base,
            point_forecasts=point_forecasts,
            point_metrics=point_metrics,
            point_metrics_json=metrics_summary(point_metrics),
            diagnostics={
                "model_diagnostics": _records(diagnostics),
                "diagnostics_summary": diagnostics_summary(diagnostics),
                "package_versions": package_versions(),
                "future_targets_used_for_prediction": False,
                "actual_future_prices_used_as_model_inputs": False,
                "recursive_prediction_used_holdout_actuals": False,
                "raw_negative_forecasts_recorded": True,
                "nonnegative_clipping_enabled": config.forecasting.nonnegative_clipping,
            },
            probabilistic_forecasts=probabilistic_forecasts,
            interval_metrics=interval_metrics,
            interval_metrics_json=interval_metrics_summary(interval_metrics),
            calibration_summary=calibration_summary,
            inventory_replication_metrics=cast(
                pd.DataFrame,
                inventory_outputs["replication_metrics"],
            ),
            inventory_summary=cast(pd.DataFrame, inventory_outputs["summary"]),
            inventory_daily_trace=cast(pd.DataFrame, inventory_outputs["daily_trace"]),
            inventory_recommendations=cast(
                pd.DataFrame,
                inventory_outputs["recommendations"],
            ),
            inventory_metrics_json=cast(
                dict[str, Any], inventory_outputs["metrics_json"]
            ),
            portfolio_constraints=cast(
                pd.DataFrame,
                optimization_outputs["portfolio_constraints"],
            ),
            optimization_decisions=cast(
                pd.DataFrame,
                optimization_outputs["decisions"],
            ),
            optimization_run_summary=cast(
                pd.DataFrame,
                optimization_outputs["run_summary"],
            ),
            optimized_inventory_metrics=cast(
                pd.DataFrame,
                optimization_outputs["optimized_inventory_metrics"],
            ),
            optimization_comparison=cast(
                dict[str, Any],
                optimization_outputs["comparison"],
            ),
            validation_holdout_comparison=validation_holdout_comparison,
            manifest=manifest,
            results_summary=results_summary,
            results_document=render_final_holdout_results(results_summary),
        )
        _emit_progress(progress_callback, "final report writing complete")

        completed_state = _run_state_payload(
            state=completed_state_name,
            run_id=final_run_id,
            started_at=started_at,
            config_hash=config_hash,
            locked_series_checksum=EXPECTED_LOCKED_SERIES_CHECKSUM,
            holdout_targets_accessed=True,
            preflight_report_path=_relative_to(paths.preflight_report, base),
            completed_at=_utc_now(),
            output_paths=paths.as_relative_strings(root=base),
        )
        _write_run_state(paths.run_state, completed_state)
        return FinalEvaluationResult(
            run_id=final_run_id,
            run_state=completed_state,
            preflight_report=preflight,
            point_forecasts=point_forecasts,
            point_metrics=point_metrics,
            probabilistic_forecasts=probabilistic_forecasts,
            interval_metrics=interval_metrics,
            inventory_replication_metrics=cast(
                pd.DataFrame,
                inventory_outputs["replication_metrics"],
            ),
            inventory_summary=cast(pd.DataFrame, inventory_outputs["summary"]),
            inventory_metrics=cast(dict[str, Any], inventory_outputs["metrics_json"]),
            optimization_scenario_metrics=cast(
                pd.DataFrame,
                optimization_outputs["scenario_metrics"],
            ),
            optimization_comparison=cast(
                dict[str, Any],
                optimization_outputs["comparison"],
            ),
            validation_holdout_comparison=validation_holdout_comparison,
            manifest=manifest,
            results_summary=results_summary,
            artifact_paths=paths,
        )
    except Exception as exc:
        existing_state = _read_run_state(paths.run_state)
        failed_state = _run_state_payload(
            state=failed_state_name,
            run_id=final_run_id,
            started_at=started_at,
            config_hash=config_hash,
            locked_series_checksum=EXPECTED_LOCKED_SERIES_CHECKSUM,
            holdout_targets_accessed=bool(
                existing_state.get("holdout_targets_accessed", True)
            ),
            preflight_report_path=_relative_to(paths.preflight_report, base),
            completed_at=_utc_now(),
            failure={
                "exception_type": type(exc).__name__,
                "message": str(exc)[:1000],
            },
        )
        _cleanup_temporary_outputs(paths)
        _write_run_state(paths.run_state, failed_state)
        raise


def run_final_preflight(
    *,
    config_path: str | Path,
    root: Path | None = None,
    run_id: str | None = None,
    started_at: str | None = None,
    authorized_recovery: bool = False,
) -> dict[str, Any]:
    """Run final-holdout preflight without reading holdout target values."""
    base = project_root() if root is None else root
    paths = final_evaluation_artifact_paths(base)
    resolved_config_path = _resolve_project_path(config_path, base)
    config = load_config(resolved_config_path)
    config_hash = _sha256_file(resolved_config_path)
    current_run_id = run_id or _new_run_id()
    current_started_at = started_at or _utc_now()

    state = _read_run_state(paths.run_state)
    recovery_readiness = (
        validate_recovery_readiness(paths=paths, state=state, root=base)
        if authorized_recovery
        else None
    )
    reject_disallowed_final_run(
        state,
        authorized_recovery=authorized_recovery,
        recovery_readiness=recovery_readiness,
    )
    if authorized_recovery:
        preserve_attempt_one_metadata(paths)
    else:
        cleanup_incomplete_failed_outputs(paths, state)

    checks: dict[str, Any] = {}
    checks["config_loaded"] = True
    checks["no_unresolved_placeholders"] = not _has_unresolved_placeholders(
        resolved_config_path
    )
    _require(checks["no_unresolved_placeholders"], "final config has placeholders")

    locked = _load_locked_series(config, base)
    unique_ids = [str(value) for value in locked["unique_id"].tolist()]
    validate_locked_series_checksum(
        unique_ids,
        str(config.final_evaluation.locked_series_checksum_sha256),
    )
    _require(
        config.final_evaluation.locked_series_checksum_sha256
        == EXPECTED_LOCKED_SERIES_CHECKSUM,
        "locked checksum does not match approved checksum",
    )
    _require(
        len(unique_ids) == EXPECTED_LOCKED_SERIES_COUNT,
        "locked series count must be exactly 300",
    )
    checks["locked_series"] = {
        "count": len(unique_ids),
        "checksum_sha256": locked_series_checksum(unique_ids),
        "expected_checksum_sha256": EXPECTED_LOCKED_SERIES_CHECKSUM,
    }

    validation_hash_payload = _read_json_object(
        base
        / "artifacts"
        / "final_evaluation"
        / f"{FINAL_EVALUATION_PREFIX}_validation_artifact_hashes.json"
    )
    artifact_records = cast(
        list[Mapping[str, Any]], validation_hash_payload["artifacts"]
    )
    _require(
        len(artifact_records) == EXPECTED_VALIDATION_ARTIFACT_HASH_COUNT,
        "validation artifact hash count mismatch",
    )
    verify_artifact_hashes(list(artifact_records), root=base)
    checks["validation_artifacts"] = {
        "artifact_count": len(artifact_records),
        "all_hashes_verified": True,
    }

    raw_integrity = verify_raw_input_integrity(
        base / "data" / "processed" / f"{VALIDATION_PREFIX}_manifest.json",
        root=base,
    )
    checks["raw_input_integrity"] = raw_integrity

    metadata = _load_locked_observation_metadata(config, base)
    holdout_window = final_holdout_window(config)
    guard = FinalHoldoutAccessGuard(
        FinalHoldoutWindow(
            holdout_window.validation_start, holdout_window.validation_end
        )
    )
    guard.check_read(
        metadata,
        requested_columns=("unique_id", "ds"),
        context="preflight observation date coverage read",
    )
    coverage = verify_locked_series_date_coverage(
        metadata=metadata,
        unique_ids=unique_ids,
        holdout_start=holdout_window.validation_start,
        holdout_end=holdout_window.validation_end,
        training_end=holdout_window.cutoff,
    )
    checks["date_coverage"] = coverage
    checks["final_holdout_window"] = {
        "training_end": holdout_window.cutoff.date().isoformat(),
        "holdout_start": holdout_window.validation_start.date().isoformat(),
        "holdout_end": holdout_window.validation_end.date().isoformat(),
        "holdout_day_count": holdout_window.horizon,
    }
    checks["run_state"] = {
        "previous_successful_completion_marker_exists": False,
        "existing_state": state.get("state"),
        "authorized_recovery": authorized_recovery,
    }
    existing_outputs = [
        _relative_to(path, base) for path in paths.final_result_paths() if path.exists()
    ]
    _require(
        not existing_outputs,
        f"final result artifacts already exist: {existing_outputs}",
    )
    checks["final_outputs_absent"] = True
    checks["holdout_guard_blocks_before_authorization"] = (
        holdout_guard_blocks_target_access(guard, metadata)
    )
    _require(
        checks["holdout_guard_blocks_before_authorization"],
        "holdout guard did not block target access",
    )

    recovery_authorization: dict[str, Any] | None = None
    if authorized_recovery:
        recovery_authorization = build_recovery_authorization(
            run_id=current_run_id,
            started_at=current_started_at,
            state=state,
            readiness=cast(dict[str, Any], recovery_readiness),
            config_hash=config_hash,
            validation_artifacts=checks["validation_artifacts"],
            raw_integrity=raw_integrity,
            root=base,
            paths=paths,
        )
        _atomic_write_json(paths.recovery_authorization, recovery_authorization)

    preflight_state: RunState = (
        "recovery_preflight_complete" if authorized_recovery else "preflight_complete"
    )
    report = {
        "run_id": current_run_id,
        "state": preflight_state,
        "generated_timestamp": _utc_now(),
        "configuration_path": _relative_to(resolved_config_path, base),
        "configuration_sha256": config_hash,
        "checks": checks,
        "authorized_recovery": authorized_recovery,
        "recovery_authorization_path": _relative_to(
            paths.recovery_authorization,
            base,
        )
        if authorized_recovery
        else None,
        "recovery_attempt_history": recovery_authorization.get("attempt_history")
        if recovery_authorization is not None
        else None,
        "holdout_target_values_read": False,
        "holdout_target_values_exposed": False,
        "access_guard_attempts": guard.access_attempts,
        "package_versions": package_versions(),
        "output_paths_to_be_created": [
            _relative_to(path, base) for path in paths.final_result_paths()
        ],
    }
    _atomic_write_json(paths.preflight_report, report)
    _write_run_state(
        paths.run_state,
        _run_state_payload(
            state=preflight_state,
            run_id=current_run_id,
            started_at=current_started_at,
            config_hash=config_hash,
            locked_series_checksum=EXPECTED_LOCKED_SERIES_CHECKSUM,
            holdout_targets_accessed=False,
            preflight_report_path=_relative_to(paths.preflight_report, base),
        ),
    )
    return cast(dict[str, Any], _json_safe(report))


def reject_disallowed_final_run(
    state: Mapping[str, Any],
    *,
    authorized_recovery: bool = False,
    recovery_readiness: Mapping[str, Any] | None = None,
) -> None:
    """Reject reruns after target access, start, or completion."""
    if not state:
        return
    state_name = str(state.get("state"))
    completed_states = {"evaluation_complete", "recovery_evaluation_complete"}
    started_states = {"evaluation_started", "recovery_evaluation_started"}
    recovery_states = {
        "recovery_preflight_complete",
        "recovery_evaluation_started",
        "recovery_evaluation_complete",
        "recovery_evaluation_failed",
    }
    if authorized_recovery:
        if (
            state_name == "evaluation_failed"
            and bool(state.get("holdout_targets_accessed", False))
            and recovery_readiness is not None
        ):
            return
        if state_name in recovery_states:
            raise FinalHoldoutEvaluationError(
                "authorized recovery attempt already recorded; rerun rejected"
            )
        raise FinalHoldoutEvaluationError(
            "authorized recovery requires the first attempt to be "
            "evaluation_failed after target access"
        )
    if state_name in completed_states:
        raise FinalHoldoutEvaluationError(
            "final evaluation already completed; rerun rejected"
        )
    if bool(state.get("holdout_targets_accessed", False)):
        raise FinalHoldoutEvaluationError(
            "final holdout targets were already accessed; rerun rejected"
        )
    if state_name in started_states:
        raise FinalHoldoutEvaluationError(
            "final evaluation already started; rerun rejected"
        )


def cleanup_incomplete_failed_outputs(
    paths: FinalEvaluationArtifactPaths,
    state: Mapping[str, Any],
) -> None:
    """Remove final result outputs only after a failed pre-target run."""
    if not state:
        return
    if state.get("state") != "evaluation_failed":
        return
    if bool(state.get("holdout_targets_accessed", False)):
        raise FinalHoldoutEvaluationError(
            "failed run accessed holdout targets; final outputs cannot be cleaned "
            "for a rerun"
        )
    for path in paths.final_result_paths():
        if path.exists():
            path.unlink()


def validate_recovery_readiness(
    *,
    paths: FinalEvaluationArtifactPaths,
    state: Mapping[str, Any],
    root: Path,
) -> dict[str, Any]:
    """Validate the recovery-readiness audit before a controlled recovery."""
    if not paths.recovery_readiness.exists():
        raise FinalHoldoutEvaluationError("recovery readiness report is missing")
    readiness = _read_json_object(paths.recovery_readiness)
    if state.get("state") != "evaluation_failed":
        raise FinalHoldoutEvaluationError(
            "controlled recovery requires original evaluation_failed state"
        )
    if not bool(state.get("holdout_targets_accessed", False)):
        raise FinalHoldoutEvaluationError(
            "controlled recovery requires target-access confirmation"
        )
    if readiness.get("original_run_id") != state.get("run_id"):
        raise FinalHoldoutEvaluationError(
            "recovery readiness report does not match original failed run ID"
        )
    recommendation = cast(
        Mapping[str, Any],
        readiness.get("recovery_execution_recommendation", {}),
    )
    if not bool(recommendation.get("single_recovery_execution_safe", False)):
        raise FinalHoldoutEvaluationError(
            "recovery readiness report does not recommend safe recovery execution"
        )
    if not bool(recommendation.get("requires_explicit_human_approval", False)):
        raise FinalHoldoutEvaluationError(
            "recovery readiness report must require explicit human approval"
        )
    exposure = cast(Mapping[str, Any], readiness.get("holdout_results_exposure", {}))
    if bool(exposure.get("usable_holdout_results_produced", True)):
        raise FinalHoldoutEvaluationError(
            "recovery cannot proceed after usable holdout results were produced"
        )
    if bool(exposure.get("terminal_output_contained_holdout_results", True)):
        raise FinalHoldoutEvaluationError(
            "recovery cannot proceed after terminal holdout results exposure"
        )
    integrity = cast(Mapping[str, Any], readiness.get("configuration_integrity", {}))
    if integrity.get("sha256") != state.get("configuration_sha256"):
        raise FinalHoldoutEvaluationError(
            "recovery readiness configuration hash differs from failed run state"
        )
    if _sha256_file(root / "configs" / "final_evaluation.yaml") != integrity.get(
        "sha256"
    ):
        raise FinalHoldoutEvaluationError(
            "current final configuration hash differs from recovery readiness"
        )
    locked = cast(Mapping[str, Any], readiness.get("locked_series_integrity", {}))
    if locked.get("checksum_sha256") != EXPECTED_LOCKED_SERIES_CHECKSUM:
        raise FinalHoldoutEvaluationError(
            "recovery readiness locked-series checksum differs from approved lock"
        )
    if int(locked.get("series_count", 0)) != EXPECTED_LOCKED_SERIES_COUNT:
        raise FinalHoldoutEvaluationError(
            "recovery readiness locked-series count differs from approved lock"
        )
    validation = cast(
        Mapping[str, Any],
        readiness.get("validation_artifact_integrity", {}),
    )
    if not bool(validation.get("all_hashes_verified", False)):
        raise FinalHoldoutEvaluationError(
            "recovery readiness validation hashes are not verified"
        )
    if (
        int(validation.get("artifact_count", 0))
        != EXPECTED_VALIDATION_ARTIFACT_HASH_COUNT
    ):
        raise FinalHoldoutEvaluationError(
            "recovery readiness validation artifact count mismatch"
        )
    raw = cast(Mapping[str, Any], readiness.get("raw_data_integrity", {}))
    if not bool(raw.get("all_raw_checksums_verified", False)):
        raise FinalHoldoutEvaluationError(
            "recovery readiness raw checksums are not verified"
        )
    scientific = cast(
        Mapping[str, Any],
        readiness.get("scientific_settings_unchanged", {}),
    )
    if not bool(scientific.get("unchanged_confirmation", False)):
        raise FinalHoldoutEvaluationError(
            "recovery readiness does not confirm unchanged scientific settings"
        )
    outputs = cast(
        Mapping[str, Any],
        readiness.get("final_output_artifact_check", {}),
    )
    if not bool(outputs.get("no_final_result_outputs_present", False)):
        raise FinalHoldoutEvaluationError(
            "recovery readiness found existing final result outputs"
        )
    if not bool(outputs.get("no_temporary_outputs_present", False)):
        raise FinalHoldoutEvaluationError(
            "recovery readiness found temporary final result outputs"
        )
    return readiness


def preserve_attempt_one_metadata(paths: FinalEvaluationArtifactPaths) -> None:
    """Archive first-attempt metadata before recovery writes new run metadata."""
    for source, target in (
        (paths.run_state, paths.attempt1_run_state_archive),
        (paths.preflight_report, paths.attempt1_preflight_report_archive),
    ):
        if not source.exists():
            continue
        if target.exists():
            continue
        _atomic_write_bytes(target, source.read_bytes())


def build_recovery_authorization(
    *,
    run_id: str,
    started_at: str,
    state: Mapping[str, Any],
    readiness: Mapping[str, Any],
    config_hash: str,
    validation_artifacts: Mapping[str, Any],
    raw_integrity: Mapping[str, Any],
    root: Path,
    paths: FinalEvaluationArtifactPaths,
) -> dict[str, Any]:
    """Build the explicit recovery-authorization audit payload."""
    if paths.recovery_authorization.exists():
        raise FinalHoldoutEvaluationError(
            "recovery authorization already exists; second recovery attempt rejected"
        )
    failure = cast(Mapping[str, Any], state.get("failure", {}))
    readiness_failure = cast(
        Mapping[str, Any],
        readiness.get("exact_failure_cause", {}),
    )
    exposure = cast(Mapping[str, Any], readiness["holdout_results_exposure"])
    scientific = cast(Mapping[str, Any], readiness["scientific_settings_unchanged"])
    return {
        "schema_version": "1.0",
        "explicit_human_authorization": True,
        "authorization_statement": (
            "User explicitly authorized exactly one controlled recovery execution "
            "after the first final-holdout attempt failed without usable or exposed "
            "holdout results."
        ),
        "authorization_timestamp": _utc_now(),
        "recovery_run_id": run_id,
        "recovery_started_at": started_at,
        "original_failed_run_id": state.get("run_id"),
        "original_run_state": state.get("state"),
        "original_failure_stage": readiness_failure.get("failed_stage"),
        "original_failure_cause": readiness_failure.get("cause"),
        "stored_exception": {
            "exception_type": failure.get("exception_type"),
            "message": failure.get("message"),
        },
        "no_usable_holdout_results_exposed": not bool(
            exposure.get("usable_holdout_results_produced", True)
        )
        and not bool(exposure.get("terminal_output_contained_holdout_results", True)),
        "locked_configuration_sha256": config_hash,
        "locked_series_checksum_sha256": EXPECTED_LOCKED_SERIES_CHECKSUM,
        "validation_artifact_integrity_result": dict(validation_artifacts),
        "raw_data_integrity_result": _json_safe(raw_integrity),
        "operational_files_changed_for_recovery": _operational_file_records(root),
        "scientific_settings_unchanged_confirmation": bool(
            scientific.get("unchanged_confirmation", False)
        ),
        "maximum_permitted_recovery_attempts": 1,
        "attempt_history": [
            {
                "attempt": 1,
                "run_id": state.get("run_id"),
                "status": "failed_after_target_access",
                "no_usable_results_produced": True,
                "no_holdout_metrics_exposed": True,
                "scientific_settings_changed_afterward": False,
            },
            {
                "attempt": 2,
                "run_id": run_id,
                "status": "authorized_controlled_recovery_pending",
                "maximum_permitted_executions": 1,
            },
        ],
        "attempt_one_archives": {
            "run_state": _relative_to(paths.attempt1_run_state_archive, root),
            "preflight_report": _relative_to(
                paths.attempt1_preflight_report_archive,
                root,
            ),
        },
        "partial_final_result_files_archived": [],
        "holdout_target_values_read_by_authorization": False,
        "holdout_target_values_summarized_by_authorization": False,
    }


def _operational_file_records(root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for relative_path in RECOVERY_OPERATIONAL_FILES_CHANGED:
        path = root / relative_path
        records.append(
            {
                "relative_path": relative_path,
                "exists": path.exists(),
                "sha256": _sha256_file(path) if path.exists() else None,
            }
        )
    return records


def verify_raw_input_integrity(
    prepared_manifest_path: Path,
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    """Verify raw file byte sizes and SHA-256 checksums from the manifest."""
    base = project_root() if root is None else root
    manifest = _read_json_object(prepared_manifest_path)
    integrity = manifest.get("raw_input_integrity")
    if not isinstance(integrity, dict):
        raise FinalHoldoutEvaluationError(
            "prepared manifest missing raw_input_integrity"
        )
    verified: dict[str, Any] = {}
    for label, record in sorted(integrity.items()):
        if not isinstance(record, dict):
            raise FinalHoldoutEvaluationError(
                f"raw integrity record must be a JSON object: {label}"
            )
        relative_path = str(record["relative_path"])
        if Path(relative_path).is_absolute():
            raise FinalHoldoutEvaluationError("raw integrity paths must be relative")
        path = base / relative_path
        if not path.exists() or not path.is_file():
            raise FinalHoldoutEvaluationError(f"raw file missing: {relative_path}")
        expected_size = int(record["byte_size"])
        expected_hash = str(record["sha256"])
        actual_size = path.stat().st_size
        actual_hash = _sha256_file(path)
        if actual_size != expected_size:
            raise FinalHoldoutEvaluationError(
                f"raw file size changed for {relative_path}: "
                f"expected={expected_size}, actual={actual_size}"
            )
        if actual_hash != expected_hash:
            raise FinalHoldoutEvaluationError(
                f"raw checksum changed for {relative_path}: "
                f"expected={expected_hash}, actual={actual_hash}"
            )
        verified[str(label)] = {
            "relative_path": relative_path,
            "byte_size": actual_size,
            "sha256": actual_hash,
            "verified": True,
        }
    return verified


def verify_locked_series_date_coverage(
    *,
    metadata: pd.DataFrame,
    unique_ids: Sequence[str],
    holdout_start: pd.Timestamp,
    holdout_end: pd.Timestamp,
    training_end: pd.Timestamp,
) -> dict[str, Any]:
    """Verify locked series coverage using only date metadata, not target values."""
    dates = metadata.copy()
    dates["ds"] = pd.to_datetime(dates["ds"], errors="coerce")
    if dates["ds"].isna().any():
        raise FinalHoldoutEvaluationError("observation metadata has invalid dates")
    found_ids = set(dates["unique_id"].astype(str).unique())
    expected_ids = set(str(value) for value in unique_ids)
    if found_ids != expected_ids:
        raise FinalHoldoutEvaluationError("observation metadata series IDs changed")
    max_by_series = dates.groupby("unique_id")["ds"].max()
    short_series = max_by_series[max_by_series < holdout_end]
    if not short_series.empty:
        raise FinalHoldoutEvaluationError(
            "locked series missing final holdout coverage: "
            f"{short_series.index.astype(str).tolist()[:5]}"
        )
    holdout_dates = pd.DatetimeIndex(
        dates.loc[
            (dates["ds"] >= holdout_start) & (dates["ds"] <= holdout_end),
            "ds",
        ].unique()
    ).sort_values()
    expected_holdout = pd.date_range(holdout_start, holdout_end, freq="D")
    if len(holdout_dates) != 28 or not (holdout_dates == expected_holdout).all():
        raise FinalHoldoutEvaluationError("final holdout is not exactly 28 daily dates")
    training_dates = dates.loc[dates["ds"] <= training_end, "ds"]
    if training_dates.empty or pd.Timestamp(training_dates.max()) != training_end:
        raise FinalHoldoutEvaluationError("training data does not end on 2016-04-24")
    return {
        "locked_series_count": len(expected_ids),
        "all_locked_series_through": holdout_end.date().isoformat(),
        "holdout_start": holdout_start.date().isoformat(),
        "holdout_end": holdout_end.date().isoformat(),
        "holdout_day_count": len(holdout_dates),
        "training_end": training_end.date().isoformat(),
    }


def holdout_guard_blocks_target_access(
    guard: FinalHoldoutAccessGuard,
    metadata: pd.DataFrame,
) -> bool:
    """Return whether the guard blocks a requested target read in holdout dates."""
    try:
        guard.check_read(
            metadata,
            requested_columns=("ds", "y"),
            context="preflight forbidden holdout target probe",
        )
    except FinalHoldoutAccessError:
        return True
    return False


def final_holdout_window(config: StockPilotConfig) -> ValidationWindow:
    """Return the locked final holdout as a single evaluation window."""
    start = pd.Timestamp(
        _required_string(
            config.final_evaluation.final_holdout_start,
            "final_holdout_start",
        )
    )
    end = pd.Timestamp(
        _required_string(
            config.final_evaluation.final_holdout_end,
            "final_holdout_end",
        )
    )
    cutoff = start - pd.Timedelta(1, unit="D")
    if start != FINAL_HOLDOUT_START or end != FINAL_HOLDOUT_END:
        raise FinalHoldoutEvaluationError("final holdout dates changed from lock")
    if cutoff != FINAL_TRAINING_END:
        raise FinalHoldoutEvaluationError("final training cutoff changed from lock")
    horizon = int((end - start).days + 1)
    if horizon != config.forecasting.horizon or horizon != 28:
        raise FinalHoldoutEvaluationError("final holdout horizon must be 28 days")
    return ValidationWindow(
        validation_window=FINAL_WINDOW_NUMBER,
        cutoff=cutoff,
        validation_start=start,
        validation_end=end,
        final_holdout_start=start,
        final_holdout_end=end,
        horizon=horizon,
    )


def locked_final_forecast_models(
    observations_for_future_covariates: pd.DataFrame,
    config: StockPilotConfig,
) -> tuple[Any, ...]:
    """Create exactly the three locked final forecast models."""
    final_config = config.final_evaluation
    expected = {
        _required_string(final_config.primary_forecast_model, "primary model"),
        _required_string(final_config.benchmark_model, "benchmark model"),
        _required_string(final_config.fallback_model, "fallback model"),
    }
    if expected != set(LOCKED_FINAL_MODELS):
        raise FinalHoldoutEvaluationError(
            f"locked final models changed: {sorted(expected)}"
        )
    if config.forecasting.seasonal_naive_periods != (7, 28):
        raise FinalHoldoutEvaluationError("seasonal naive periods changed")
    if config.forecasting.autoets_season_length != 7:
        raise FinalHoldoutEvaluationError("AutoETS season length changed")
    return (
        LightGBMGlobalModel(
            panel=observations_for_future_covariates,
            config=config.forecasting,
            random_seed=config.random_seed,
        ),
        SeasonalNaiveBaseline(period=7),
        AutoETSModel(
            season_length=7,
            nonnegative_clipping=config.forecasting.nonnegative_clipping,
            n_jobs=1,
        ),
    )


def build_final_point_forecasts(
    *,
    observations: pd.DataFrame,
    config: StockPilotConfig,
    window: ValidationWindow,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit locked models through the cutoff and attach holdout actuals afterward."""
    masked_panel = mask_holdout_targets_for_feature_generation(
        observations,
        holdout_start=window.validation_start,
        holdout_end=window.validation_end,
    )
    models = locked_final_forecast_models(masked_panel, config)
    result = run_single_origin_backtest(
        panel=observations,
        window=window,
        models=models,
        horizon=config.forecasting.horizon,
    )
    forecasts = result.forecasts.copy()
    forecasts["final_holdout_used_for_evaluation"] = True
    forecasts["target_used_for_prediction"] = False
    forecasts["future_price_used_as_model_input"] = False
    return forecasts.sort_values(["model", "unique_id", "ds"], ignore_index=True), (
        result.model_diagnostics
    )


def mask_holdout_targets_for_feature_generation(
    observations: pd.DataFrame,
    *,
    holdout_start: pd.Timestamp,
    holdout_end: pd.Timestamp,
) -> pd.DataFrame:
    """Mask final-holdout y values in the panel passed for future covariates."""
    masked = observations.copy()
    masked["ds"] = pd.to_datetime(masked["ds"], errors="raise")
    holdout_mask = (masked["ds"] >= holdout_start) & (masked["ds"] <= holdout_end)
    masked.loc[holdout_mask, "y"] = pd.NA
    return masked


def build_final_intervals(
    *,
    point_forecasts: pd.DataFrame,
    config: StockPilotConfig,
    root: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build final prediction intervals from validation-only residuals."""
    base = project_root() if root is None else root
    residuals = calibration_residuals_from_locked_validation(
        config=config,
        root=base,
        final_cutoff=FINAL_TRAINING_END,
        final_target_start=FINAL_HOLDOUT_START,
    )
    calibration_summary = build_calibration_summary(
        point_forecasts,
        residuals,
        config,
    )
    probabilistic = build_probabilistic_forecasts(
        point_forecasts,
        calibration_summary,
        config,
    )
    probabilistic["calibration_target_dates_precede_final_holdout"] = True
    probabilistic["final_holdout_used_for_interval_calibration"] = False
    return calibration_summary, probabilistic


def calibration_residuals_from_locked_validation(
    *,
    config: StockPilotConfig,
    root: Path | None,
    final_cutoff: pd.Timestamp,
    final_target_start: pd.Timestamp,
) -> pd.DataFrame:
    """Use locked validation forecast residuals as pre-holdout calibration data."""
    base = project_root() if root is None else root
    path = (
        base
        / "artifacts"
        / "forecasts"
        / f"{VALIDATION_PREFIX}_candidate_backtest.parquet"
    )
    validation = pd.read_parquet(path)
    validation["ds"] = pd.to_datetime(validation["ds"], errors="raise")
    validation["cutoff"] = pd.to_datetime(validation["cutoff"], errors="raise")
    models = {str(model) for model in LOCKED_FINAL_MODELS}
    residuals = validation.loc[validation["model"].astype(str).isin(models)].copy()
    if (residuals["ds"] >= final_target_start).any():
        raise FinalHoldoutEvaluationError(
            "calibration residuals include final-holdout dates"
        )
    residuals["evaluation_cutoff"] = pd.Timestamp(final_cutoff)
    residuals["first_evaluation_target_date"] = pd.Timestamp(final_target_start)
    residuals["calibration_window"] = residuals["validation_window"].astype("int64")
    residuals["calibration_cutoff"] = residuals["cutoff"]
    residuals["calibration_start"] = residuals["cutoff"] + pd.to_timedelta(1, unit="D")
    residuals["calibration_end"] = residuals.groupby(
        ["cutoff", "validation_window"],
        sort=False,
    )["ds"].transform("max")
    residuals["absolute_residual"] = (
        pd.to_numeric(residuals["y"], errors="raise").astype(float)
        - pd.to_numeric(residuals["prediction"], errors="raise").astype(float)
    ).abs()
    return residuals.sort_values(
        ["evaluation_cutoff", "calibration_cutoff", "model", "unique_id", "ds"],
        ignore_index=True,
    )


def run_final_inventory_evaluation(
    *,
    observations: pd.DataFrame,
    probabilistic_forecasts: pd.DataFrame,
    config: StockPilotConfig,
) -> dict[str, Any]:
    """Run selected final inventory policy and contextual benchmarks."""
    scenarios = build_logistics_scenarios(observations, probabilistic_forecasts, config)
    lead_time_draws = build_lead_time_draws(scenarios, config)
    replication_metrics, daily_trace, recommendations = _simulate_final_inventory(
        scenarios=scenarios,
        lead_time_draws=lead_time_draws,
        probabilistic_forecasts=probabilistic_forecasts,
        config=config,
    )
    summary = summarize_replication_metrics(replication_metrics)
    enriched_replication, enriched_summary = enrich_inventory_metrics(
        replication_metrics=replication_metrics,
        summary=summary,
        probabilistic_forecasts=probabilistic_forecasts,
    )
    micro_macro = compute_micro_macro_metrics(enriched_replication, enriched_summary)
    service_target = compute_service_target_analysis(
        enriched_replication,
        enriched_summary,
        target_service_level=_required_float(
            config.final_evaluation.service_target,
            "service_target",
        ),
    )
    service_target = attach_policy_model_inventory_costs(
        micro_macro_metrics=micro_macro,
        service_target_analysis=service_target,
    )
    pareto = compute_pareto_frontiers(micro_macro, service_target)
    metrics_json = build_final_inventory_metrics_payload(
        micro_macro_metrics=micro_macro,
        service_target_analysis=service_target,
        pareto_frontier=pareto,
        scenarios=scenarios,
        lead_time_draws=lead_time_draws,
        config=config,
    )
    return {
        "scenarios": scenarios,
        "lead_time_draws": lead_time_draws,
        "replication_metrics": replication_metrics,
        "summary": summary,
        "daily_trace": daily_trace,
        "recommendations": recommendations,
        "metrics_json": metrics_json,
    }


def attach_policy_model_inventory_costs(
    *,
    micro_macro_metrics: pd.DataFrame,
    service_target_analysis: pd.DataFrame,
) -> pd.DataFrame:
    """Attach existing policy/model cost components to service-target rows."""
    cost_columns = [
        "policy",
        "forecast_model",
        "macro_mean_series_operating_cost",
        "macro_mean_series_avg_inventory",
        "micro_total_demand",
        "micro_total_fulfilled_demand",
        "micro_total_lost_units",
        "micro_total_operating_cost",
        "micro_total_holding_cost",
        "micro_total_stockout_cost",
        "micro_total_ordering_cost",
        "micro_total_ordered_units",
        "micro_total_purchase_value",
    ]
    policy_model_costs = micro_macro_metrics.loc[
        micro_macro_metrics["aggregation_level"] == "policy_model",
        cost_columns,
    ].copy()
    return service_target_analysis.merge(
        policy_model_costs,
        on=["policy", "forecast_model"],
        how="left",
        validate="one_to_one",
    )


def final_inventory_policy_specs(
    config: StockPilotConfig,
) -> tuple[FinalInventoryPolicySpec, ...]:
    """Return selected final policy plus contextual benchmarks."""
    selected_model = _required_string(
        config.final_evaluation.selected_inventory_forecast_model,
        "selected_inventory_forecast_model",
    )
    interval_level = _required_float(
        config.final_evaluation.selected_interval_level,
        "selected_interval_level",
    )
    selected_multiplier = _required_float(
        config.final_evaluation.selected_service_multiplier,
        "selected_service_multiplier",
    )
    return (
        FinalInventoryPolicySpec(
            policy="historical_average",
            forecast_model=HISTORICAL_BENCHMARK_MODEL,
            role="contextual_benchmark_historical_average",
        ),
        FinalInventoryPolicySpec(
            policy="point_forecast",
            forecast_model=selected_model,
            role="contextual_benchmark_point_forecast",
        ),
        FinalInventoryPolicySpec(
            policy="probabilistic_forecast",
            forecast_model=selected_model,
            role="contextual_benchmark_full_upper_95_endpoint",
            interval_level=interval_level,
            service_multiplier=1.0,
        ),
        FinalInventoryPolicySpec(
            policy="probabilistic_forecast_sensitivity",
            forecast_model=selected_model,
            role="selected_unconstrained_probabilistic_inventory_policy",
            interval_level=interval_level,
            service_multiplier=selected_multiplier,
        ),
    )


def build_final_inventory_metrics_payload(
    *,
    micro_macro_metrics: pd.DataFrame,
    service_target_analysis: pd.DataFrame,
    pareto_frontier: pd.DataFrame,
    scenarios: pd.DataFrame,
    lead_time_draws: pd.DataFrame,
    config: StockPilotConfig,
) -> dict[str, Any]:
    """Build final inventory service metrics JSON."""
    overall = micro_macro_metrics.loc[
        micro_macro_metrics["aggregation_level"] == "policy_model"
    ].copy()
    selected = _inventory_target_row(
        service_target_analysis,
        str(config.final_evaluation.selected_inventory_policy),
        str(config.final_evaluation.selected_inventory_forecast_model),
    )
    return {
        "analysis_scope": "Final holdout synthetic lost-sales inventory evaluation.",
        "training_end": FINAL_TRAINING_END.date().isoformat(),
        "final_holdout_start": FINAL_HOLDOUT_START.date().isoformat(),
        "final_holdout_end": FINAL_HOLDOUT_END.date().isoformat(),
        "selected_inventory_policy": {
            "policy": config.final_evaluation.selected_inventory_policy,
            "forecast_model": config.final_evaluation.selected_inventory_forecast_model,
            "interval_level": config.final_evaluation.selected_interval_level,
            "service_multiplier": config.final_evaluation.selected_service_multiplier,
            "conformal_coverage_claim": False,
        },
        "service_target_level": _required_float(
            config.final_evaluation.service_target,
            "service_target",
        ),
        "selected_policy_results": selected,
        "service_target_met_by_micro_fill_rate": bool(
            selected["micro_fill_rate"]
            >= _required_float(config.final_evaluation.service_target, "service_target")
        ),
        "policy_model_metrics": _records(overall),
        "service_target_analysis": _records(service_target_analysis),
        "pareto_frontier": _records(pareto_frontier),
        "cost_distributions": synthetic_cost_distributions(scenarios),
        "lead_time_path_signature": _lead_time_path_signature(lead_time_draws),
        "synthetic_scenario_warning": (
            "Inventory states, logistics, lead times, and costs are synthetic; "
            "M5 contains observed demand and prices only."
        ),
        "lost_sales_semantics": (
            "Unfulfilled same-day demand is counted as lost units, not backorders."
        ),
        "service_multiplier_warning": (
            "The selected 0.50 multiplier interpolates between point forecast and "
            "95% upper interval demand and has no conformal coverage guarantee."
        ),
        "actual_holdout_demand_used_after_decisions": True,
        "decision_input_actual_holdout_demand_used": False,
        "common_random_numbers": bool(
            config.inventory_simulation.common_random_numbers
        ),
    }


def run_final_optimization_evaluation(
    *,
    scenarios: pd.DataFrame,
    lead_time_draws: pd.DataFrame,
    probabilistic_forecasts: pd.DataFrame,
    config: StockPilotConfig,
) -> dict[str, Any]:
    """Run separate locked point-forecast constrained optimization experiment."""
    import ortools

    frames = run_portfolio_optimization_simulation(
        scenarios=scenarios,
        lead_time_draws=lead_time_draws,
        probabilistic_forecasts=probabilistic_forecasts,
        inventory_manifest={
            "final_evaluation_mode": True,
            "validation_cutoffs": [FINAL_TRAINING_END.date().isoformat()],
            "final_holdout_start": FINAL_HOLDOUT_START.date().isoformat(),
            "final_holdout_end": FINAL_HOLDOUT_END.date().isoformat(),
            "final_holdout_untouched": False,
        },
        config=config,
        ortools_version=str(getattr(ortools, "__version__", "unknown")),
        allow_final_holdout_evaluation=True,
    )
    scenario_metrics = aggregate_scenario_source_metrics(
        frames.optimized_replication_metrics
    )
    deferred = (
        frames.decisions.groupby(
            ["source_policy", "source_forecast_model", "constraint_scenario"],
            sort=True,
        )["deferred_units"]
        .sum()
        .reset_index(name="total_deferred_units")
    )
    scenario_metrics = scenario_metrics.merge(
        deferred,
        on=["source_policy", "source_forecast_model", "constraint_scenario"],
        how="left",
        validate="one_to_one",
    )
    comparison = build_final_optimization_comparison(
        scenario_metrics=scenario_metrics,
        run_summary=frames.run_summary,
        decisions=frames.decisions,
        config=config,
        ortools_version=str(getattr(ortools, "__version__", "unknown")),
    )
    return {
        "portfolio_constraints": frames.portfolio_constraints,
        "decisions": frames.decisions,
        "run_summary": frames.run_summary,
        "optimized_inventory_metrics": frames.optimized_replication_metrics,
        "scenario_metrics": scenario_metrics,
        "comparison": comparison,
    }


def build_final_optimization_comparison(
    *,
    scenario_metrics: pd.DataFrame,
    run_summary: pd.DataFrame,
    decisions: pd.DataFrame,
    config: StockPilotConfig,
    ortools_version: str,
) -> dict[str, Any]:
    """Build final optimization comparison JSON with final-holdout labels."""
    nonbinding = run_summary.loc[run_summary["constraint_scenario"] == "nonbinding"]
    return {
        "analysis_scope": (
            "Separate final-holdout constrained portfolio allocation using "
            "point_forecast / lightgbm_global as the locked source."
        ),
        "optimization_source_policy": (
            config.final_evaluation.optimization_source_policy
        ),
        "optimization_source_forecast_model": (
            config.final_evaluation.optimization_source_forecast_model
        ),
        "not_constrained_selected_probabilistic_policy": True,
        "constraint_scenarios": sorted(config.optimization.constraint_scenarios),
        "solver": config.optimization.solver,
        "ortools_version": ortools_version,
        "solver_settings": {
            "solver_time_limit_seconds": config.optimization.solver_time_limit_seconds,
            "solver_workers": config.optimization.solver_workers,
            "random_seed": config.random_seed,
            "cost_scale": config.optimization.cost_scale,
        },
        "objective_settings": {
            "purchase_value_objective_weight": (
                config.optimization.purchase_value_objective_weight
            ),
            "excess_inventory_penalty_enabled": (
                config.optimization.excess_inventory_penalty_enabled
            ),
            "urgency_weight_enabled": config.optimization.urgency_weight_enabled,
        },
        "scenario_source_metrics": _records(scenario_metrics),
        "solver_status_counts": run_summary["solver_status"].value_counts().to_dict(),
        "average_solve_time_seconds": float(run_summary["solve_time_seconds"].mean()),
        "budget_utilization_by_scenario": _group_mean(
            run_summary,
            "constraint_scenario",
            "budget_utilization",
        ),
        "capacity_utilization_by_scenario": _group_mean(
            run_summary,
            "constraint_scenario",
            "capacity_utilization",
        ),
        "allocation_rate_by_scenario": _group_mean(
            run_summary,
            "constraint_scenario",
            "allocation_rate",
        ),
        "nonbinding_exact_match_rate": float(
            nonbinding["nonbinding_exact_match_rate"].mean()
        )
        if not nonbinding.empty
        else None,
        "total_deferred_units": float(decisions["deferred_units"].sum()),
        "optimizer_input_actual_holdout_demand_used": bool(
            decisions["optimizer_input_actual_demand_used"].astype(bool).any()
        ),
        "actual_holdout_demand_used_after_decisions_for_evaluation": True,
        "service_level_warning": (
            "These are not constrained versions of the selected probabilistic "
            "lambda=0.50 inventory policy and do not inherit its service level."
        ),
        "synthetic_constraint_warning": (
            "Budgets, capacities, logistics, inventory state, and costs are synthetic."
        ),
    }


def build_validation_holdout_comparison(
    *,
    point_metrics: pd.DataFrame,
    interval_metrics: pd.DataFrame,
    inventory_metrics: dict[str, Any],
    optimization_comparison: dict[str, Any],
    config: StockPilotConfig,
    root: Path | None = None,
) -> dict[str, Any]:
    """Compare locked validation diagnostics with final holdout results."""
    base = project_root() if root is None else root
    validation_point = pd.read_parquet(
        base
        / "artifacts"
        / "evaluations"
        / f"{VALIDATION_PREFIX}_candidate_metrics.parquet"
    )
    validation_interval = pd.read_parquet(
        base
        / "artifacts"
        / "evaluations"
        / f"{VALIDATION_PREFIX}_interval_metrics.parquet"
    )
    point_comparison = _metric_comparison_records(
        validation_point,
        point_metrics,
        metrics=("mae", "rmse", "wape", "forecast_bias", "revenue_weighted_wape"),
        join_columns=("model",),
        validation_filter={"aggregation_level": "overall"},
        holdout_filter={"aggregation_level": "overall"},
    )
    interval_comparison = _metric_comparison_records(
        validation_interval,
        interval_metrics,
        metrics=(
            "empirical_coverage",
            "coverage_gap",
            "mean_interval_width",
            "interval_score",
        ),
        join_columns=("model", "nominal_level"),
        validation_filter={"aggregation_level": "overall"},
        holdout_filter={"aggregation_level": "overall"},
    )
    holdout_overall = point_metrics.loc[
        point_metrics["aggregation_level"] == "overall"
    ].copy()
    validation_overall = validation_point.loc[
        validation_point["aggregation_level"] == "overall"
    ].copy()
    rank_changes = model_rank_changes(
        validation_overall,
        holdout_overall,
        metric="wape",
    )
    selected_inventory = cast(
        dict[str, Any],
        inventory_metrics["selected_policy_results"],
    )
    selected_policy_failed_target = not bool(
        inventory_metrics["service_target_met_by_micro_fill_rate"]
    )
    regret = selection_regret_notes(
        holdout_point_metrics=holdout_overall,
        inventory_metrics=inventory_metrics,
        config=config,
    )
    return {
        "analysis_scope": "Validation-to-final-holdout comparison after locked run.",
        "selection_changed_after_holdout": False,
        "point_metric_changes": point_comparison,
        "interval_metric_changes": interval_comparison,
        "model_rank_changes_by_wape": rank_changes,
        "inventory_service_level_change": {
            "validation_selected_micro_fill_rate": _selection_report_value(
                base,
                "inventory_policy_selection",
                "micro_fill_rate",
            ),
            "holdout_selected_micro_fill_rate": selected_inventory["micro_fill_rate"],
            "holdout_selected_policy_failed_target": selected_policy_failed_target,
        },
        "optimization_scenario_metrics": optimization_comparison[
            "scenario_source_metrics"
        ],
        "selection_regret": regret,
        "no_post_holdout_reselection": True,
        "final_holdout_used": True,
    }


def selection_regret_notes(
    *,
    holdout_point_metrics: pd.DataFrame,
    inventory_metrics: dict[str, Any],
    config: StockPilotConfig,
) -> list[str]:
    """Return hindsight-only regret notes without changing locked choices."""
    notes: list[str] = []
    primary = str(config.final_evaluation.primary_forecast_model)
    primary_wape = _metric_value(holdout_point_metrics, primary, "wape")
    better = holdout_point_metrics.loc[
        pd.to_numeric(holdout_point_metrics["wape"], errors="coerce") < primary_wape
    ]
    if not better.empty:
        best = better.sort_values(["wape", "model"]).iloc[0]
        notes.append(
            f"{best['model']} outperformed locked primary {primary} on holdout WAPE "
            f"({float(best['wape']):.6f} vs {primary_wape:.6f}); selection was not "
            "changed after holdout."
        )
    selected = cast(dict[str, Any], inventory_metrics["selected_policy_results"])
    target = _required_float(config.final_evaluation.service_target, "service_target")
    if float(selected["micro_fill_rate"]) < target:
        notes.append(
            "Selected probabilistic sensitivity policy did not reach the locked "
            f"{target:.0%} micro fill-rate target on final holdout."
        )
    service_rows = pd.DataFrame(inventory_metrics["service_target_analysis"])
    eligible = service_rows.loc[
        pd.to_numeric(service_rows["micro_fill_rate"], errors="coerce") >= target
    ].copy()
    if not eligible.empty:
        eligible["total_cost"] = pd.to_numeric(
            eligible["micro_total_operating_cost"],
            errors="coerce",
        )
        best_policy = eligible.sort_values(
            ["total_cost", "policy", "forecast_model"]
        ).iloc[0]
        if str(best_policy["policy"]) != str(
            config.final_evaluation.selected_inventory_policy
        ) or str(best_policy["forecast_model"]) != str(
            config.final_evaluation.selected_inventory_forecast_model
        ):
            notes.append(
                "A contextual benchmark achieved the service target at lower "
                "holdout operating cost in hindsight; no policy reselection was made."
            )
    if not notes:
        notes.append(
            "No hindsight selection regret was identified from reported metrics."
        )
    return notes


def model_rank_changes(
    validation_metrics: pd.DataFrame,
    holdout_metrics: pd.DataFrame,
    *,
    metric: str,
) -> list[dict[str, Any]]:
    """Compare validation and holdout model ranks for one metric."""
    validation = validation_metrics.copy()
    holdout = holdout_metrics.copy()
    validation["validation_rank"] = pd.to_numeric(
        validation[metric],
        errors="coerce",
    ).rank(method="min", ascending=True)
    holdout["holdout_rank"] = pd.to_numeric(holdout[metric], errors="coerce").rank(
        method="min",
        ascending=True,
    )
    joined = validation[["model", "validation_rank"]].merge(
        holdout[["model", "holdout_rank"]],
        on="model",
        how="inner",
        validate="one_to_one",
    )
    joined["rank_change"] = joined["holdout_rank"] - joined["validation_rank"]
    return _records(joined.sort_values("holdout_rank"))


def final_attempt_history(
    *,
    run_id: str,
    authorized_recovery: bool,
    recovery_authorization: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Return final attempt history with the recovery attempt marked complete."""
    if not authorized_recovery or recovery_authorization is None:
        return [
            {
                "attempt": 1,
                "run_id": run_id,
                "status": "evaluation_complete",
            }
        ]
    history = [
        cast(dict[str, Any], _json_safe(record))
        for record in cast(
            Sequence[Mapping[str, Any]],
            recovery_authorization.get("attempt_history", []),
        )
    ]
    for record in history:
        if int(record.get("attempt", 0)) == 2 and record.get("run_id") == run_id:
            record["status"] = "authorized_controlled_recovery_complete"
            record["final_state"] = "recovery_evaluation_complete"
    return history


def build_final_manifest(
    *,
    run_id: str,
    config: StockPilotConfig,
    config_path: Path,
    preflight_report: dict[str, Any],
    point_metrics: pd.DataFrame,
    interval_metrics: pd.DataFrame,
    calibration_summary: pd.DataFrame,
    inventory_metrics: dict[str, Any],
    optimization_comparison: dict[str, Any],
    validation_holdout_comparison: dict[str, Any],
    artifact_paths: FinalEvaluationArtifactPaths,
    authorized_recovery: bool = False,
    recovery_authorization: Mapping[str, Any] | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Build final evaluation manifest."""
    base = project_root() if root is None else root
    run_state = (
        "recovery_evaluation_complete" if authorized_recovery else "evaluation_complete"
    )
    attempt_history = final_attempt_history(
        run_id=run_id,
        authorized_recovery=authorized_recovery,
        recovery_authorization=recovery_authorization,
    )
    return {
        "run_id": run_id,
        "run_state": run_state,
        "generated_timestamp": _utc_now(),
        "project_version": __version__,
        "configuration_path": _relative_to(config_path, base),
        "configuration_sha256": _sha256_file(config_path),
        "training_end": FINAL_TRAINING_END.date().isoformat(),
        "final_holdout_start": FINAL_HOLDOUT_START.date().isoformat(),
        "final_holdout_end": FINAL_HOLDOUT_END.date().isoformat(),
        "locked_series_checksum_sha256": EXPECTED_LOCKED_SERIES_CHECKSUM,
        "validation_artifact_integrity_result": preflight_report["checks"][
            "validation_artifacts"
        ],
        "raw_input_integrity": preflight_report["checks"]["raw_input_integrity"],
        "package_versions": package_versions(),
        "selected_model_and_benchmarks": {
            "primary": config.final_evaluation.primary_forecast_model,
            "benchmark": config.final_evaluation.benchmark_model,
            "fallback": config.final_evaluation.fallback_model,
        },
        "selected_unconstrained_inventory_policy": {
            "policy": config.final_evaluation.selected_inventory_policy,
            "forecast_model": config.final_evaluation.selected_inventory_forecast_model,
            "interval_level": config.final_evaluation.selected_interval_level,
            "service_multiplier": config.final_evaluation.selected_service_multiplier,
            "conformal_coverage_claim": False,
        },
        "separate_optimization_source": {
            "source_policy": config.final_evaluation.optimization_source_policy,
            "source_forecast_model": (
                config.final_evaluation.optimization_source_forecast_model
            ),
        },
        "point_metrics_overall": _records(
            point_metrics.loc[point_metrics["aggregation_level"] == "overall"]
        ),
        "interval_metrics_overall": _records(
            interval_metrics.loc[interval_metrics["aggregation_level"] == "overall"]
        ),
        "calibration_residual_counts": residual_count_summary(calibration_summary),
        "inventory_metrics": inventory_metrics,
        "optimization_metrics": optimization_comparison,
        "validation_to_holdout_comparison": validation_holdout_comparison,
        "output_paths": artifact_paths.as_relative_strings(root=base),
        "authorized_recovery": authorized_recovery,
        "recovery_authorization": _json_safe(recovery_authorization)
        if recovery_authorization is not None
        else None,
        "attempt_history": attempt_history,
        "technical_execution_attempts": 2 if authorized_recovery else 1,
        "first_attempt": {
            "status": "failed_after_target_access"
            if authorized_recovery
            else "not_applicable",
            "no_usable_results_produced": authorized_recovery,
            "no_holdout_metrics_exposed": authorized_recovery,
            "scientific_settings_changed_afterward": False,
        },
        "controlled_recovery_execution": {
            "performed": authorized_recovery,
            "explicitly_authorized": authorized_recovery,
            "settings_changed_between_attempts": False,
        },
        "warnings": [
            "This was the one-time locked final-holdout evaluation.",
            "The completed result came from an explicitly authorized controlled "
            "recovery after the first attempt failed without usable or exposed "
            "holdout results."
            if authorized_recovery
            else "No recovery execution was used.",
            "No model, policy, calibration, or optimization settings were changed "
            "after target access.",
            "Inventory and optimization results depend on synthetic logistics, "
            "cost, budget, and capacity assumptions.",
            "The selected service multiplier has no conformal coverage guarantee.",
            "The optimization experiment uses point_forecast/lightgbm_global and is "
            "separate from the selected probabilistic inventory policy.",
        ],
        "limitations": [
            "M5 provides observed sales and prices, not real inventory positions, "
            "supplier lead times, constraints, or stockout costs.",
            "Optimization objective values are forecast-derived proxy losses, not "
            "realized business impact.",
            "Final-holdout metrics are retrospective and must not be used to tune "
            "or rerun the locked experiment.",
        ],
        "executed_once": not authorized_recovery,
        "controlled_recovery_executed_once": authorized_recovery,
        "settings_modified_after_target_access": False,
        "absolute_paths_stored": False,
        "raw_data_modified": False,
    }


def build_final_results_summary(
    *,
    manifest: dict[str, Any],
    point_metrics: pd.DataFrame,
    interval_metrics: pd.DataFrame,
    inventory_metrics: dict[str, Any],
    optimization_comparison: dict[str, Any],
    validation_holdout_comparison: dict[str, Any],
) -> dict[str, Any]:
    """Build concise final results summary JSON."""
    return {
        "run_id": manifest["run_id"],
        "run_state": manifest["run_state"],
        "training_end": manifest["training_end"],
        "final_holdout_start": manifest["final_holdout_start"],
        "final_holdout_end": manifest["final_holdout_end"],
        "locked_series_checksum_sha256": manifest["locked_series_checksum_sha256"],
        "point_forecast_row_count": int(
            point_metrics.loc[point_metrics["aggregation_level"] == "overall"][
                "observation_count"
            ].sum()
        ),
        "point_metrics_overall": manifest["point_metrics_overall"],
        "interval_metrics_overall": manifest["interval_metrics_overall"],
        "inventory_selected_policy": inventory_metrics["selected_policy_results"],
        "inventory_service_target_met": inventory_metrics[
            "service_target_met_by_micro_fill_rate"
        ],
        "inventory_benchmarks": inventory_metrics["service_target_analysis"],
        "optimization_scenario_results": optimization_comparison[
            "scenario_source_metrics"
        ],
        "solver_status_counts": optimization_comparison["solver_status_counts"],
        "validation_to_holdout_comparison": validation_holdout_comparison,
        "selection_regret": validation_holdout_comparison["selection_regret"],
        "authorized_recovery": manifest["authorized_recovery"],
        "technical_execution_attempts": manifest["technical_execution_attempts"],
        "attempt_history": manifest["attempt_history"],
        "first_attempt": manifest["first_attempt"],
        "controlled_recovery_execution": manifest["controlled_recovery_execution"],
        "warnings": manifest["warnings"],
        "limitations": manifest["limitations"],
        "generated_artifact_paths": manifest["output_paths"],
        "final_evaluation_ran_once": not bool(manifest["authorized_recovery"]),
        "controlled_recovery_executed_once": bool(manifest["authorized_recovery"]),
        "successful_result_producing_execution_ran_once": True,
        "settings_modified_after_target_access": False,
        "raw_data_modified": False,
    }


def render_final_holdout_results(summary: Mapping[str, Any]) -> str:
    """Render final holdout markdown report."""
    lines = [
        "# Final Holdout Results",
        "",
        "This report records the one-time locked final-holdout evaluation. The",
        "holdout was `2016-04-25` through `2016-05-22`; training ended on",
        "`2016-04-24`.",
        "",
        "## Run",
        "",
        f"- Run ID: `{summary['run_id']}`.",
        f"- Run state: `{summary['run_state']}`.",
        f"- Locked series checksum: `{summary['locked_series_checksum_sha256']}`.",
        f"- Point forecast rows: `{summary['point_forecast_row_count']}`.",
        (
            "- Technical execution attempts: "
            f"`{summary['technical_execution_attempts']}`."
        ),
        (
            "- Authorized controlled recovery: "
            f"`{bool(summary['authorized_recovery'])}`."
        ),
        "- No settings were modified after holdout target access.",
        "",
        "## Attempt History",
        "",
    ]
    for row in cast(list[dict[str, Any]], summary["attempt_history"]):
        lines.append(
            f"- Attempt `{row['attempt']}` run `{row['run_id']}`: `{row['status']}`."
        )
    lines.extend(
        [
            (
                "- The first attempt failed after target access without producing "
                "usable or exposed holdout results."
            )
            if bool(summary["authorized_recovery"])
            else "- No recovery attempt was used.",
            ("- The second attempt was an explicitly authorized controlled recovery.")
            if bool(summary["authorized_recovery"])
            else "- No second attempt occurred.",
            (
                "- No model, feature, policy, interval, inventory, synthetic "
                "scenario, or optimization settings changed between attempts."
            ),
            "- No holdout-driven tuning or reselection occurred.",
            "",
        ]
    )
    lines.extend(
        [
            "## Point Forecasts",
            "",
        ]
    )
    for row in cast(list[dict[str, Any]], summary["point_metrics_overall"]):
        lines.append(
            f"- `{row['model']}`: WAPE `{float(row['wape']):.6f}`, "
            f"MAE `{float(row['mae']):.6f}`, RMSE `{float(row['rmse']):.6f}`, "
            f"bias `{float(row['forecast_bias']):.6f}`."
        )
    lines.extend(["", "## Prediction Intervals", ""])
    for row in cast(list[dict[str, Any]], summary["interval_metrics_overall"]):
        lines.append(
            f"- `{row['model']}` {float(row['nominal_level']):.0%}: coverage "
            f"`{float(row['empirical_coverage']):.6f}`, mean width "
            f"`{float(row['mean_interval_width']):.6f}`."
        )
    selected = cast(dict[str, Any], summary["inventory_selected_policy"])
    lines.extend(
        [
            "",
            "## Inventory",
            "",
            (
                "- Selected policy: "
                f"`{selected['policy']} / {selected['forecast_model']}`."
            ),
            f"- Micro fill rate: `{float(selected['micro_fill_rate']):.6f}`.",
            f"- Macro fill rate: `{float(selected['macro_fill_rate']):.6f}`.",
            (
                "- 95% micro service target met: "
                f"`{bool(summary['inventory_service_target_met'])}`."
            ),
            (
                "- Total operating cost: "
                f"`{float(selected['micro_total_operating_cost']):.2f}`."
            ),
            f"- Lost units: `{float(selected['micro_total_lost_units']):.2f}`.",
            "",
            "## Optimization",
            "",
        ]
    )
    for row in cast(list[dict[str, Any]], summary["optimization_scenario_results"]):
        lines.append(
            f"- `{row['constraint_scenario']}` "
            f"`{row['source_policy']} / {row['source_forecast_model']}`: "
            f"micro fill `{float(row['micro_fill_rate']):.6f}`, "
            f"operating cost `{float(row['total_operating_cost']):.2f}`, "
            f"deferred units `{float(row['total_deferred_units']):.2f}`."
        )
    lines.extend(
        [
            "",
            "## Qualifications",
            "",
        ]
    )
    for warning in cast(list[str], summary["warnings"]):
        lines.append(f"- {warning}")
    for limitation in cast(list[str], summary["limitations"]):
        lines.append(f"- {limitation}")
    return "\n".join(lines) + "\n"


def _simulate_final_inventory(
    *,
    scenarios: pd.DataFrame,
    lead_time_draws: pd.DataFrame,
    probabilistic_forecasts: pd.DataFrame,
    config: StockPilotConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scenarios = _normalize_dates(scenarios, ("cutoff",))
    lead_time_draws = _normalize_dates(lead_time_draws, ("cutoff", "review_date"))
    forecasts = _normalize_dates(probabilistic_forecasts, ("cutoff", "ds"))
    actual_lookup = _actual_lookup_from_forecasts(forecasts)
    forecast_lookup = _forecast_lookup_from_forecasts(forecasts)
    lead_time_lookup = _lead_time_lookup(lead_time_draws)
    specs = final_inventory_policy_specs(config)
    metric_records: list[dict[str, Any]] = []
    trace_records: list[dict[str, Any]] = []
    recommendation_records: list[dict[str, Any]] = []
    for scenario in scenarios.to_dict(orient="records"):
        unique_id = str(scenario["unique_id"])
        cutoff_label = _date_label(pd.Timestamp(scenario["cutoff"]))
        actuals = actual_lookup[(unique_id, cutoff_label)]
        for spec in specs:
            model_forecasts = (
                None
                if spec.forecast_model == HISTORICAL_BENCHMARK_MODEL
                else forecast_lookup[(unique_id, cutoff_label, spec.forecast_model)]
            )
            for replication in range(
                config.inventory_simulation.simulation_replications
            ):
                result = _simulate_final_inventory_replication(
                    scenario=scenario,
                    actuals=actuals,
                    model_forecasts=model_forecasts,
                    spec=spec,
                    replication=replication,
                    lead_time_lookup=lead_time_lookup,
                    config=config,
                )
                metric_records.append(result["metrics"])
                if (
                    replication
                    == config.inventory_simulation.representative_trace_replication
                ):
                    trace_records.extend(result["trace"])
                    recommendation_records.extend(result["recommendations"])
    return (
        pd.DataFrame(metric_records).sort_values(
            ["unique_id", "policy", "forecast_model", "replication"],
            ignore_index=True,
        ),
        pd.DataFrame(trace_records).sort_values(
            ["unique_id", "policy", "forecast_model", "ds"],
            ignore_index=True,
        ),
        pd.DataFrame(recommendation_records).sort_values(
            ["unique_id", "policy", "forecast_model", "review_date"],
            ignore_index=True,
        ),
    )


def _simulate_final_inventory_replication(
    *,
    scenario: dict[str, Any],
    actuals: pd.DataFrame,
    model_forecasts: pd.DataFrame | None,
    spec: FinalInventoryPolicySpec,
    replication: int,
    lead_time_lookup: dict[tuple[str, str, int, int], int],
    config: StockPilotConfig,
) -> dict[str, Any]:
    unique_id = str(scenario["unique_id"])
    cutoff = pd.Timestamp(scenario["cutoff"])
    cutoff_label = _date_label(cutoff)
    on_hand = int(scenario["initial_on_hand"])
    open_orders = _initial_open_orders(scenario, actuals)
    totals = _empty_inventory_totals()
    cycle_stockout: dict[int, bool] = {}
    trace_records: list[dict[str, Any]] = []
    recommendation_records: list[dict[str, Any]] = []
    for day_index, actual_row in enumerate(actuals.to_dict(orient="records")):
        date = pd.Timestamp(actual_row["ds"])
        cycle_index = day_index // config.inventory_simulation.review_period_days
        cycle_stockout.setdefault(cycle_index, False)
        starting_on_hand = on_hand
        arrivals = _receive_arrivals(open_orders, date)
        on_hand += arrivals
        inventory_position = on_hand + _units_on_order(open_orders)
        review_event_index: int | None = None
        order_diagnostics = _zero_order_diagnostics()
        policy_result: dict[str, Any] | None = None
        lead_time_days = math.nan
        expected_arrival_date = pd.NaT
        ordering_cost = 0.0
        purchase_value = 0.0
        if day_index % config.inventory_simulation.review_period_days == 0:
            review_event_index = (
                day_index // config.inventory_simulation.review_period_days
            )
            lead_time_days = lead_time_lookup[
                (unique_id, cutoff_label, replication, review_event_index)
            ]
            policy_result = _final_order_up_to(
                spec=spec,
                review_date=date,
                scenario=scenario,
                forecasts=model_forecasts,
                config=config,
            )
            order_diagnostics = order_quantity_diagnostics(
                float(policy_result["order_up_to_level"]) - inventory_position,
                minimum_order_quantity=int(scenario["minimum_order_quantity"]),
                case_pack_size=int(scenario["case_pack_size"]),
                supplier_capacity_per_order=int(
                    scenario["supplier_capacity_per_order"]
                ),
            )
            final_quantity = int(order_diagnostics["final_order_quantity"])
            if final_quantity > 0:
                expected_arrival_date = date + pd.to_timedelta(
                    int(lead_time_days),
                    unit="D",
                )
                open_orders.append(
                    _OpenOrder(
                        quantity=final_quantity, arrival_date=expected_arrival_date
                    )
                )
                ordering_cost = float(scenario["fixed_order_cost"])
                purchase_value = final_quantity * float(
                    scenario["purchase_cost_per_unit"]
                )
            recommendation_records.append(
                _final_recommendation_record(
                    scenario=scenario,
                    date=date,
                    replication=replication,
                    spec=spec,
                    inventory_position=inventory_position,
                    policy_result=policy_result,
                    order_diagnostics=order_diagnostics,
                    lead_time_days=int(lead_time_days),
                    expected_arrival_date=expected_arrival_date,
                )
            )
        demand = int(actual_row["y"])
        fulfilled = min(on_hand, demand)
        lost_units = demand - fulfilled
        on_hand -= fulfilled
        if lost_units > 0 and demand > 0:
            cycle_stockout[cycle_index] = True
        holding_cost = on_hand * float(scenario["holding_cost_per_unit_day"])
        stockout_cost = lost_units * float(scenario["stockout_cost_per_unit"])
        operating_cost = holding_cost + stockout_cost + ordering_cost
        if config.inventory_simulation.include_purchase_cost_in_primary_total:
            operating_cost += purchase_value
        totals = _update_inventory_totals(
            totals,
            demand=demand,
            fulfilled=fulfilled,
            lost_units=lost_units,
            ending_on_hand=on_hand,
            holding_cost=holding_cost,
            stockout_cost=stockout_cost,
            ordering_cost=ordering_cost,
            operating_cost=operating_cost,
            purchase_value=purchase_value,
            order_diagnostics=order_diagnostics,
        )
        trace_records.append(
            _final_trace_record(
                scenario=scenario,
                date=date,
                day_index=day_index,
                replication=replication,
                spec=spec,
                review_event_index=review_event_index,
                starting_on_hand=starting_on_hand,
                arrival_units=arrivals,
                inventory_position=inventory_position,
                order_diagnostics=order_diagnostics,
                policy_result=policy_result,
                lead_time_days=lead_time_days,
                expected_arrival_date=expected_arrival_date,
                demand=demand,
                fulfilled=fulfilled,
                lost_units=lost_units,
                ending_on_hand=on_hand,
                ending_units_on_order=_units_on_order(open_orders),
                holding_cost=holding_cost,
                stockout_cost=stockout_cost,
                ordering_cost=ordering_cost,
                operating_cost=operating_cost,
                purchase_value=purchase_value,
            )
        )
    return {
        "metrics": _final_inventory_metric_record(
            scenario=scenario,
            spec=spec,
            replication=replication,
            totals=totals,
            cycle_stockout=cycle_stockout,
            ending_on_hand=on_hand,
            ending_units_on_order=_units_on_order(open_orders),
            horizon_days=len(actuals),
        ),
        "trace": trace_records,
        "recommendations": recommendation_records,
    }


def _final_order_up_to(
    *,
    spec: FinalInventoryPolicySpec,
    review_date: pd.Timestamp,
    scenario: dict[str, Any],
    forecasts: pd.DataFrame | None,
    config: StockPilotConfig,
) -> dict[str, Any]:
    if spec.policy == "probabilistic_forecast_sensitivity":
        if (
            forecasts is None
            or spec.interval_level is None
            or spec.service_multiplier is None
        ):
            raise FinalHoldoutEvaluationError(
                "sensitivity policy missing forecast inputs"
            )
        result = sensitivity_order_up_to(
            forecasts=forecasts,
            review_date=review_date,
            protection_period_days=float(scenario["protection_period_days"]),
            interval_level=spec.interval_level,
            multiplier=spec.service_multiplier,
        )
        result["expected_protection_period_demand"] = result["order_up_to_level"]
        result["safety_stock_units"] = max(
            0.0,
            float(result["order_up_to_level"])
            - float(result["point_forecast_protection_demand"]),
        )
        result["lead_time_demand_method"] = (
            "point forecast protection demand plus locked lambda multiplier "
            "toward the 95% upper interval"
        )
        result["prediction_interval_joint_calibration_warning"] = (
            "Interpolated service multipliers do not have conformal coverage and "
            "summed marginal upper bounds are not a joint lead-time-demand quantile."
        )
        return result
    return calculate_order_up_to_level(
        policy=spec.policy,
        forecast_model=spec.forecast_model,
        review_date=review_date,
        scenario=scenario,
        forecasts=forecasts,
        config=config,
    )


def _final_inventory_metric_record(
    *,
    scenario: dict[str, Any],
    spec: FinalInventoryPolicySpec,
    replication: int,
    totals: dict[str, float],
    cycle_stockout: dict[int, bool],
    ending_on_hand: int,
    ending_units_on_order: int,
    horizon_days: int,
) -> dict[str, Any]:
    avg_on_hand = totals["sum_on_hand"] / horizon_days if horizon_days else math.nan
    total_demand = totals["total_demand"]
    fill_rate = (
        totals["fulfilled_demand"] / total_demand if total_demand > 0 else math.nan
    )
    completed_cycles = len(cycle_stockout)
    cycle_service = (
        sum(not had_stockout for had_stockout in cycle_stockout.values())
        / completed_cycles
        if completed_cycles
        else math.nan
    )
    turnover = totals["fulfilled_demand"] / avg_on_hand if avg_on_hand > 0 else math.nan
    avg_order_quantity = (
        totals["total_ordered_units"] / totals["number_orders"]
        if totals["number_orders"] > 0
        else math.nan
    )
    return {
        "unique_id": scenario["unique_id"],
        "cutoff": pd.Timestamp(scenario["cutoff"]),
        "validation_window": int(scenario["validation_window"]),
        "policy": spec.policy,
        "forecast_model": spec.forecast_model,
        "inventory_policy_role": spec.role,
        "interval_level": spec.interval_level,
        "service_multiplier": spec.service_multiplier,
        "replication": replication,
        "service_mode": scenario["service_mode"],
        "total_demand": total_demand,
        "fulfilled_demand": totals["fulfilled_demand"],
        "lost_units": totals["lost_units"],
        "fill_rate": fill_rate,
        "cycle_service_level": cycle_service,
        "completed_replenishment_cycles": completed_cycles,
        "stockout_days": totals["stockout_days"],
        "avg_on_hand": avg_on_hand,
        "max_on_hand": totals["max_on_hand"],
        "ending_on_hand": float(ending_on_hand),
        "ending_units_on_order": float(ending_units_on_order),
        "number_orders": totals["number_orders"],
        "total_ordered_units": totals["total_ordered_units"],
        "avg_order_quantity": avg_order_quantity,
        "inventory_turnover": turnover,
        "holding_cost": totals["holding_cost"],
        "stockout_cost": totals["stockout_cost"],
        "ordering_cost": totals["ordering_cost"],
        "total_operating_cost": totals["total_operating_cost"],
        "purchase_value": totals["purchase_value"],
        "supplier_capacity_constrained_units": totals[
            "supplier_capacity_constrained_units"
        ],
        "order_target_has_conformal_coverage_claim": False,
        "actual_holdout_demand_used_after_decision": True,
        "decision_input_actual_holdout_demand_used": False,
        "synthetic_data_label": "synthetic_final_holdout_inventory_simulation",
    }


def _final_recommendation_record(
    *,
    scenario: dict[str, Any],
    date: pd.Timestamp,
    replication: int,
    spec: FinalInventoryPolicySpec,
    inventory_position: int,
    policy_result: dict[str, Any],
    order_diagnostics: dict[str, Any],
    lead_time_days: int,
    expected_arrival_date: pd.Timestamp,
) -> dict[str, Any]:
    return {
        "unique_id": scenario["unique_id"],
        "cutoff": pd.Timestamp(scenario["cutoff"]),
        "validation_window": int(scenario["validation_window"]),
        "review_date": date,
        "replication": replication,
        "policy": spec.policy,
        "forecast_model": spec.forecast_model,
        "inventory_policy_role": spec.role,
        "inventory_position": int(inventory_position),
        "protection_period_days": float(scenario["protection_period_days"]),
        "requested_protection_days": int(policy_result["requested_protection_days"]),
        "available_protection_days": int(policy_result["available_protection_days"]),
        "forecast_truncated": bool(policy_result["forecast_truncated"]),
        "forecast_missing_days": int(policy_result["forecast_missing_days"]),
        "order_up_to_level": float(policy_result["order_up_to_level"]),
        "expected_protection_period_demand": float(
            policy_result["expected_protection_period_demand"]
        ),
        "safety_stock_units": float(policy_result["safety_stock_units"]),
        **order_diagnostics,
        "expected_arrival_date": expected_arrival_date,
        "lead_time_days": lead_time_days,
        "case_pack_size": int(scenario["case_pack_size"]),
        "minimum_order_quantity": int(scenario["minimum_order_quantity"]),
        "supplier_capacity_per_order": int(scenario["supplier_capacity_per_order"]),
        "prediction_interval_joint_calibration_warning": policy_result[
            "prediction_interval_joint_calibration_warning"
        ],
        "actual_holdout_demand_known_at_decision_time": False,
        "synthetic_data_label": "synthetic_final_holdout_replenishment_recommendation",
    }


def _final_trace_record(
    *,
    scenario: dict[str, Any],
    date: pd.Timestamp,
    day_index: int,
    replication: int,
    spec: FinalInventoryPolicySpec,
    review_event_index: int | None,
    starting_on_hand: int,
    arrival_units: int,
    inventory_position: int,
    order_diagnostics: dict[str, Any],
    policy_result: dict[str, Any] | None,
    lead_time_days: float,
    expected_arrival_date: pd.Timestamp,
    demand: int,
    fulfilled: int,
    lost_units: int,
    ending_on_hand: int,
    ending_units_on_order: int,
    holding_cost: float,
    stockout_cost: float,
    ordering_cost: float,
    operating_cost: float,
    purchase_value: float,
) -> dict[str, Any]:
    return {
        "unique_id": scenario["unique_id"],
        "cutoff": pd.Timestamp(scenario["cutoff"]),
        "validation_window": int(scenario["validation_window"]),
        "ds": date,
        "day_index": day_index,
        "replication": replication,
        "policy": spec.policy,
        "forecast_model": spec.forecast_model,
        "inventory_policy_role": spec.role,
        "review_event_index": review_event_index,
        "starting_on_hand": int(starting_on_hand),
        "arrival_units": int(arrival_units),
        "inventory_position": int(inventory_position),
        "order_up_to_level": None
        if policy_result is None
        else float(policy_result["order_up_to_level"]),
        **order_diagnostics,
        "lead_time_days": lead_time_days,
        "expected_arrival_date": expected_arrival_date,
        "demand": int(demand),
        "fulfilled_demand": int(fulfilled),
        "lost_units": int(lost_units),
        "ending_on_hand": int(ending_on_hand),
        "ending_units_on_order": int(ending_units_on_order),
        "holding_cost": float(holding_cost),
        "stockout_cost": float(stockout_cost),
        "ordering_cost": float(ordering_cost),
        "total_operating_cost": float(operating_cost),
        "purchase_value": float(purchase_value),
        "stockout_occurred": bool(lost_units > 0 and demand > 0),
        "decision_before_realized_demand": True,
        "actual_holdout_demand_known_at_decision_time": False,
        "event_order": (
            "receive_arrivals -> review_and_order -> realize_demand -> "
            "calculate_end_of_day_costs"
        ),
        "synthetic_data_label": "synthetic_final_holdout_inventory_daily_trace",
    }


def _load_locked_series(config: StockPilotConfig, root: Path) -> pd.DataFrame:
    path_value = config.final_evaluation.locked_series_path
    if path_value is None:
        raise FinalHoldoutEvaluationError("locked_series_path is missing")
    path = _resolve_project_path(path_value, root)
    locked = pd.read_parquet(path)
    required = {"unique_id", "item_id", "department", "category", "store", "state"}
    missing = required - set(locked.columns)
    if missing:
        raise FinalHoldoutEvaluationError(
            f"locked series artifact missing columns: {sorted(missing)}"
        )
    config_ids = tuple(
        str(value) for value in config.final_evaluation.selected_unique_ids
    )
    artifact_ids = tuple(locked["unique_id"].astype(str).tolist())
    if config_ids != artifact_ids:
        raise FinalHoldoutEvaluationError(
            "selected_unique_ids differ from locked-series artifact"
        )
    return locked


def _load_locked_observation_metadata(
    config: StockPilotConfig,
    root: Path,
) -> pd.DataFrame:
    path = root / "data" / "processed" / f"{VALIDATION_PREFIX}_observations.parquet"
    ids = set(str(value) for value in config.final_evaluation.selected_unique_ids)
    metadata = pd.read_parquet(path, columns=["unique_id", "ds"])
    metadata = metadata.loc[metadata["unique_id"].astype(str).isin(ids)].copy()
    if metadata.empty:
        raise FinalHoldoutEvaluationError("locked observation metadata is empty")
    return metadata


def _load_locked_observations_with_targets(
    *,
    config: StockPilotConfig,
    root: Path,
    state: Mapping[str, Any],
) -> pd.DataFrame:
    if state.get("state") not in {
        "evaluation_started",
        "recovery_evaluation_started",
    } or not bool(state.get("holdout_targets_accessed", False)):
        raise FinalHoldoutEvaluationError(
            "holdout target access requires evaluation_started authorization"
        )
    path = root / "data" / "processed" / f"{VALIDATION_PREFIX}_observations.parquet"
    ids = set(str(value) for value in config.final_evaluation.selected_unique_ids)
    panel = pd.read_parquet(path)
    panel = panel.loc[panel["unique_id"].astype(str).isin(ids)].copy()
    panel["ds"] = pd.to_datetime(panel["ds"], errors="raise")
    panel = panel.sort_values(["unique_id", "ds"], ignore_index=True)
    return validate_prepared_panel(panel)


def _validate_final_point_rows(
    point_forecasts: pd.DataFrame,
    config: StockPilotConfig,
) -> None:
    expected_rows = expected_final_point_forecast_rows(config)
    if len(point_forecasts) != expected_rows:
        raise FinalHoldoutEvaluationError(
            "final point row mismatch: "
            f"expected={expected_rows}, actual={len(point_forecasts)}"
        )
    expected_dates = pd.date_range(FINAL_HOLDOUT_START, FINAL_HOLDOUT_END, freq="D")
    actual_dates = pd.DatetimeIndex(point_forecasts["ds"].unique()).sort_values()
    if len(actual_dates) != 28 or not (actual_dates == expected_dates).all():
        raise FinalHoldoutEvaluationError("final point forecast target dates changed")
    if set(point_forecasts["model"].astype(str).unique()) != set(LOCKED_FINAL_MODELS):
        raise FinalHoldoutEvaluationError("final point forecast models changed")
    predictions = pd.to_numeric(point_forecasts["prediction"], errors="coerce")
    if predictions.isna().any() or (predictions < 0).any():
        raise FinalHoldoutEvaluationError(
            "final operational predictions must be finite and nonnegative"
        )


def expected_final_point_forecast_rows(config: StockPilotConfig) -> int:
    """Return locked expected point-forecast row count."""
    return (
        len(config.final_evaluation.selected_unique_ids)
        * config.forecasting.horizon
        * len(LOCKED_FINAL_MODELS)
    )


def _metric_comparison_records(
    validation: pd.DataFrame,
    holdout: pd.DataFrame,
    *,
    metrics: Sequence[str],
    join_columns: Sequence[str],
    validation_filter: Mapping[str, Any],
    holdout_filter: Mapping[str, Any],
) -> list[dict[str, Any]]:
    validation_filtered = _filter_frame(validation, validation_filter)
    holdout_filtered = _filter_frame(holdout, holdout_filter)
    joined = validation_filtered.merge(
        holdout_filtered,
        on=list(join_columns),
        suffixes=("_validation", "_holdout"),
        how="inner",
    )
    records: list[dict[str, Any]] = []
    for _, row in joined.iterrows():
        identity = {column: row[column] for column in join_columns}
        for metric in metrics:
            validation_value = row.get(f"{metric}_validation")
            holdout_value = row.get(f"{metric}_holdout")
            if pd.isna(validation_value) or pd.isna(holdout_value):
                relative = None
                absolute = None
            else:
                absolute = float(holdout_value) - float(validation_value)
                relative = (
                    absolute / abs(float(validation_value))
                    if float(validation_value) != 0
                    else None
                )
            records.append(
                {
                    **identity,
                    "metric": metric,
                    "validation_value": None
                    if pd.isna(validation_value)
                    else float(validation_value),
                    "holdout_value": None
                    if pd.isna(holdout_value)
                    else float(holdout_value),
                    "absolute_difference": absolute,
                    "relative_difference": relative,
                }
            )
    return cast(list[dict[str, Any]], _json_safe(records))


def _filter_frame(frame: pd.DataFrame, filters: Mapping[str, Any]) -> pd.DataFrame:
    filtered = frame.copy()
    for column, value in filters.items():
        filtered = filtered.loc[filtered[column] == value]
    return filtered


def _metric_value(frame: pd.DataFrame, model: str, metric: str) -> float:
    row = frame.loc[frame["model"].astype(str) == model]
    if row.empty:
        raise FinalHoldoutEvaluationError(f"missing {metric} for model {model}")
    return float(row.iloc[0][metric])


def _inventory_target_row(
    service_target_analysis: pd.DataFrame,
    policy: str,
    forecast_model: str,
) -> dict[str, Any]:
    row = service_target_analysis.loc[
        (service_target_analysis["policy"].astype(str) == policy)
        & (service_target_analysis["forecast_model"].astype(str) == forecast_model)
    ]
    if row.empty:
        raise FinalHoldoutEvaluationError(
            f"missing inventory target row for {policy}/{forecast_model}"
        )
    return cast(dict[str, Any], _json_safe(row.iloc[0].to_dict()))


def _selection_report_value(root: Path, section: str, key: str) -> Any:
    report = _read_json_object(
        root
        / "artifacts"
        / "final_evaluation"
        / f"{FINAL_EVALUATION_PREFIX}_selection_report.json"
    )
    return cast(dict[str, Any], report[section])[key]


def _group_mean(
    frame: pd.DataFrame, group_column: str, value_column: str
) -> dict[str, Any]:
    return {
        str(key): None if pd.isna(value) else float(value)
        for key, value in frame.groupby(group_column, sort=True)[value_column]
        .mean()
        .items()
    }


def _actual_lookup_from_forecasts(
    forecasts: pd.DataFrame,
) -> dict[tuple[str, str], pd.DataFrame]:
    first_model = sorted(forecasts["model"].astype(str).unique())[0]
    actuals = forecasts.loc[forecasts["model"].astype(str) == first_model].copy()
    return {
        (str(unique_id), _date_label(pd.Timestamp(cutoff))): group[
            ["ds", "y"]
        ].sort_values("ds")
        for (unique_id, cutoff), group in actuals.groupby(
            ["unique_id", "cutoff"],
            sort=True,
        )
    }


def _forecast_lookup_from_forecasts(
    forecasts: pd.DataFrame,
) -> dict[tuple[str, str, str], pd.DataFrame]:
    return {
        (
            str(unique_id),
            _date_label(pd.Timestamp(cutoff)),
            str(model),
        ): group.sort_values("ds")
        for (unique_id, cutoff, model), group in forecasts.groupby(
            ["unique_id", "cutoff", "model"],
            sort=True,
        )
    }


def _lead_time_lookup(
    lead_time_draws: pd.DataFrame,
) -> dict[tuple[str, str, int, int], int]:
    return {
        (
            str(row["unique_id"]),
            _date_label(pd.Timestamp(row["cutoff"])),
            int(row["replication"]),
            int(row["review_event_index"]),
        ): int(row["lead_time_days"])
        for row in lead_time_draws.to_dict(orient="records")
    }


def _lead_time_path_signature(lead_time_draws: pd.DataFrame) -> str:
    columns = [
        "unique_id",
        "cutoff",
        "replication",
        "review_event_index",
        "lead_time_days",
    ]
    normalized = _normalize_dates(lead_time_draws, ("cutoff",))[columns].sort_values(
        columns
    )
    return hashlib.sha256(normalized.to_csv(index=False).encode("utf-8")).hexdigest()


def _initial_open_orders(
    scenario: dict[str, Any],
    actuals: pd.DataFrame,
) -> list[_OpenOrder]:
    quantity = int(scenario["initial_units_on_order"])
    if quantity <= 0:
        return []
    first_date = pd.Timestamp(actuals["ds"].iloc[0])
    lead_time = max(1, int(round(float(scenario["lead_time_mean_days"]) / 2)))
    return [
        _OpenOrder(
            quantity=quantity,
            arrival_date=first_date + pd.to_timedelta(lead_time, unit="D"),
        )
    ]


def _receive_arrivals(open_orders: list[_OpenOrder], date: pd.Timestamp) -> int:
    arrivals = [order for order in open_orders if order.arrival_date <= date]
    open_orders[:] = [order for order in open_orders if order.arrival_date > date]
    return int(sum(order.quantity for order in arrivals))


def _units_on_order(open_orders: list[_OpenOrder]) -> int:
    return int(sum(order.quantity for order in open_orders))


def _empty_inventory_totals() -> dict[str, float]:
    return {
        "total_demand": 0.0,
        "fulfilled_demand": 0.0,
        "lost_units": 0.0,
        "stockout_days": 0.0,
        "sum_on_hand": 0.0,
        "max_on_hand": 0.0,
        "number_orders": 0.0,
        "total_ordered_units": 0.0,
        "holding_cost": 0.0,
        "stockout_cost": 0.0,
        "ordering_cost": 0.0,
        "total_operating_cost": 0.0,
        "purchase_value": 0.0,
        "supplier_capacity_constrained_units": 0.0,
    }


def _update_inventory_totals(
    totals: dict[str, float],
    *,
    demand: int,
    fulfilled: int,
    lost_units: int,
    ending_on_hand: int,
    holding_cost: float,
    stockout_cost: float,
    ordering_cost: float,
    operating_cost: float,
    purchase_value: float,
    order_diagnostics: dict[str, Any],
) -> dict[str, float]:
    updated = dict(totals)
    updated["total_demand"] += demand
    updated["fulfilled_demand"] += fulfilled
    updated["lost_units"] += lost_units
    updated["stockout_days"] += 1 if lost_units > 0 and demand > 0 else 0
    updated["sum_on_hand"] += ending_on_hand
    updated["max_on_hand"] = max(updated["max_on_hand"], ending_on_hand)
    final_order_quantity = int(order_diagnostics["final_order_quantity"])
    updated["number_orders"] += 1 if final_order_quantity > 0 else 0
    updated["total_ordered_units"] += final_order_quantity
    updated["holding_cost"] += holding_cost
    updated["stockout_cost"] += stockout_cost
    updated["ordering_cost"] += ordering_cost
    updated["total_operating_cost"] += operating_cost
    updated["purchase_value"] += purchase_value
    updated["supplier_capacity_constrained_units"] += int(
        order_diagnostics["capacity_constrained_units"]
    )
    return updated


def _zero_order_diagnostics() -> dict[str, Any]:
    return {
        "unconstrained_order_quantity": 0.0,
        "nonnegative_order_quantity": 0,
        "moq_adjusted_order_quantity": 0,
        "case_pack_adjusted_order_quantity": 0,
        "final_order_quantity": 0,
        "capacity_constrained_units": 0,
    }


def validate_final_outputs_before_write(
    *,
    paths: FinalEvaluationArtifactPaths,
    point_forecasts: pd.DataFrame,
    probabilistic_forecasts: pd.DataFrame,
    calibration_summary: pd.DataFrame,
    interval_metrics: pd.DataFrame,
    inventory_replication_metrics: pd.DataFrame,
    optimization_run_summary: pd.DataFrame,
    config: StockPilotConfig,
) -> None:
    """Validate final output shapes before any final artifact is replaced."""
    existing_outputs = [path for path in paths.final_result_paths() if path.exists()]
    if existing_outputs:
        relative = [str(path) for path in existing_outputs]
        raise FinalHoldoutEvaluationError(
            "final result artifacts already exist and will not be overwritten: "
            f"{relative}"
        )
    expected_rows = expected_final_point_forecast_rows(config)
    if len(point_forecasts) != expected_rows:
        raise FinalHoldoutEvaluationError("final point forecast row count mismatch")
    if len(probabilistic_forecasts) != expected_rows:
        raise FinalHoldoutEvaluationError(
            "final probabilistic forecast row count mismatch"
        )
    expected_calibration_rows = (
        len(LOCKED_FINAL_MODELS)
        * config.forecasting.horizon
        * len(config.uncertainty.nominal_levels)
    )
    if len(calibration_summary) != expected_calibration_rows:
        raise FinalHoldoutEvaluationError("final calibration summary row mismatch")
    if interval_metrics.empty:
        raise FinalHoldoutEvaluationError("final interval metrics are empty")
    if inventory_replication_metrics.empty:
        raise FinalHoldoutEvaluationError("final inventory metrics are empty")
    if optimization_run_summary.empty:
        raise FinalHoldoutEvaluationError("final optimization run summary is empty")


def _write_final_outputs(
    *,
    paths: FinalEvaluationArtifactPaths,
    root: Path,
    point_forecasts: pd.DataFrame,
    point_metrics: pd.DataFrame,
    point_metrics_json: Mapping[str, Any],
    diagnostics: Mapping[str, Any],
    probabilistic_forecasts: pd.DataFrame,
    interval_metrics: pd.DataFrame,
    interval_metrics_json: Mapping[str, Any],
    calibration_summary: pd.DataFrame,
    inventory_replication_metrics: pd.DataFrame,
    inventory_summary: pd.DataFrame,
    inventory_daily_trace: pd.DataFrame,
    inventory_recommendations: pd.DataFrame,
    inventory_metrics_json: Mapping[str, Any],
    portfolio_constraints: pd.DataFrame,
    optimization_decisions: pd.DataFrame,
    optimization_run_summary: pd.DataFrame,
    optimized_inventory_metrics: pd.DataFrame,
    optimization_comparison: Mapping[str, Any],
    validation_holdout_comparison: Mapping[str, Any],
    manifest: Mapping[str, Any],
    results_summary: Mapping[str, Any],
    results_document: str,
) -> None:
    for path in paths.final_result_paths():
        _validate_final_write_path(path, root)
        path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_parquet(paths.point_forecasts, point_forecasts)
    _atomic_write_parquet(paths.point_metrics_parquet, point_metrics)
    _atomic_write_json(paths.point_metrics_json, point_metrics_json)
    _atomic_write_json(paths.forecast_diagnostics, diagnostics)
    _atomic_write_parquet(paths.probabilistic_forecasts, probabilistic_forecasts)
    _atomic_write_parquet(paths.interval_metrics_parquet, interval_metrics)
    _atomic_write_json(paths.interval_metrics_json, interval_metrics_json)
    _atomic_write_parquet(paths.calibration_summary, calibration_summary)
    _atomic_write_parquet(
        paths.inventory_replication_metrics, inventory_replication_metrics
    )
    _atomic_write_parquet(paths.inventory_summary, inventory_summary)
    _atomic_write_parquet(paths.inventory_daily_trace, inventory_daily_trace)
    _atomic_write_parquet(paths.inventory_recommendations, inventory_recommendations)
    _atomic_write_json(paths.inventory_metrics_json, inventory_metrics_json)
    _atomic_write_parquet(paths.portfolio_constraints, portfolio_constraints)
    _atomic_write_parquet(paths.optimization_decisions, optimization_decisions)
    _atomic_write_parquet(paths.optimization_run_summary, optimization_run_summary)
    _atomic_write_parquet(
        paths.optimized_inventory_metrics, optimized_inventory_metrics
    )
    _atomic_write_json(paths.optimization_comparison, optimization_comparison)
    _atomic_write_json(
        paths.validation_holdout_comparison, validation_holdout_comparison
    )
    _atomic_write_json(paths.manifest, manifest)
    _atomic_write_json(paths.results_summary, results_summary)
    _atomic_write_text(paths.results_document, results_document)


def package_versions() -> dict[str, str]:
    """Return process and package versions recorded in final artifacts."""
    packages = (
        "pandas",
        "pyarrow",
        "lightgbm",
        "mlforecast",
        "statsforecast",
        "ortools",
        "streamlit",
    )
    versions = {
        "python": platform.python_version(),
        "stockpilot": __version__,
        **forecasting_package_versions(),
    }
    for package in packages:
        if package in versions:
            continue
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not_installed"
    return versions


def _run_state_payload(
    *,
    state: RunState,
    run_id: str,
    started_at: str,
    config_hash: str,
    locked_series_checksum: str,
    holdout_targets_accessed: bool,
    preflight_report_path: str,
    completed_at: str | None = None,
    failure: Mapping[str, Any] | None = None,
    output_paths: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "state": state,
        "started_at": started_at,
        "completed_at": completed_at,
        "configuration_sha256": config_hash,
        "locked_series_checksum_sha256": locked_series_checksum,
        "holdout_targets_accessed": holdout_targets_accessed,
        "preflight_report_path": preflight_report_path,
        "process": {
            "pid": os.getpid(),
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "package_versions": package_versions(),
        "failure": dict(failure) if failure is not None else None,
        "output_paths": dict(output_paths) if output_paths is not None else None,
    }


def _read_run_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return _read_json_object(path)


def _write_run_state(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_json(path, payload)


def _has_unresolved_placeholders(path: Path) -> bool:
    text = path.read_text(encoding="utf-8")
    lowered = text.lower()
    return any(
        marker in lowered if marker.isalpha() else marker in text
        for marker in PLACEHOLDER_MARKERS
    )


def _resolve_project_path(path: str | Path, root: Path) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    return root / candidate


def _validate_final_write_path(path: Path, root: Path) -> None:
    resolved = path.resolve()
    raw_dir = (root / "data" / "raw").resolve()
    try:
        resolved.relative_to(raw_dir)
    except ValueError:
        return
    raise FinalHoldoutEvaluationError(
        f"final artifacts must not write to data/raw: {path}"
    )


def _cleanup_temporary_outputs(paths: FinalEvaluationArtifactPaths) -> None:
    for path in paths.final_result_paths():
        for temp in _temporary_candidates(path):
            if temp.exists():
                temp.unlink()


def _temporary_candidates(path: Path) -> tuple[Path, ...]:
    return (
        path.with_name(f".{path.name}.tmp"),
        path.with_suffix(path.suffix + ".tmp"),
    )


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_text(
        json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temp.replace(path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_bytes(payload)
    temp.replace(path)


def _atomic_write_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temp, index=False)
    temp.replace(path)


def _read_json_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise FinalHoldoutEvaluationError(f"JSON payload must be an object: {path}")
    return payload


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _new_run_id() -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"m5-final-{timestamp}-{uuid.uuid4().hex[:8]}"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise FinalHoldoutEvaluationError(message)


def _emit_progress(
    progress_callback: Callable[[str], None] | None,
    message: str,
) -> None:
    if progress_callback is not None:
        progress_callback(f"Progress: {message}")


def _required_string(value: str | None, name: str) -> str:
    if value is None or not value.strip():
        raise FinalHoldoutEvaluationError(f"final evaluation missing {name}")
    return value


def _required_float(value: float | None, name: str) -> float:
    if value is None:
        raise FinalHoldoutEvaluationError(f"final evaluation missing {name}")
    return float(value)


def _normalize_dates(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    normalized = frame.copy()
    for column in columns:
        normalized[column] = pd.to_datetime(normalized[column], errors="raise")
    return normalized


def _date_label(value: pd.Timestamp) -> str:
    return cast(str, pd.Timestamp(value).date().isoformat())


def _relative_to(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return path.name


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        records.append(cast(dict[str, Any], _json_safe(row.to_dict())))
    return records


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return cast(Any, value).item()
    return value
