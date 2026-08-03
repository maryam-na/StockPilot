"""Validation-only final-evaluation lock artifacts."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import pandas as pd
import yaml

from stockpilot.config import StockPilotConfig, load_config
from stockpilot.evaluation.holdout_guard import (
    FinalHoldoutAccessGuard,
    derive_final_holdout_window,
)
from stockpilot.paths import project_root

VALIDATION_PREFIX = "m5_portfolio"
FINAL_EVALUATION_PREFIX = "m5_final"
CANDIDATE_MODELS: tuple[str, ...] = (
    "last_value",
    "seasonal_naive_7",
    "seasonal_naive_28",
    "autoets_7",
    "lightgbm_global",
)
BENCHMARK_MODEL = "seasonal_naive_7"
FALLBACK_MODEL = "autoets_7"
SERVICE_TARGET = 0.95
PRIMARY_OPTIMIZATION_SCENARIO = "balanced"

MODEL_SELECTION_WEIGHTS: dict[str, float] = {
    "wape": 0.25,
    "mae": 0.10,
    "absolute_bias": 0.10,
    "revenue_weighted_wape": 0.10,
    "cutoff_stability": 0.10,
    "interval_80_quality": 0.10,
    "interval_95_quality": 0.10,
    "inventory_service_performance": 0.10,
    "runtime_reliability": 0.05,
}

EXPENSIVE_PIPELINE_COMMANDS: tuple[str, ...] = (
    "prepare_data",
    "run_baseline_backtest",
    "run_candidate_backtest",
    "run_probabilistic_backtest",
    "run_inventory_simulation",
    "run_inventory_policy_analysis",
    "run_replenishment_optimization",
    "portfolio-all",
)

VALIDATION_ARTIFACT_ROLES: dict[str, str] = {
    "data/processed/m5_portfolio_manifest.json": (
        "prepared-data manifest, validation configuration, and holdout metadata"
    ),
    "data/processed/m5_portfolio_data_quality.json": (
        "prepared-data quality metrics and sample counts"
    ),
    "data/processed/m5_portfolio_series_metadata.parquet": (
        "selected validation-series metadata used to lock final sample"
    ),
    "artifacts/forecasts/m5_portfolio_baseline_backtest.parquet": (
        "baseline validation forecast rows"
    ),
    "artifacts/forecasts/m5_portfolio_candidate_backtest.parquet": (
        "candidate point-forecast validation rows"
    ),
    "artifacts/forecasts/m5_portfolio_probabilistic_backtest.parquet": (
        "probabilistic validation forecast rows and prediction intervals"
    ),
    "artifacts/evaluations/m5_portfolio_backtest_manifest.json": (
        "baseline validation manifest"
    ),
    "artifacts/evaluations/m5_portfolio_baseline_metrics.json": (
        "baseline validation metrics summary"
    ),
    "artifacts/evaluations/m5_portfolio_baseline_metrics.parquet": (
        "baseline validation metrics table"
    ),
    "artifacts/evaluations/m5_portfolio_candidate_manifest.json": (
        "candidate validation manifest and leakage flags"
    ),
    "artifacts/evaluations/m5_portfolio_candidate_metrics.json": (
        "candidate validation metrics summary"
    ),
    "artifacts/evaluations/m5_portfolio_candidate_metrics.parquet": (
        "candidate validation metrics table for model selection"
    ),
    "artifacts/evaluations/m5_portfolio_model_diagnostics.json": (
        "candidate runtime, failure, and clipping diagnostics"
    ),
    "artifacts/evaluations/m5_portfolio_feature_contract.json": (
        "forecast feature contract and price scenario"
    ),
    "artifacts/evaluations/m5_portfolio_lightgbm_feature_importance.json": (
        "LightGBM predictive feature-importance diagnostics"
    ),
    "artifacts/evaluations/m5_portfolio_series_segments.parquet": (
        "validation demand-volume and intermittent-demand segment metadata"
    ),
    "artifacts/evaluations/m5_portfolio_interval_manifest.json": (
        "probabilistic validation manifest and leakage flags"
    ),
    "artifacts/evaluations/m5_portfolio_interval_metrics.json": (
        "prediction-interval validation metrics summary"
    ),
    "artifacts/evaluations/m5_portfolio_interval_metrics.parquet": (
        "prediction-interval validation metrics table for model selection"
    ),
    "artifacts/evaluations/m5_portfolio_calibration_summary.parquet": (
        "pre-holdout conformal calibration summary"
    ),
    "artifacts/evaluations/m5_portfolio_interval_diagnostics.json": (
        "prediction-interval diagnostics and comparison report"
    ),
    "artifacts/inventory/m5_portfolio_logistics_scenarios.parquet": (
        "synthetic logistics scenarios used by validation simulation"
    ),
    "artifacts/inventory/m5_portfolio_lead_time_draws.parquet": (
        "common-random-number lead-time paths"
    ),
    "artifacts/inventory/m5_portfolio_inventory_replication_metrics.parquet": (
        "validation inventory replication outcomes"
    ),
    "artifacts/inventory/m5_portfolio_inventory_summary.parquet": (
        "validation inventory series-level summaries"
    ),
    "artifacts/inventory/m5_portfolio_inventory_daily_trace.parquet": (
        "representative validation inventory traces"
    ),
    "artifacts/inventory/m5_portfolio_replenishment_recommendations.parquet": (
        "validation replenishment recommendation rows"
    ),
    "artifacts/inventory/m5_portfolio_inventory_comparison.json": (
        "inventory policy comparison summary"
    ),
    "artifacts/inventory/m5_portfolio_inventory_manifest.json": (
        "inventory validation manifest and leakage flags"
    ),
    "artifacts/inventory/m5_portfolio_inventory_micro_macro_metrics.parquet": (
        "macro and micro service-cost validation metrics"
    ),
    "artifacts/inventory/m5_portfolio_service_target_analysis.parquet": (
        "validation 95 percent service-target attainment analysis"
    ),
    "artifacts/inventory/m5_portfolio_pareto_frontier.parquet": (
        "validation inventory Pareto-frontier analysis"
    ),
    "artifacts/inventory/m5_portfolio_policy_sensitivity.parquet": (
        "validation interval-multiplier sensitivity analysis"
    ),
    "artifacts/inventory/m5_portfolio_policy_analysis.json": (
        "inventory service-cost analysis report"
    ),
    "artifacts/inventory/m5_portfolio_sensitivity_summary.json": (
        "portfolio sensitivity decision summary"
    ),
    "artifacts/optimization/m5_portfolio_portfolio_constraints.parquet": (
        "synthetic constrained-optimization scenario inputs"
    ),
    "artifacts/optimization/m5_portfolio_optimization_decisions.parquet": (
        "validation constrained-optimization decision rows"
    ),
    "artifacts/optimization/m5_portfolio_optimization_run_summary.parquet": (
        "validation solver status and utilization summaries"
    ),
    (
        "artifacts/optimization/"
        "m5_portfolio_optimized_inventory_replication_metrics.parquet"
    ): "validation constrained inventory replication outcomes",
    "artifacts/optimization/m5_portfolio_optimized_inventory_summary.parquet": (
        "validation constrained inventory summaries"
    ),
    "artifacts/optimization/m5_portfolio_optimized_inventory_daily_trace.parquet": (
        "representative constrained inventory traces"
    ),
    "artifacts/optimization/m5_portfolio_optimization_comparison.json": (
        "constrained optimization service-cost and Pareto comparison"
    ),
    "artifacts/optimization/m5_portfolio_optimization_manifest.json": (
        "optimization validation manifest and leakage flags"
    ),
}


class FinalEvaluationLockError(ValueError):
    """Raised when the final-evaluation lock cannot be produced safely."""


def locked_series_checksum(unique_ids: list[str] | tuple[str, ...]) -> str:
    """Return a SHA-256 checksum for an ordered unique-id list."""
    payload = "\n".join(str(unique_id) for unique_id in unique_ids).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_locked_series_checksum(
    unique_ids: list[str] | tuple[str, ...],
    expected_checksum: str,
) -> None:
    """Reject a locked series list whose ordered checksum has changed."""
    actual = locked_series_checksum(unique_ids)
    if actual != expected_checksum:
        raise FinalEvaluationLockError(
            "locked series checksum changed: "
            f"expected={expected_checksum}, actual={actual}"
        )


def locked_series_from_metadata(series_metadata: pd.DataFrame) -> pd.DataFrame:
    """Return the exact final-lock series table from portfolio metadata."""
    required = (
        "unique_id",
        "item_id",
        "dept_id",
        "cat_id",
        "store_id",
        "state_id",
    )
    missing = sorted(set(required) - set(series_metadata.columns))
    if missing:
        raise FinalEvaluationLockError(f"series metadata missing columns: {missing}")
    locked = (
        series_metadata.loc[:, list(required)]
        .rename(
            columns={
                "dept_id": "department",
                "cat_id": "category",
                "store_id": "store",
                "state_id": "state",
            }
        )
        .sort_values("unique_id", kind="stable")
        .reset_index(drop=True)
    )
    if locked["unique_id"].duplicated().any():
        raise FinalEvaluationLockError("locked series unique_id values must be unique")
    return locked


def hash_validation_artifacts(
    artifact_roles: Mapping[str, str] = VALIDATION_ARTIFACT_ROLES,
    *,
    root: Path | None = None,
) -> list[dict[str, Any]]:
    """Hash validation artifacts used for the final pre-holdout lock."""
    base = project_root() if root is None else root
    records: list[dict[str, Any]] = []
    for relative_path, role in sorted(artifact_roles.items()):
        records.append(hash_artifact(relative_path, role, root=base))
    return records


def hash_artifact(relative_path: str, role: str, *, root: Path) -> dict[str, Any]:
    """Return file-size and SHA-256 metadata for one project-relative artifact."""
    if Path(relative_path).is_absolute():
        raise FinalEvaluationLockError("artifact hash paths must be relative")
    path = root / relative_path
    if not path.exists() or not path.is_file():
        raise FinalEvaluationLockError(f"missing validation artifact: {relative_path}")
    return {
        "relative_path": relative_path,
        "file_size_bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
        "role": role,
    }


def verify_artifact_hashes(
    records: list[Mapping[str, Any]],
    *,
    root: Path | None = None,
) -> None:
    """Reject artifacts whose current size or SHA-256 differs from records."""
    base = project_root() if root is None else root
    for record in records:
        relative_path = str(record["relative_path"])
        current = hash_artifact(
            relative_path,
            str(record.get("role", "validation artifact")),
            root=base,
        )
        expected_size = int(record["file_size_bytes"])
        expected_hash = str(record["sha256"])
        if current["file_size_bytes"] != expected_size:
            raise FinalEvaluationLockError(
                f"artifact size changed for {relative_path}: "
                f"expected={expected_size}, actual={current['file_size_bytes']}"
            )
        if current["sha256"] != expected_hash:
            raise FinalEvaluationLockError(
                f"artifact checksum changed for {relative_path}: "
                f"expected={expected_hash}, actual={current['sha256']}"
            )


def assert_model_selection_weights_sum_to_one(
    weights: Mapping[str, float] = MODEL_SELECTION_WEIGHTS,
) -> None:
    """Validate that predeclared model-selection weights sum to one."""
    total = sum(float(weight) for weight in weights.values())
    if not math.isclose(total, 1.0, abs_tol=1e-12):
        raise FinalEvaluationLockError(f"model-selection weights sum to {total}")


def build_model_selection_table(
    candidate_metrics: pd.DataFrame,
    interval_metrics: pd.DataFrame,
    model_diagnostics: pd.DataFrame,
    sensitivity: pd.DataFrame,
    *,
    weights: Mapping[str, float] = MODEL_SELECTION_WEIGHTS,
    service_target: float = SERVICE_TARGET,
) -> list[dict[str, Any]]:
    """Build a transparent validation-only weighted model-selection table."""
    assert_model_selection_weights_sum_to_one(weights)
    validate_validation_only_frame(sensitivity, artifact_name="policy sensitivity")
    overall = _overall_metric_frame(candidate_metrics)
    interval_overall = _overall_interval_frame(interval_metrics)
    runtime = _runtime_reliability_by_model(model_diagnostics)
    cutoff_stability = _cutoff_wape_stability(candidate_metrics)
    inventory_cost = _inventory_service_cost_by_model(
        sensitivity,
        service_target=service_target,
    )

    raw_records: list[dict[str, Any]] = []
    for model in CANDIDATE_MODELS:
        point = overall.loc[model]
        raw_records.extend(
            [
                _score_input(
                    model,
                    "wape",
                    float(point["wape"]),
                    "lower",
                    "Overall validation WAPE; aggregate numerator and denominator.",
                ),
                _score_input(
                    model,
                    "mae",
                    float(point["mae"]),
                    "lower",
                    "Overall validation MAE.",
                ),
                _score_input(
                    model,
                    "absolute_bias",
                    abs(float(point["forecast_bias"])),
                    "lower",
                    "Absolute overall validation forecast bias.",
                ),
                _score_input(
                    model,
                    "revenue_weighted_wape",
                    float(point["revenue_weighted_wape"]),
                    "lower",
                    "Revenue-weighted validation WAPE where evaluation prices exist.",
                ),
                _score_input(
                    model,
                    "cutoff_stability",
                    float(cutoff_stability[model]),
                    "lower",
                    "Population standard deviation of WAPE across four cutoffs.",
                ),
                _interval_score_input(
                    model,
                    interval_overall,
                    level=0.80,
                ),
                _interval_score_input(
                    model,
                    interval_overall,
                    level=0.95,
                ),
                _score_input(
                    model,
                    "inventory_service_performance",
                    float(inventory_cost[model]),
                    "lower",
                    "Lowest validation operating cost with micro fill rate >= 0.95.",
                ),
                _score_input(
                    model,
                    "runtime_reliability",
                    float(runtime[model]),
                    "lower",
                    "Total validation runtime seconds plus a failure penalty.",
                ),
            ]
        )

    scored = _normalize_scores(raw_records, weights)
    return sorted(scored, key=lambda row: (row["criterion"], row["rank"], row["model"]))


def total_model_scores(
    scoring_table: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate weighted model-selection scores by model."""
    totals: dict[str, float] = {model: 0.0 for model in CANDIDATE_MODELS}
    for row in scoring_table:
        totals[str(row["model"])] += float(row["weighted_score"])
    records = [
        {"model": model, "total_weighted_score": score}
        for model, score in totals.items()
    ]
    return sorted(
        records,
        key=lambda row: (-float(row["total_weighted_score"]), str(row["model"])),
    )


def select_primary_forecast_model(
    scoring_table: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Select the primary, benchmark, and fallback models from score totals."""
    totals = total_model_scores(scoring_table)
    primary = str(totals[0]["model"])
    return {
        "primary_forecast_model": primary,
        "benchmark_model": BENCHMARK_MODEL,
        "fallback_model": FALLBACK_MODEL,
        "total_scores": totals,
        "decision_rule": (
            "highest weighted validation-only score; seasonal-naive-7 retained "
            "as benchmark; AutoETS retained as statistical fallback"
        ),
    }


def select_inventory_policy(
    sensitivity: pd.DataFrame,
    *,
    service_target: float = SERVICE_TARGET,
) -> dict[str, Any]:
    """Select the lowest-cost validation policy satisfying micro-fill target."""
    validate_validation_only_frame(sensitivity, artifact_name="policy sensitivity")
    required = {
        "forecast_model",
        "interval_level",
        "service_multiplier",
        "macro_fill_rate",
        "micro_fill_rate",
        "total_lost_units",
        "total_operating_cost",
        "total_purchase_value",
        "replication_fill_rate_attainment_rate",
        "fill_rate_p05",
        "fill_rate_median",
        "fill_rate_p95",
        "conformal_coverage_claim",
        "final_holdout_used",
    }
    missing = sorted(required - set(sensitivity.columns))
    if missing:
        raise FinalEvaluationLockError(f"policy sensitivity missing columns: {missing}")
    eligible = sensitivity.loc[sensitivity["micro_fill_rate"] >= service_target]
    if eligible.empty:
        raise FinalEvaluationLockError(
            f"no inventory sensitivity combination meets micro fill >= {service_target}"
        )
    best = eligible.sort_values(
        [
            "total_operating_cost",
            "total_lost_units",
            "total_purchase_value",
            "forecast_model",
            "interval_level",
            "service_multiplier",
        ],
        ascending=[True, True, True, True, True, True],
    ).iloc[0]
    multiplier = float(best["service_multiplier"])
    interval_level = float(best["interval_level"])
    is_endpoint = multiplier in {0.0, 1.0}
    return {
        "policy": "probabilistic_forecast_sensitivity",
        "base_policy": "probabilistic_forecast",
        "forecast_model": str(best["forecast_model"]),
        "interval_level": interval_level,
        "service_multiplier": multiplier,
        "service_target": float(service_target),
        "macro_fill_rate": float(best["macro_fill_rate"]),
        "micro_fill_rate": float(best["micro_fill_rate"]),
        "replication_fill_rate_attainment_rate": float(
            best["replication_fill_rate_attainment_rate"]
        ),
        "fill_rate_p05": float(best["fill_rate_p05"]),
        "fill_rate_median": float(best["fill_rate_median"]),
        "fill_rate_p95": float(best["fill_rate_p95"]),
        "total_lost_units": float(best["total_lost_units"]),
        "total_operating_cost": float(best["total_operating_cost"]),
        "total_purchase_value": float(best["total_purchase_value"]),
        "is_interpolated_multiplier": not is_endpoint,
        "conformal_coverage_claim": bool(best["conformal_coverage_claim"]),
        "final_holdout_used": bool(best["final_holdout_used"]),
        "service_multiplier_interpretation": (
            "operational safety multiplier, not a calibrated prediction interval"
            if not is_endpoint
            else "configured endpoint from the available prediction interval family"
        ),
        "selection_rule": (
            "lowest total validation operating cost among combinations with "
            "micro fill rate >= 0.95"
        ),
    }


def select_optimization_configuration(
    optimization_comparison: Mapping[str, Any],
    config: StockPilotConfig,
) -> dict[str, Any]:
    """Lock constrained-optimization settings from validation artifacts."""
    metrics = pd.DataFrame(optimization_comparison["scenario_source_metrics"])
    selected_policy = "point_forecast"
    selected_model = "lightgbm_global"
    selected_rows = metrics.loc[
        (metrics["source_policy"] == selected_policy)
        & (metrics["source_forecast_model"] == selected_model)
    ].sort_values("constraint_scenario")
    if selected_rows.empty:
        raise FinalEvaluationLockError(
            "selected optimization source combination missing from validation results"
        )
    scenario_ratios = {
        name: {
            "review_budget_ratio": float(scenario.review_budget_ratio),
            "receiving_capacity_ratio": float(scenario.receiving_capacity_ratio),
        }
        for name, scenario in sorted(config.optimization.constraint_scenarios.items())
    }
    source_metrics = _records_from_frame(
        selected_rows.loc[
            :,
            [
                "constraint_scenario",
                "micro_fill_rate",
                "macro_fill_rate",
                "lost_units",
                "total_operating_cost",
                "purchase_value",
                "total_deferred_units",
            ],
        ]
    )
    return {
        "source_policy": selected_policy,
        "source_forecast_model": selected_model,
        "primary_constraint_scenario": PRIMARY_OPTIMIZATION_SCENARIO,
        "constraint_scenarios": tuple(sorted(scenario_ratios)),
        "scenario_ratios": scenario_ratios,
        "solver": config.optimization.solver,
        "solver_settings": {
            "solver_time_limit_seconds": (
                config.optimization.solver_time_limit_seconds
            ),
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
            "objective_warning": (
                "The optimizer objective is a forecast-derived target-gap proxy, "
                "not realized lost sales."
            ),
        },
        "validation_source_metrics": source_metrics,
        "selection_rationale": (
            "Selected as the validation constrained source with the lowest total "
            "operating cost in the balanced and nonbinding scenarios and the "
            "lowest purchase value across all constrained scenarios. No constrained "
            "source reached the 95% micro-fill target during validation."
        ),
    }


def validate_validation_only_frame(
    frame: pd.DataFrame,
    *,
    artifact_name: str,
) -> None:
    """Reject validation-selection inputs that declare final-holdout use."""
    if (
        "final_holdout_used" in frame.columns
        and frame["final_holdout_used"].astype(bool).any()
    ):
        raise FinalEvaluationLockError(f"{artifact_name} indicates final-holdout use")


def validate_validation_only_manifest(
    payload: Mapping[str, Any],
    *,
    artifact_name: str,
) -> None:
    """Reject manifests that indicate final-holdout leakage."""
    leakage_keys = (
        "future_targets_used",
        "final_holdout_used_for_calibration",
        "final_holdout_used_for_interval_evaluation",
        "final_holdout_used_for_inventory",
        "actual_validation_demand_used_by_optimizer",
    )
    for key in leakage_keys:
        if bool(payload.get(key, False)):
            raise FinalEvaluationLockError(f"{artifact_name} has leakage flag {key}")
    if "final_holdout_untouched" in payload and not bool(
        payload["final_holdout_untouched"]
    ):
        raise FinalEvaluationLockError(
            f"{artifact_name} does not confirm untouched final holdout"
        )


def build_final_evaluation_lock(
    *,
    root: Path | None = None,
    locked_timestamp: str = "validation_only_pre_holdout_lock_v1",
) -> dict[str, Any]:
    """Build and write the immutable validation-only final-evaluation lock."""
    base = project_root() if root is None else root
    config = load_config(base / "configs" / "portfolio.yaml")
    final_dir = base / "artifacts" / "final_evaluation"
    final_dir.mkdir(parents=True, exist_ok=True)

    series_metadata = pd.read_parquet(
        base / "data" / "processed" / f"{VALIDATION_PREFIX}_series_metadata.parquet",
        columns=[
            "unique_id",
            "item_id",
            "dept_id",
            "cat_id",
            "store_id",
            "state_id",
            "last_date",
        ],
    )
    holdout_window = derive_final_holdout_window(config, series_metadata)
    guard = FinalHoldoutAccessGuard(holdout_window)
    guard.record_metadata_read(
        requested_columns=tuple(series_metadata.columns),
        context="lock selected-series metadata and derive final-holdout dates",
    )

    candidate_metrics = pd.read_parquet(
        base
        / "artifacts"
        / "evaluations"
        / f"{VALIDATION_PREFIX}_candidate_metrics.parquet"
    )
    interval_metrics = pd.read_parquet(
        base
        / "artifacts"
        / "evaluations"
        / f"{VALIDATION_PREFIX}_interval_metrics.parquet"
    )
    diagnostics = pd.DataFrame(
        _read_json(
            base
            / "artifacts"
            / "evaluations"
            / f"{VALIDATION_PREFIX}_model_diagnostics.json"
        )
    )
    sensitivity = pd.read_parquet(
        base
        / "artifacts"
        / "inventory"
        / f"{VALIDATION_PREFIX}_policy_sensitivity.parquet"
    )
    policy_analysis = cast(
        dict[str, Any],
        _read_json(
            base
            / "artifacts"
            / "inventory"
            / f"{VALIDATION_PREFIX}_policy_analysis.json"
        ),
    )
    optimization_comparison = cast(
        dict[str, Any],
        _read_json(
            base
            / "artifacts"
            / "optimization"
            / f"{VALIDATION_PREFIX}_optimization_comparison.json"
        ),
    )
    candidate_manifest = cast(
        dict[str, Any],
        _read_json(
            base
            / "artifacts"
            / "evaluations"
            / f"{VALIDATION_PREFIX}_candidate_manifest.json"
        ),
    )
    interval_manifest = cast(
        dict[str, Any],
        _read_json(
            base
            / "artifacts"
            / "evaluations"
            / f"{VALIDATION_PREFIX}_interval_manifest.json"
        ),
    )
    inventory_manifest = cast(
        dict[str, Any],
        _read_json(
            base
            / "artifacts"
            / "inventory"
            / f"{VALIDATION_PREFIX}_inventory_manifest.json"
        ),
    )
    optimization_manifest = cast(
        dict[str, Any],
        _read_json(
            base
            / "artifacts"
            / "optimization"
            / f"{VALIDATION_PREFIX}_optimization_manifest.json"
        ),
    )
    feature_contract = cast(
        dict[str, Any],
        _read_json(
            base
            / "artifacts"
            / "evaluations"
            / f"{VALIDATION_PREFIX}_feature_contract.json"
        ),
    )
    for name, manifest in (
        ("candidate manifest", candidate_manifest),
        ("interval manifest", interval_manifest),
        ("inventory manifest", inventory_manifest),
        ("optimization manifest", optimization_manifest),
    ):
        validate_validation_only_manifest(manifest, artifact_name=name)

    locked_series = locked_series_from_metadata(series_metadata)
    unique_ids = [str(value) for value in locked_series["unique_id"].tolist()]
    series_checksum = locked_series_checksum(unique_ids)
    validate_locked_series_checksum(unique_ids, series_checksum)
    locked_series_path = final_dir / f"{FINAL_EVALUATION_PREFIX}_locked_series.parquet"
    locked_series.to_parquet(locked_series_path, index=False)

    artifact_hashes = hash_validation_artifacts(root=base)
    hash_path = final_dir / f"{FINAL_EVALUATION_PREFIX}_validation_artifact_hashes.json"
    hash_payload = {
        "artifact_count": len(artifact_hashes),
        "validation_source_prefix": VALIDATION_PREFIX,
        "temporary_caches_hashed": False,
        "artifacts": artifact_hashes,
    }
    _write_json(hash_path, hash_payload)

    scoring_table = build_model_selection_table(
        candidate_metrics,
        interval_metrics,
        diagnostics,
        sensitivity,
    )
    forecast_selection = select_primary_forecast_model(scoring_table)
    inventory_selection = select_inventory_policy(sensitivity)
    optimization_selection = select_optimization_configuration(
        optimization_comparison,
        config,
    )
    report = _selection_report(
        config=config,
        locked_timestamp=locked_timestamp,
        holdout_window=holdout_window.as_dict(),
        unique_ids=unique_ids,
        series_checksum=series_checksum,
        scoring_table=scoring_table,
        forecast_selection=forecast_selection,
        inventory_selection=inventory_selection,
        optimization_selection=optimization_selection,
        artifact_hashes=artifact_hashes,
        policy_analysis=policy_analysis,
        candidate_metrics=candidate_metrics,
        interval_metrics=interval_metrics,
        diagnostics=diagnostics,
        feature_contract=feature_contract,
        guard=guard,
    )
    report_path = final_dir / f"{FINAL_EVALUATION_PREFIX}_selection_report.json"
    _write_json(report_path, report)

    final_config = _final_config_payload(
        config=config,
        unique_ids=unique_ids,
        series_checksum=series_checksum,
        holdout_window=holdout_window.as_dict(),
        forecast_selection=forecast_selection,
        inventory_selection=inventory_selection,
        optimization_selection=optimization_selection,
        feature_contract=feature_contract,
    )
    config_path = base / "configs" / "final_evaluation.yaml"
    _write_yaml(config_path, final_config)

    plan_markdown = render_final_evaluation_plan(report)
    plan_path = base / "docs" / "FINAL_EVALUATION_PLAN.md"
    plan_path.write_text(plan_markdown, encoding="utf-8")

    return {
        "config_path": str(config_path.relative_to(base)),
        "locked_series_path": str(locked_series_path.relative_to(base)),
        "hash_path": str(hash_path.relative_to(base)),
        "report_path": str(report_path.relative_to(base)),
        "plan_path": str(plan_path.relative_to(base)),
        "report": report,
    }


def render_final_evaluation_plan(report: Mapping[str, Any]) -> str:
    """Render a deterministic human-readable final evaluation plan."""
    forecast = cast(Mapping[str, Any], report["forecast_selection"])
    inventory = cast(Mapping[str, Any], report["inventory_policy_selection"])
    optimization = cast(Mapping[str, Any], report["optimization_selection"])
    holdout = cast(Mapping[str, Any], report["final_holdout"])
    metrics = cast(Mapping[str, Any], report["forecast_validation_metrics"])
    selected_metrics = cast(
        Mapping[str, Any],
        cast(Mapping[str, Any], metrics["overall_point_metrics"])[
            forecast["primary_forecast_model"]
        ],
    )
    lines = [
        "# Final Evaluation Plan",
        "",
        "This is the immutable validation-only decision lock for the one-time",
        "final-holdout evaluation. It does not report final-holdout demand or",
        "final-holdout performance.",
        "",
        "## Locked Scope",
        "",
        f"- Validation source prefix: `{report['validation_source_prefix']}`.",
        f"- Final output prefix: `{report['final_output_prefix']}`.",
        f"- Locked series count: `{report['locked_series_count']}`.",
        f"- Locked series checksum: `{report['locked_series_checksum_sha256']}`.",
        (
            "- Final holdout date range: "
            f"`{holdout['final_holdout_start']}` through "
            f"`{holdout['final_holdout_end']}`."
        ),
        "- Final-holdout target values were not read during this lock.",
        "",
        "## Forecast Model Lock",
        "",
        f"- Primary model: `{forecast['primary_forecast_model']}`.",
        f"- Benchmark model: `{forecast['benchmark_model']}`.",
        f"- Fallback model: `{forecast['fallback_model']}`.",
        (
            "- Primary validation metrics: "
            f"WAPE `{float(selected_metrics['wape']):.6f}`, "
            f"MAE `{float(selected_metrics['mae']):.6f}`, "
            f"RMSE `{float(selected_metrics['rmse']):.6f}`, "
            f"bias `{float(selected_metrics['forecast_bias']):.6f}`, "
            f"revenue-weighted WAPE "
            f"`{float(selected_metrics['revenue_weighted_wape']):.6f}`."
        ),
        (
            "- Selection weights were fixed before scoring and sum to "
            f"`{sum(MODEL_SELECTION_WEIGHTS.values()):.2f}`."
        ),
        "",
        "## Inventory Policy Lock",
        "",
        f"- Policy: `{inventory['policy']}`.",
        f"- Forecast model: `{inventory['forecast_model']}`.",
        f"- Interval level: `{float(inventory['interval_level']):.2f}`.",
        f"- Service multiplier: `{float(inventory['service_multiplier']):.2f}`.",
        f"- Micro fill rate: `{float(inventory['micro_fill_rate']):.6f}`.",
        f"- Macro fill rate: `{float(inventory['macro_fill_rate']):.6f}`.",
        f"- Total operating cost: `{float(inventory['total_operating_cost']):.2f}`.",
        f"- 5th-percentile fill rate: `{float(inventory['fill_rate_p05']):.6f}`.",
        (
            "- Service multiplier interpretation: "
            f"{inventory['service_multiplier_interpretation']}."
        ),
        "",
        "## Optimization Lock",
        "",
        (
            "- Source policy/model: "
            f"`{optimization['source_policy']} / "
            f"{optimization['source_forecast_model']}`."
        ),
        (
            "- Locked scenarios: "
            + ", ".join(f"`{name}`" for name in optimization["constraint_scenarios"])
            + "."
        ),
        f"- Primary constrained scenario for headline review: "
        f"`{optimization['primary_constraint_scenario']}`.",
        "- Solver: `cp_sat`, one worker, seed `42`, time limit `1.0` second.",
        "",
        "## Acceptance Criteria",
        "",
        "- Use exactly the locked 300 series.",
        "- Use exactly the locked model parameters and feature contract.",
        "- Fit models only through the day before the final holdout.",
        "- Forecast the 28-day holdout once.",
        "- Create intervals from pre-holdout calibration residuals only.",
        "- Evaluate point forecasts once.",
        "- Run the selected inventory policy once with locked assumptions.",
        "- Evaluate the nonbinding, balanced, and tight optimization scenarios once.",
        "- Never change model, policy, or scenario settings after holdout results.",
        "- Clearly label final-holdout results separately from validation results.",
        "",
        "## Abort Conditions",
        "",
    ]
    for condition in cast(list[str], report["abort_conditions"]):
        lines.append(f"- {condition}")
    lines.extend(
        [
            "",
            "## Limitations",
            "",
        ]
    )
    for limitation in cast(list[str], report["limitations"]):
        lines.append(f"- {limitation}")
    return "\n".join(lines) + "\n"


def final_plan_is_deterministic(report: Mapping[str, Any]) -> bool:
    """Return whether rendering the plan twice produces identical content."""
    return render_final_evaluation_plan(report) == render_final_evaluation_plan(report)


def _selection_report(
    *,
    config: StockPilotConfig,
    locked_timestamp: str,
    holdout_window: dict[str, str],
    unique_ids: list[str],
    series_checksum: str,
    scoring_table: list[dict[str, Any]],
    forecast_selection: dict[str, Any],
    inventory_selection: dict[str, Any],
    optimization_selection: dict[str, Any],
    artifact_hashes: list[dict[str, Any]],
    policy_analysis: Mapping[str, Any],
    candidate_metrics: pd.DataFrame,
    interval_metrics: pd.DataFrame,
    diagnostics: pd.DataFrame,
    feature_contract: Mapping[str, Any],
    guard: FinalHoldoutAccessGuard,
) -> dict[str, Any]:
    return cast(
        dict[str, Any],
        _json_safe(
            {
                "lock_timestamp": locked_timestamp,
                "analysis_scope": (
                    "Final pre-holdout decision lock built from validation "
                    "artifacts only."
                ),
                "validation_source_prefix": VALIDATION_PREFIX,
                "final_output_prefix": FINAL_EVALUATION_PREFIX,
                "final_holdout": {
                    **holdout_window,
                    "target_values_read": False,
                    "target_values_exposed": False,
                    "access_guard_attempts": guard.access_attempts,
                },
                "locked_series_count": len(unique_ids),
                "locked_series_checksum_sha256": series_checksum,
                "locked_series_path": (
                    "artifacts/final_evaluation/m5_final_locked_series.parquet"
                ),
                "selected_unique_ids": unique_ids,
                "forecast_selection": forecast_selection,
                "model_selection_weights": dict(MODEL_SELECTION_WEIGHTS),
                "model_selection_scoring_table": scoring_table,
                "forecast_validation_metrics": _forecast_validation_metrics(
                    candidate_metrics,
                    interval_metrics,
                    diagnostics,
                ),
                "feature_contract_version": feature_contract.get("schema_version"),
                "price_scenario": feature_contract.get("price_feature_scenario"),
                "inventory_policy_selection": inventory_selection,
                "inventory_cost_assumptions": {
                    "source": "synthetic validation scenario, not M5 observations",
                    "configured_ranges": _inventory_config_assumptions(config),
                    "validation_cost_distributions": policy_analysis.get(
                        "cost_distributions", {}
                    ),
                },
                "optimization_selection": optimization_selection,
                "validation_artifact_hash_count": len(artifact_hashes),
                "validation_artifact_hashes": artifact_hashes,
                "expensive_pipeline_execution": "not_performed",
                "expensive_pipeline_commands_forbidden_during_lock": (
                    list(EXPENSIVE_PIPELINE_COMMANDS)
                ),
                "acceptance_criteria": [
                    "use exactly the locked 300 series",
                    "use exactly the locked model parameters",
                    "fit models only through the day before the final holdout",
                    "forecast the 28-day holdout once",
                    "create intervals from pre-holdout calibration residuals",
                    "evaluate point forecasts once",
                    "run the selected inventory policy once using locked assumptions",
                    "evaluate the three optimization scenarios once",
                    "never modify model or policy settings afterward",
                    "distinguish holdout results from validation results",
                ],
                "abort_conditions": [
                    "locked-series checksum does not match the report/config",
                    "any validation artifact hash or file size differs from the lock",
                    "raw-file integrity metadata differs from prepared manifest values",
                    "final-holdout targets are requested during planning or selection",
                    "model parameters, feature contract, interval method, service "
                    "target, or scenario ratios differ from the lock",
                    "forecast, inventory, sensitivity, or optimization settings are "
                    "changed after holdout results are observed",
                ],
                "limitations": [
                    "Validation artifacts use synthetic logistics and synthetic costs.",
                    "M5 does not contain observed inventory positions, lead times, "
                    "supplier limits, budgets, or stockout economics.",
                    "The selected service multiplier is interpolated and has no "
                    "conformal coverage guarantee.",
                    "Constrained optimization uses a forecast-derived target-gap "
                    "proxy, not realized lost-sales optimization.",
                    "No constrained optimization source reached 95% micro fill rate in "
                    "validation.",
                    "This report makes no measured business-impact claim.",
                ],
                "unresolved_concerns_requiring_human_approval": [
                    "Approve the LightGBM primary model despite AutoETS having "
                    "slightly lower validation WAPE and MAE.",
                    "Approve the interpolated 0.50 service multiplier as an "
                    "operational policy despite no conformal coverage interpretation.",
                    "Approve use of synthetic cost and logistics assumptions for "
                    "stakeholder-facing final-holdout scenario analysis.",
                    "Approve point_forecast/lightgbm_global as the constrained "
                    "optimization source despite unconstrained service policy using "
                    "the probabilistic sensitivity multiplier.",
                    "Decide whether a future optimizer should support the selected "
                    "lambda=0.50 policy directly before any production use.",
                ],
            }
        ),
    )


def _final_config_payload(
    *,
    config: StockPilotConfig,
    unique_ids: list[str],
    series_checksum: str,
    holdout_window: dict[str, str],
    forecast_selection: Mapping[str, Any],
    inventory_selection: Mapping[str, Any],
    optimization_selection: Mapping[str, Any],
    feature_contract: Mapping[str, Any],
) -> dict[str, Any]:
    payload = config.model_dump(mode="json")
    payload["dataset"]["output_filename_prefix"] = FINAL_EVALUATION_PREFIX
    payload["synthetic_logistics"]["enabled"] = True
    payload["synthetic_logistics"]["scenario_name"] = (
        "synthetic_portfolio_final_validation"
    )
    payload["synthetic_logistics"]["scenario_version"] = (
        "synthetic-portfolio-validation-v1"
    )
    payload["optimization"]["source_policy_models"] = [
        {
            "policy": optimization_selection["source_policy"],
            "forecast_model": optimization_selection["source_forecast_model"],
        }
    ]
    payload["optimization"]["constraint_scenarios"] = cast(
        Mapping[str, Any],
        optimization_selection["scenario_ratios"],
    )
    payload["application"]["title"] = "StockPilot Final Evaluation"
    payload["application"]["status"] = "final_evaluation_locked"
    payload["final_evaluation"] = {
        "enabled": True,
        "validation_source_prefix": VALIDATION_PREFIX,
        "output_prefix": FINAL_EVALUATION_PREFIX,
        "selected_series_source": "existing m5_portfolio sample",
        "locked_series_path": (
            "artifacts/final_evaluation/m5_final_locked_series.parquet"
        ),
        "locked_series_checksum_sha256": series_checksum,
        "selected_unique_ids": unique_ids,
        **holdout_window,
        "primary_forecast_model": forecast_selection["primary_forecast_model"],
        "benchmark_model": forecast_selection["benchmark_model"],
        "fallback_model": forecast_selection["fallback_model"],
        "model_selection_weights": dict(MODEL_SELECTION_WEIGHTS),
        "feature_contract_version": feature_contract.get("schema_version"),
        "price_scenario": feature_contract.get("price_feature_scenario"),
        "interval_method": config.uncertainty.method,
        "interval_levels": list(config.uncertainty.nominal_levels),
        "calibration_settings": config.uncertainty.model_dump(mode="json"),
        "selected_inventory_policy": inventory_selection["policy"],
        "selected_inventory_base_policy": inventory_selection["base_policy"],
        "selected_inventory_forecast_model": inventory_selection["forecast_model"],
        "selected_interval_level": inventory_selection["interval_level"],
        "selected_service_multiplier": inventory_selection["service_multiplier"],
        "service_multiplier_interpretation": inventory_selection[
            "service_multiplier_interpretation"
        ],
        "selected_multiplier_has_conformal_coverage_claim": inventory_selection[
            "conformal_coverage_claim"
        ],
        "service_target": inventory_selection["service_target"],
        "inventory_cost_assumptions": _inventory_config_assumptions(config),
        "simulation_replications": (
            config.inventory_simulation.simulation_replications
        ),
        "lead_time_assumptions": _lead_time_config_assumptions(config),
        "common_random_numbers": config.inventory_simulation.common_random_numbers,
        "optimization_source_policy": optimization_selection["source_policy"],
        "optimization_source_forecast_model": optimization_selection[
            "source_forecast_model"
        ],
        "optimization_primary_constraint_scenario": optimization_selection[
            "primary_constraint_scenario"
        ],
        "optimization_constraint_scenarios": optimization_selection["scenario_ratios"],
        "optimization_solver_settings": optimization_selection["solver_settings"],
        "optimization_objective_settings": optimization_selection["objective_settings"],
    }
    return cast(dict[str, Any], _json_safe(payload))


def _forecast_validation_metrics(
    candidate_metrics: pd.DataFrame,
    interval_metrics: pd.DataFrame,
    diagnostics: pd.DataFrame,
) -> dict[str, Any]:
    overall = _overall_metric_frame(candidate_metrics)
    interval_overall = _overall_interval_frame(interval_metrics)
    by_cutoff = candidate_metrics.loc[
        candidate_metrics["aggregation_level"] == "validation_window"
    ]
    by_segment = candidate_metrics.loc[
        candidate_metrics["aggregation_level"] == "demand_volume_segment"
    ]
    by_horizon = candidate_metrics.loc[
        candidate_metrics["aggregation_level"] == "horizon_step"
    ]
    intermittent_intervals = interval_metrics.loc[
        interval_metrics["aggregation_level"] == "intermittent_status"
    ]
    return {
        "overall_point_metrics": {
            model: _series_to_metric_dict(
                overall.loc[
                    model,
                    [
                        "mae",
                        "rmse",
                        "wape",
                        "forecast_bias",
                        "revenue_weighted_wape",
                    ],
                ]
            )
            for model in CANDIDATE_MODELS
        },
        "wape_by_validation_cutoff": _nested_metric(
            by_cutoff,
            index_column="model",
            value_column="wape",
            column_name="validation_window",
        ),
        "wape_by_demand_volume_segment": _nested_metric(
            by_segment,
            index_column="model",
            value_column="wape",
            column_name="demand_volume_segment",
        ),
        "horizon_wape_std": {
            str(model): float(group["wape"].std(ddof=0))
            for model, group in by_horizon.groupby("model", sort=True)
        },
        "overall_interval_metrics": _interval_records(interval_overall),
        "intermittent_interval_metrics": _records_from_frame(
            intermittent_intervals.loc[
                :,
                [
                    "model",
                    "nominal_level",
                    "is_intermittent",
                    "empirical_coverage",
                    "mean_interval_width",
                    "interval_score",
                ],
            ]
        ),
        "runtime_and_failures": _records_from_frame(
            diagnostics.groupby("model", as_index=False).agg(
                total_runtime_seconds=("model_runtime_seconds", "sum"),
                failed_series_count=("failed_series_count", "sum"),
                fitted_series_count=("fitted_series_count", "sum"),
                forecast_row_count=("forecast_row_count", "sum"),
            )
        ),
    }


def _overall_metric_frame(candidate_metrics: pd.DataFrame) -> pd.DataFrame:
    overall = candidate_metrics.loc[
        candidate_metrics["aggregation_level"] == "overall"
    ].set_index("model")
    missing = sorted(set(CANDIDATE_MODELS) - set(overall.index))
    if missing:
        raise FinalEvaluationLockError(f"candidate metrics missing models: {missing}")
    return overall


def _overall_interval_frame(interval_metrics: pd.DataFrame) -> pd.DataFrame:
    overall = interval_metrics.loc[
        interval_metrics["aggregation_level"] == "overall"
    ].copy()
    missing = sorted(set(CANDIDATE_MODELS) - set(overall["model"].astype(str)))
    if missing:
        raise FinalEvaluationLockError(f"interval metrics missing models: {missing}")
    return overall


def _runtime_reliability_by_model(model_diagnostics: pd.DataFrame) -> dict[str, float]:
    diagnostics = model_diagnostics.copy()
    diagnostics["runtime_reliability"] = (
        diagnostics["model_runtime_seconds"]
        + diagnostics["failed_series_count"].astype(float) * 3600.0
    )
    grouped = diagnostics.groupby("model")["runtime_reliability"].sum()
    return {model: float(grouped.loc[model]) for model in CANDIDATE_MODELS}


def _cutoff_wape_stability(candidate_metrics: pd.DataFrame) -> dict[str, float]:
    cutoff = candidate_metrics.loc[
        candidate_metrics["aggregation_level"] == "validation_window"
    ]
    grouped = cutoff.groupby("model")["wape"].std(ddof=0)
    return {model: float(grouped.loc[model]) for model in CANDIDATE_MODELS}


def _inventory_service_cost_by_model(
    sensitivity: pd.DataFrame,
    *,
    service_target: float,
) -> dict[str, float]:
    max_penalty = float(sensitivity["total_operating_cost"].max()) * 10.0
    costs: dict[str, float] = {}
    for model in CANDIDATE_MODELS:
        eligible = sensitivity.loc[
            (sensitivity["forecast_model"] == model)
            & (sensitivity["micro_fill_rate"] >= service_target)
        ]
        costs[model] = (
            float(eligible["total_operating_cost"].min())
            if not eligible.empty
            else max_penalty
        )
    return costs


def _interval_score_input(
    model: str,
    interval_overall: pd.DataFrame,
    *,
    level: float,
) -> dict[str, Any]:
    row = interval_overall.loc[
        (interval_overall["model"] == model)
        & (interval_overall["nominal_level"] == level)
    ].iloc[0]
    value = float(row["interval_score"]) + (10.0 * abs(float(row["coverage_gap"])))
    criterion = f"interval_{int(level * 100)}_quality"
    qualification = (
        f"Composite interval score plus coverage-gap penalty; coverage "
        f"{float(row['empirical_coverage']):.6f}, gap "
        f"{float(row['coverage_gap']):.6f}, mean width "
        f"{float(row['mean_interval_width']):.6f}, interval score "
        f"{float(row['interval_score']):.6f}."
    )
    return _score_input(model, criterion, value, "lower", qualification)


def _score_input(
    model: str,
    criterion: str,
    value: float,
    direction: str,
    qualification: str,
) -> dict[str, Any]:
    return {
        "model": model,
        "criterion": criterion,
        "value": value,
        "direction": direction,
        "methodological_qualification": qualification,
    }


def _normalize_scores(
    raw_records: list[dict[str, Any]],
    weights: Mapping[str, float],
) -> list[dict[str, Any]]:
    frame = pd.DataFrame(raw_records)
    scored: list[dict[str, Any]] = []
    for criterion, group in frame.groupby("criterion", sort=False):
        values = group["value"].astype(float)
        minimum = float(values.min())
        maximum = float(values.max())
        ascending = str(group.iloc[0]["direction"]) == "lower"
        ranks = values.rank(method="min", ascending=ascending).astype(int)
        for row_index, row in group.iterrows():
            value = float(row["value"])
            if math.isclose(minimum, maximum):
                normalized = 1.0
            elif ascending:
                normalized = (maximum - value) / (maximum - minimum)
            else:
                normalized = (value - minimum) / (maximum - minimum)
            weight = float(weights[str(criterion)])
            scored.append(
                {
                    "model": str(row["model"]),
                    "criterion": str(criterion),
                    "value": value,
                    "rank": int(ranks.loc[row_index]),
                    "weight": weight,
                    "weighted_score": normalized * weight,
                    "methodological_qualification": str(
                        row["methodological_qualification"]
                    ),
                }
            )
    return scored


def _inventory_config_assumptions(config: StockPilotConfig) -> dict[str, Any]:
    inv = config.inventory_simulation
    return {
        "service_mode": inv.service_mode,
        "target_service_level": inv.target_service_level,
        "holding_cost_per_unit_day_min": inv.holding_cost_per_unit_day_min,
        "holding_cost_per_unit_day_max": inv.holding_cost_per_unit_day_max,
        "stockout_cost_per_unit_min": inv.stockout_cost_per_unit_min,
        "stockout_cost_per_unit_max": inv.stockout_cost_per_unit_max,
        "fixed_order_cost_min": inv.fixed_order_cost_min,
        "fixed_order_cost_max": inv.fixed_order_cost_max,
        "purchase_cost_multiplier_min": inv.purchase_cost_multiplier_min,
        "purchase_cost_multiplier_max": inv.purchase_cost_multiplier_max,
        "include_purchase_cost_in_primary_total": (
            inv.include_purchase_cost_in_primary_total
        ),
        "review_period_days": inv.review_period_days,
        "historical_lookback_days": inv.historical_lookback_days,
        "case_pack_size_choices": list(inv.case_pack_size_choices),
        "minimum_order_quantity_multiplier_choices": list(
            inv.minimum_order_quantity_multiplier_choices
        ),
    }


def _lead_time_config_assumptions(config: StockPilotConfig) -> dict[str, Any]:
    inv = config.inventory_simulation
    return {
        "lead_time_mean_days_min": inv.lead_time_mean_days_min,
        "lead_time_mean_days_max": inv.lead_time_mean_days_max,
        "lead_time_std_days_min": inv.lead_time_std_days_min,
        "lead_time_std_days_max": inv.lead_time_std_days_max,
        "common_random_numbers": inv.common_random_numbers,
        "simulation_replications": inv.simulation_replications,
    }


def _nested_metric(
    frame: pd.DataFrame,
    *,
    index_column: str,
    value_column: str,
    column_name: str,
) -> dict[str, dict[str, float]]:
    records: dict[str, dict[str, float]] = {}
    for _, row in frame.iterrows():
        index = str(row[index_column])
        key = str(row[column_name])
        records.setdefault(index, {})[key] = float(row[value_column])
    return records


def _interval_records(interval_overall: pd.DataFrame) -> list[dict[str, Any]]:
    columns = [
        "model",
        "nominal_level",
        "empirical_coverage",
        "coverage_gap",
        "mean_interval_width",
        "median_interval_width",
        "interval_score",
    ]
    return _records_from_frame(interval_overall.loc[:, columns])


def _records_from_frame(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], _json_safe(record))
        for record in frame.to_dict(orient="records")
    ]


def _series_to_metric_dict(series: pd.Series) -> dict[str, float]:
    return {str(key): float(value) for key, value in series.items()}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_yaml(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        yaml.safe_dump(
            _json_safe(payload),
            sort_keys=False,
            allow_unicode=False,
            width=88,
        ),
        encoding="utf-8",
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
