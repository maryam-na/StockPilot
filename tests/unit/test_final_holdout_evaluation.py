import json
from pathlib import Path

import pandas as pd
import pytest

from stockpilot.config import load_config
from stockpilot.final_holdout_evaluation import (
    EXPECTED_LOCKED_SERIES_CHECKSUM,
    FINAL_HOLDOUT_END,
    FINAL_HOLDOUT_START,
    FINAL_TRAINING_END,
    LOCKED_FINAL_MODELS,
    FinalHoldoutEvaluationError,
    _atomic_write_parquet,
    _cleanup_temporary_outputs,
    _lead_time_path_signature,
    _read_run_state,
    _write_run_state,
    attach_policy_model_inventory_costs,
    build_final_manifest,
    build_recovery_authorization,
    calibration_residuals_from_locked_validation,
    cleanup_incomplete_failed_outputs,
    expected_final_point_forecast_rows,
    final_attempt_history,
    final_evaluation_artifact_paths,
    final_holdout_window,
    final_inventory_policy_specs,
    locked_final_forecast_models,
    mask_holdout_targets_for_feature_generation,
    model_rank_changes,
    reject_disallowed_final_run,
    verify_locked_series_date_coverage,
    verify_raw_input_integrity,
)


def test_raw_input_integrity_verifies_size_and_checksum(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    raw_file = raw_dir / "calendar.csv"
    raw_file.write_text("date,d\n2020-01-01,d_1\n", encoding="utf-8")
    digest = _sha256(raw_file)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "raw_input_integrity": {
                    "calendar": {
                        "relative_path": "data/raw/calendar.csv",
                        "byte_size": raw_file.stat().st_size,
                        "sha256": digest,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    verified = verify_raw_input_integrity(manifest, root=tmp_path)

    assert verified["calendar"]["sha256"] == digest
    assert verified["calendar"]["verified"] is True


def test_raw_input_integrity_rejects_checksum_change(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    raw_file = raw_dir / "calendar.csv"
    raw_file.write_text("before\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "raw_input_integrity": {
                    "calendar": {
                        "relative_path": "data/raw/calendar.csv",
                        "byte_size": raw_file.stat().st_size,
                        "sha256": _sha256(raw_file),
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    raw_file.write_text("after\n", encoding="utf-8")

    with pytest.raises(FinalHoldoutEvaluationError, match="raw file size changed"):
        verify_raw_input_integrity(manifest, root=tmp_path)


def test_successful_run_state_transition(tmp_path: Path) -> None:
    path = tmp_path / "run_state.json"
    _write_run_state(
        path,
        {
            "run_id": "unit",
            "state": "preflight_complete",
            "holdout_targets_accessed": False,
        },
    )
    assert _read_run_state(path)["state"] == "preflight_complete"

    _write_run_state(
        path,
        {
            "run_id": "unit",
            "state": "evaluation_complete",
            "holdout_targets_accessed": True,
        },
    )
    assert _read_run_state(path)["state"] == "evaluation_complete"


def test_completed_run_rerun_is_rejected() -> None:
    with pytest.raises(FinalHoldoutEvaluationError, match="already completed"):
        reject_disallowed_final_run(
            {"state": "evaluation_complete", "holdout_targets_accessed": True}
        )


def test_authorized_recovery_allows_original_failed_target_access_state() -> None:
    reject_disallowed_final_run(
        {"state": "evaluation_failed", "holdout_targets_accessed": True},
        authorized_recovery=True,
        recovery_readiness={"recovery_execution_recommendation": {}},
    )


def test_authorized_recovery_rejects_prior_recovery_state() -> None:
    with pytest.raises(FinalHoldoutEvaluationError, match="already recorded"):
        reject_disallowed_final_run(
            {"state": "recovery_evaluation_failed", "holdout_targets_accessed": True},
            authorized_recovery=True,
            recovery_readiness={"recovery_execution_recommendation": {}},
        )


def test_failed_pre_target_outputs_can_be_cleaned(tmp_path: Path) -> None:
    paths = final_evaluation_artifact_paths(tmp_path)
    paths.point_forecasts.parent.mkdir(parents=True)
    paths.point_forecasts.write_text("partial", encoding="utf-8")

    cleanup_incomplete_failed_outputs(
        paths,
        {"state": "evaluation_failed", "holdout_targets_accessed": False},
    )

    assert not paths.point_forecasts.exists()


def test_temporary_outputs_are_removed_on_failure(tmp_path: Path) -> None:
    paths = final_evaluation_artifact_paths(tmp_path)
    temp = paths.point_forecasts.with_suffix(paths.point_forecasts.suffix + ".tmp")
    temp.parent.mkdir(parents=True)
    temp.write_text("temporary", encoding="utf-8")

    _cleanup_temporary_outputs(paths)

    assert not temp.exists()


def test_atomic_parquet_writer_replaces_temp_file(tmp_path: Path) -> None:
    path = tmp_path / "out.parquet"
    frame = pd.DataFrame({"x": [1, 2]})

    _atomic_write_parquet(path, frame)

    assert pd.read_parquet(path).equals(frame)
    assert not path.with_suffix(path.suffix + ".tmp").exists()


def test_service_target_payload_receives_policy_model_costs() -> None:
    micro_macro = pd.DataFrame(
        {
            "aggregation_level": ["policy_model"],
            "policy": ["probabilistic_forecast_sensitivity"],
            "forecast_model": ["lightgbm_global"],
            "macro_mean_series_operating_cost": [12.0],
            "macro_mean_series_avg_inventory": [3.0],
            "micro_total_demand": [100.0],
            "micro_total_fulfilled_demand": [96.0],
            "micro_total_lost_units": [4.0],
            "micro_total_operating_cost": [120.0],
            "micro_total_holding_cost": [30.0],
            "micro_total_stockout_cost": [80.0],
            "micro_total_ordering_cost": [10.0],
            "micro_total_ordered_units": [50.0],
            "micro_total_purchase_value": [75.0],
        }
    )
    service_target = pd.DataFrame(
        {
            "policy": ["probabilistic_forecast_sensitivity"],
            "forecast_model": ["lightgbm_global"],
            "micro_fill_rate": [0.96],
        }
    )

    enriched = attach_policy_model_inventory_costs(
        micro_macro_metrics=micro_macro,
        service_target_analysis=service_target,
    )

    assert enriched["micro_total_operating_cost"].iloc[0] == pytest.approx(120.0)
    assert enriched["micro_total_lost_units"].iloc[0] == pytest.approx(4.0)


def test_recovery_authorization_records_attempt_history(tmp_path: Path) -> None:
    paths = final_evaluation_artifact_paths(tmp_path)
    changed = tmp_path / "src" / "stockpilot" / "final_holdout_evaluation.py"
    changed.parent.mkdir(parents=True)
    changed.write_text("x = 1\n", encoding="utf-8")

    payload = build_recovery_authorization(
        run_id="recovery-run",
        started_at="2026-08-02T00:00:00Z",
        state={
            "run_id": "failed-run",
            "state": "evaluation_failed",
            "failure": {
                "exception_type": "KeyError",
                "message": "'micro_total_operating_cost'",
            },
        },
        readiness={
            "exact_failure_cause": {
                "failed_stage": "comparison",
                "cause": "schema mismatch",
            },
            "holdout_results_exposure": {
                "usable_holdout_results_produced": False,
                "terminal_output_contained_holdout_results": False,
            },
            "scientific_settings_unchanged": {"unchanged_confirmation": True},
        },
        config_hash="abc123",
        validation_artifacts={"artifact_count": 43, "all_hashes_verified": True},
        raw_integrity={},
        root=tmp_path,
        paths=paths,
    )

    assert payload["maximum_permitted_recovery_attempts"] == 1
    assert payload["attempt_history"][0]["run_id"] == "failed-run"
    assert payload["attempt_history"][1]["run_id"] == "recovery-run"
    assert payload["no_usable_holdout_results_exposed"] is True


def test_final_attempt_history_marks_authorized_recovery_complete() -> None:
    history = final_attempt_history(
        run_id="recovery-run",
        authorized_recovery=True,
        recovery_authorization={
            "attempt_history": [
                {"attempt": 1, "run_id": "failed-run", "status": "failed"},
                {
                    "attempt": 2,
                    "run_id": "recovery-run",
                    "status": "authorized_controlled_recovery_pending",
                },
            ]
        },
    )

    assert history[1]["status"] == "authorized_controlled_recovery_complete"
    assert history[1]["final_state"] == "recovery_evaluation_complete"


def test_locked_forecast_models_are_exactly_configured() -> None:
    config = load_config("configs/final_evaluation.yaml")
    models = locked_final_forecast_models(pd.DataFrame(), config)

    assert tuple(model.name for model in models) == (
        "lightgbm_global",
        "seasonal_naive_7",
        "autoets_7",
    )
    assert set(model.name for model in models) == set(LOCKED_FINAL_MODELS)


def test_exact_final_holdout_date_range() -> None:
    window = final_holdout_window(load_config("configs/final_evaluation.yaml"))

    assert window.cutoff == FINAL_TRAINING_END
    assert window.validation_start == FINAL_HOLDOUT_START
    assert window.validation_end == FINAL_HOLDOUT_END
    assert window.horizon == 28


def test_exact_point_forecast_row_count() -> None:
    config = load_config("configs/final_evaluation.yaml")

    assert expected_final_point_forecast_rows(config) == 300 * 28 * 3


def test_holdout_targets_are_masked_for_future_covariates() -> None:
    observations = pd.DataFrame(
        {
            "unique_id": ["a"] * 3,
            "ds": pd.to_datetime(["2016-04-24", "2016-04-25", "2016-04-26"]),
            "y": [1, 2, 3],
            "sell_price": [1.0, 9.0, 10.0],
        }
    )

    masked = mask_holdout_targets_for_feature_generation(
        observations,
        holdout_start=FINAL_HOLDOUT_START,
        holdout_end=FINAL_HOLDOUT_END,
    )

    assert masked.loc[masked["ds"] == FINAL_TRAINING_END, "y"].iloc[0] == 1
    assert masked.loc[masked["ds"] >= FINAL_HOLDOUT_START, "y"].isna().all()
    assert masked.loc[masked["ds"] >= FINAL_HOLDOUT_START, "sell_price"].notna().all()


def test_locked_series_date_coverage_uses_metadata_only() -> None:
    dates = pd.date_range("2016-04-24", "2016-05-22", freq="D")
    metadata = pd.DataFrame(
        {
            "unique_id": ["a"] * len(dates),
            "ds": dates,
        }
    )

    coverage = verify_locked_series_date_coverage(
        metadata=metadata,
        unique_ids=["a"],
        holdout_start=FINAL_HOLDOUT_START,
        holdout_end=FINAL_HOLDOUT_END,
        training_end=FINAL_TRAINING_END,
    )

    assert coverage["holdout_day_count"] == 28
    assert coverage["training_end"] == "2016-04-24"


def test_calibration_residual_dates_precede_holdout() -> None:
    residuals = calibration_residuals_from_locked_validation(
        config=load_config("configs/final_evaluation.yaml"),
        root=Path("."),
        final_cutoff=FINAL_TRAINING_END,
        final_target_start=FINAL_HOLDOUT_START,
    )

    assert pd.to_datetime(residuals["ds"]).max() < FINAL_HOLDOUT_START
    assert set(residuals["model"].astype(str).unique()) == set(LOCKED_FINAL_MODELS)


def test_common_random_number_signature_is_policy_independent() -> None:
    draws = pd.DataFrame(
        {
            "unique_id": ["a", "a"],
            "cutoff": pd.to_datetime(["2016-04-24", "2016-04-24"]),
            "replication": [0, 0],
            "review_event_index": [0, 1],
            "lead_time_days": [3, 5],
        }
    )

    assert _lead_time_path_signature(draws) == _lead_time_path_signature(
        draws.sample(frac=1, random_state=1)
    )


def test_optimization_source_is_separate_from_selected_inventory_policy() -> None:
    config = load_config("configs/final_evaluation.yaml")
    selected = final_inventory_policy_specs(config)[-1]

    assert selected.policy == "probabilistic_forecast_sensitivity"
    assert config.final_evaluation.optimization_source_policy == "point_forecast"
    assert (
        config.final_evaluation.optimization_source_forecast_model
        == selected.forecast_model
    )


def test_final_manifest_schema_contains_required_sections() -> None:
    config = load_config("configs/final_evaluation.yaml")
    paths = final_evaluation_artifact_paths(Path("."))
    point_metrics = _point_metrics()
    interval_metrics = _interval_metrics()
    manifest = build_final_manifest(
        run_id="unit",
        config=config,
        config_path=Path("configs/final_evaluation.yaml"),
        preflight_report={
            "checks": {
                "validation_artifacts": {
                    "artifact_count": 43,
                    "all_hashes_verified": True,
                },
                "raw_input_integrity": {},
            }
        },
        point_metrics=point_metrics,
        interval_metrics=interval_metrics,
        calibration_summary=_calibration_summary(),
        inventory_metrics={
            "selected_policy_results": {},
            "service_target_analysis": [],
        },
        optimization_comparison={"scenario_source_metrics": []},
        validation_holdout_comparison={"no_post_holdout_reselection": True},
        artifact_paths=paths,
        root=Path("."),
    )

    assert manifest["run_id"] == "unit"
    assert manifest["executed_once"] is True
    assert manifest["settings_modified_after_target_access"] is False
    assert manifest["separate_optimization_source"]["source_policy"] == "point_forecast"


def test_validation_to_holdout_rank_changes_are_reported_without_reselection() -> None:
    validation = pd.DataFrame(
        {
            "model": ["lightgbm_global", "seasonal_naive_7"],
            "wape": [0.20, 0.30],
        }
    )
    holdout = pd.DataFrame(
        {
            "model": ["lightgbm_global", "seasonal_naive_7"],
            "wape": [0.40, 0.25],
        }
    )

    changes = model_rank_changes(validation, holdout, metric="wape")

    assert changes[0]["model"] == "seasonal_naive_7"
    assert changes[0]["rank_change"] == pytest.approx(-1.0)


def test_no_post_holdout_reselection_lock_values() -> None:
    config = load_config("configs/final_evaluation.yaml")

    assert config.final_evaluation.locked_series_checksum_sha256 == (
        EXPECTED_LOCKED_SERIES_CHECKSUM
    )
    assert config.final_evaluation.primary_forecast_model == "lightgbm_global"
    assert config.final_evaluation.selected_service_multiplier == pytest.approx(0.50)


def _point_metrics() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "aggregation_level": ["overall"],
            "model": ["lightgbm_global"],
            "observation_count": [8400],
            "mae": [1.0],
            "rmse": [1.1],
            "wape": [0.2],
            "forecast_bias": [0.01],
            "revenue_weighted_wape": [0.21],
        }
    )


def _interval_metrics() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "aggregation_level": ["overall"],
            "model": ["lightgbm_global"],
            "nominal_level": [0.95],
            "empirical_coverage": [0.94],
            "coverage_gap": [-0.01],
            "mean_interval_width": [3.0],
            "median_interval_width": [2.5],
            "interval_score": [4.0],
        }
    )


def _calibration_summary() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": ["lightgbm_global"],
            "nominal_level": [0.95],
            "residual_count": [1200],
            "available_residual_count": [1200],
        }
    )


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()
