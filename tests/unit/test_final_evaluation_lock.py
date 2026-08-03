from pathlib import Path

import pandas as pd
import pytest

from stockpilot.config import load_config
from stockpilot.evaluation.holdout_guard import (
    FinalHoldoutAccessError,
    FinalHoldoutAccessGuard,
    FinalHoldoutWindow,
)
from stockpilot.final_evaluation import (
    CANDIDATE_MODELS,
    EXPENSIVE_PIPELINE_COMMANDS,
    MODEL_SELECTION_WEIGHTS,
    FinalEvaluationLockError,
    assert_model_selection_weights_sum_to_one,
    build_model_selection_table,
    final_plan_is_deterministic,
    hash_validation_artifacts,
    locked_series_checksum,
    render_final_evaluation_plan,
    select_inventory_policy,
    validate_locked_series_checksum,
    verify_artifact_hashes,
)


def test_locked_series_checksum_is_deterministic() -> None:
    unique_ids = ["series_a", "series_b", "series_c"]

    assert locked_series_checksum(unique_ids) == locked_series_checksum(unique_ids)


def test_changed_series_list_causes_failure() -> None:
    expected = locked_series_checksum(["series_a", "series_b"])

    with pytest.raises(FinalEvaluationLockError, match="checksum changed"):
        validate_locked_series_checksum(["series_b", "series_a"], expected)


def test_validation_artifact_hash_generation(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.txt"
    artifact.write_text("validation evidence\n", encoding="utf-8")

    records = hash_validation_artifacts(
        {"artifact.txt": "unit-test artifact"},
        root=tmp_path,
    )

    assert records[0]["relative_path"] == "artifact.txt"
    assert records[0]["file_size_bytes"] == artifact.stat().st_size
    assert len(records[0]["sha256"]) == 64


def test_modified_validation_artifact_causes_integrity_failure(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "artifact.txt"
    artifact.write_text("before\n", encoding="utf-8")
    records = hash_validation_artifacts(
        {"artifact.txt": "unit-test artifact"},
        root=tmp_path,
    )

    artifact.write_text("after\n", encoding="utf-8")

    with pytest.raises(FinalEvaluationLockError, match="changed"):
        verify_artifact_hashes(records, root=tmp_path)


def test_final_holdout_target_access_is_blocked() -> None:
    guard = FinalHoldoutAccessGuard(
        FinalHoldoutWindow(
            start=pd.Timestamp("2020-01-03"),
            end=pd.Timestamp("2020-01-05"),
        )
    )
    frame = pd.DataFrame(
        {
            "ds": pd.date_range("2020-01-01", periods=5, freq="D"),
            "y": [1, 2, 3, 4, 5],
        }
    )

    with pytest.raises(FinalHoldoutAccessError, match="blocked read"):
        guard.check_read(
            frame,
            requested_columns=("ds", "y"),
            context="unit test",
        )

    assert guard.access_attempts[-1]["status"] == "blocked"


def test_final_holdout_date_metadata_may_be_read() -> None:
    guard = FinalHoldoutAccessGuard(
        FinalHoldoutWindow(
            start=pd.Timestamp("2020-01-03"),
            end=pd.Timestamp("2020-01-05"),
        )
    )
    frame = pd.DataFrame({"ds": pd.date_range("2020-01-03", periods=3, freq="D")})

    guard.check_read(
        frame,
        requested_columns=("ds",),
        context="metadata date read",
    )

    assert guard.access_attempts[-1]["status"] == "allowed"


def test_model_scoring_uses_validation_artifacts_only() -> None:
    sensitivity = _sensitivity_fixture(final_holdout_used=True)

    with pytest.raises(FinalEvaluationLockError, match="final-holdout"):
        build_model_selection_table(
            _candidate_metrics_fixture(),
            _interval_metrics_fixture(),
            _diagnostics_fixture(),
            sensitivity,
        )


def test_service_policy_selection_uses_validation_artifacts_only() -> None:
    sensitivity = _sensitivity_fixture(final_holdout_used=True)

    with pytest.raises(FinalEvaluationLockError, match="final-holdout"):
        select_inventory_policy(sensitivity)


def test_model_selection_weights_sum_to_one() -> None:
    assert_model_selection_weights_sum_to_one(MODEL_SELECTION_WEIGHTS)

    with pytest.raises(FinalEvaluationLockError, match="sum"):
        assert_model_selection_weights_sum_to_one({"wape": 0.7})


def test_final_configuration_has_no_unresolved_placeholders() -> None:
    text = Path("configs/final_evaluation.yaml").read_text(encoding="utf-8")
    lowered = text.lower()

    assert "todo" not in lowered
    assert "tbd" not in lowered
    assert "placeholder" not in lowered
    assert "<" not in text
    assert ">" not in text


def test_final_prefix_equals_m5_final() -> None:
    config = load_config("configs/final_evaluation.yaml")

    assert config.dataset.output_filename_prefix == "m5_final"
    assert config.final_evaluation.output_prefix == "m5_final"


def test_selected_interval_multiplier_is_recorded_correctly() -> None:
    config = load_config("configs/final_evaluation.yaml")

    assert config.final_evaluation.selected_interval_level == pytest.approx(0.95)
    assert config.final_evaluation.selected_service_multiplier == pytest.approx(0.50)


def test_interpolated_multiplier_is_not_labelled_conformally_calibrated() -> None:
    report = _selection_report()
    inventory = report["inventory_policy_selection"]

    assert inventory["is_interpolated_multiplier"] is True
    assert inventory["conformal_coverage_claim"] is False
    assert (
        "not a calibrated prediction interval"
        in inventory["service_multiplier_interpretation"]
    )


def test_final_evaluation_plan_is_deterministic() -> None:
    report = _selection_report()

    assert final_plan_is_deterministic(report)
    assert render_final_evaluation_plan(report) == render_final_evaluation_plan(report)


def test_lock_cli_does_not_import_expensive_pipelines() -> None:
    source = Path("src/stockpilot/pipelines/lock_final_evaluation.py").read_text(
        encoding="utf-8"
    )

    for command in EXPENSIVE_PIPELINE_COMMANDS:
        assert command not in source
    assert _selection_report()["expensive_pipeline_execution"] == "not_performed"


def _selection_report() -> dict[str, object]:
    return {
        "validation_source_prefix": "m5_portfolio",
        "final_output_prefix": "m5_final",
        "locked_series_count": 300,
        "locked_series_checksum_sha256": "abc123",
        "final_holdout": {
            "final_holdout_start": "2016-04-25",
            "final_holdout_end": "2016-05-22",
        },
        "forecast_selection": {
            "primary_forecast_model": "lightgbm_global",
            "benchmark_model": "seasonal_naive_7",
            "fallback_model": "autoets_7",
        },
        "forecast_validation_metrics": {
            "overall_point_metrics": {
                "lightgbm_global": {
                    "wape": 0.2,
                    "mae": 1.0,
                    "rmse": 1.1,
                    "forecast_bias": -0.01,
                    "revenue_weighted_wape": 0.25,
                }
            }
        },
        "inventory_policy_selection": {
            "policy": "probabilistic_forecast_sensitivity",
            "forecast_model": "lightgbm_global",
            "interval_level": 0.95,
            "service_multiplier": 0.50,
            "micro_fill_rate": 0.953,
            "macro_fill_rate": 0.977,
            "total_operating_cost": 1000.0,
            "fill_rate_p05": 0.90,
            "is_interpolated_multiplier": True,
            "conformal_coverage_claim": False,
            "service_multiplier_interpretation": (
                "Operational interpolation; not a calibrated prediction interval"
            ),
        },
        "optimization_selection": {
            "source_policy": "point_forecast",
            "source_forecast_model": "lightgbm_global",
            "constraint_scenarios": ["nonbinding", "balanced", "tight"],
            "primary_constraint_scenario": "balanced",
        },
        "abort_conditions": ["Holdout target access during lock."],
        "limitations": ["Synthetic logistics and costs."],
        "expensive_pipeline_execution": "not_performed",
    }


def _candidate_metrics_fixture() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for index, model in enumerate(CANDIDATE_MODELS):
        rows.append(
            {
                "aggregation_level": "overall",
                "model": model,
                "mae": 1.0 + index,
                "rmse": 2.0 + index,
                "wape": 1.0 + index,
                "forecast_bias": 0.01 + index,
                "revenue_weighted_wape": 1.5 + index,
            }
        )
        rows.extend(
            [
                {
                    "aggregation_level": "validation_window",
                    "model": model,
                    "validation_window": 1,
                    "wape": 1.0 + index,
                },
                {
                    "aggregation_level": "validation_window",
                    "model": model,
                    "validation_window": 2,
                    "wape": 1.1 + index,
                },
            ]
        )
    return pd.DataFrame(rows)


def _interval_metrics_fixture() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for index, model in enumerate(CANDIDATE_MODELS):
        for level in (0.80, 0.95):
            rows.append(
                {
                    "aggregation_level": "overall",
                    "model": model,
                    "nominal_level": level,
                    "empirical_coverage": level - 0.01,
                    "coverage_gap": -0.01,
                    "mean_interval_width": 1.0 + index,
                    "median_interval_width": 1.0 + index,
                    "interval_score": 2.0 + index,
                }
            )
    return pd.DataFrame(rows)


def _diagnostics_fixture() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": list(CANDIDATE_MODELS),
            "model_runtime_seconds": [1.0, 2.0, 3.0, 4.0, 5.0],
            "failed_series_count": [0, 0, 0, 0, 0],
        }
    )


def _sensitivity_fixture(*, final_holdout_used: bool) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "policy": ["probabilistic_forecast"] * len(CANDIDATE_MODELS),
            "forecast_model": list(CANDIDATE_MODELS),
            "interval_level": [0.95] * len(CANDIDATE_MODELS),
            "service_multiplier": [0.5] * len(CANDIDATE_MODELS),
            "macro_fill_rate": [0.96] * len(CANDIDATE_MODELS),
            "micro_fill_rate": [0.96] * len(CANDIDATE_MODELS),
            "total_lost_units": [10.0, 9.0, 8.0, 7.0, 6.0],
            "total_operating_cost": [100.0, 90.0, 80.0, 70.0, 60.0],
            "total_purchase_value": [50.0, 45.0, 40.0, 35.0, 30.0],
            "replication_fill_rate_attainment_rate": [0.90] * len(CANDIDATE_MODELS),
            "fill_rate_p05": [0.80] * len(CANDIDATE_MODELS),
            "fill_rate_median": [1.0] * len(CANDIDATE_MODELS),
            "fill_rate_p95": [1.0] * len(CANDIDATE_MODELS),
            "conformal_coverage_claim": [False] * len(CANDIDATE_MODELS),
            "final_holdout_used": [final_holdout_used] * len(CANDIDATE_MODELS),
        }
    )
