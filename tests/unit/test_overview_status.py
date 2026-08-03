from pathlib import Path
from types import SimpleNamespace

import pytest

from stockpilot.ui.pages.overview import application_status


@pytest.fixture(autouse=True)
def isolate_optimization_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.raw_file_statuses",
        lambda: (
            SimpleNamespace(
                name="calendar.csv",
                path=Path("data/raw/calendar.csv"),
                exists=True,
            ),
            SimpleNamespace(
                name="sell_prices.csv",
                path=Path("data/raw/sell_prices.csv"),
                exists=True,
            ),
            SimpleNamespace(
                name="sales_train_evaluation.csv",
                path=Path("data/raw/sales_train_evaluation.csv"),
                exists=True,
            ),
        ),
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_optimization_manifest",
        lambda: None,
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_final_run_state",
        lambda: None,
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.inventory_analysis_artifact_status",
        lambda: SimpleNamespace(exists=False),
    )


def test_application_status_after_successful_data_preparation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_backtest_manifest",
        lambda: None,
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_candidate_manifest",
        lambda: None,
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_probabilistic_manifest",
        lambda: None,
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_inventory_manifest",
        lambda: None,
    )
    observations = tmp_path / "data" / "processed" / "m5_demo_observations.parquet"
    metadata = tmp_path / "data" / "processed" / "m5_demo_series_metadata.parquet"
    quality = tmp_path / "data" / "processed" / "m5_demo_data_quality.json"
    manifest = tmp_path / "data" / "processed" / "m5_demo_manifest.json"
    for path in (observations, metadata, quality, manifest):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("placeholder", encoding="utf-8")
    monkeypatch.setattr("stockpilot.ui.pages.overview.project_root", lambda: tmp_path)

    status = application_status(
        {
            "output_paths": {
                "observations": str(observations.relative_to(tmp_path)),
                "series_metadata": str(metadata.relative_to(tmp_path)),
                "data_quality": str(quality.relative_to(tmp_path)),
                "manifest": str(manifest.relative_to(tmp_path)),
            }
        }
    )

    assert status["raw_data_available"]
    assert status["data_prepared"]
    assert not status["baseline_backtesting_complete"]
    assert not status["candidate_model_backtesting_complete"]
    assert not status["probabilistic_backtesting_complete"]
    assert not status["forecasting_artifacts_available"]
    assert not status["prediction_intervals_available"]
    assert not status["inventory_simulation_complete"]
    assert not status["service_cost_analysis_complete"]
    assert not status["constrained_optimization_complete"]
    assert not status["final_evaluation_complete"]


def test_application_status_rejects_absolute_manifest_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("stockpilot.ui.pages.overview.project_root", lambda: tmp_path)
    paths = {
        "observations": tmp_path / "data" / "processed" / "observations.parquet",
        "series_metadata": tmp_path / "data" / "processed" / "metadata.parquet",
        "data_quality": tmp_path / "data" / "processed" / "quality.json",
        "manifest": tmp_path / "data" / "processed" / "manifest.json",
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("placeholder", encoding="utf-8")

    status = application_status(
        {"output_paths": {key: str(path) for key, path in paths.items()}}
    )

    assert not status["data_prepared"]


def test_application_status_rejects_manifest_paths_outside_project(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("stockpilot.ui.pages.overview.project_root", lambda: tmp_path)
    outside = tmp_path.parent / "outside-artifact"
    outside.write_text("placeholder", encoding="utf-8")

    status = application_status(
        {
            "output_paths": {
                "observations": "../outside-artifact",
                "series_metadata": "../outside-artifact",
                "data_quality": "../outside-artifact",
                "manifest": "../outside-artifact",
            }
        }
    )

    assert not status["data_prepared"]


def test_application_status_after_successful_constrained_optimization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = {
        "portfolio_constraints": tmp_path
        / "artifacts"
        / "optimization"
        / "constraints.parquet",
        "decisions": tmp_path / "artifacts" / "optimization" / "decisions.parquet",
        "run_summary": tmp_path / "artifacts" / "optimization" / "run_summary.parquet",
        "optimized_replication_metrics": tmp_path
        / "artifacts"
        / "optimization"
        / "replications.parquet",
        "optimized_summary": tmp_path
        / "artifacts"
        / "optimization"
        / "summary.parquet",
        "optimized_daily_trace": tmp_path
        / "artifacts"
        / "optimization"
        / "trace.parquet",
        "comparison": tmp_path / "artifacts" / "optimization" / "comparison.json",
        "manifest": tmp_path / "artifacts" / "optimization" / "manifest.json",
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("placeholder", encoding="utf-8")
    monkeypatch.setattr("stockpilot.ui.pages.overview.project_root", lambda: tmp_path)
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_optimization_manifest",
        lambda: {
            "output_paths": {
                key: str(path.relative_to(tmp_path)) for key, path in paths.items()
            }
        },
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_backtest_manifest",
        lambda: None,
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_candidate_manifest",
        lambda: None,
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_probabilistic_manifest",
        lambda: None,
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_inventory_manifest",
        lambda: None,
    )

    status = application_status(None)

    assert status["constrained_optimization_complete"]


def test_application_status_after_successful_baseline_backtest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = {
        "forecasts": tmp_path / "artifacts" / "forecasts" / "demo.parquet",
        "metrics_parquet": tmp_path / "artifacts" / "evaluations" / "metrics.parquet",
        "metrics_json": tmp_path / "artifacts" / "evaluations" / "metrics.json",
        "manifest": tmp_path / "artifacts" / "evaluations" / "manifest.json",
        "series_segments": tmp_path / "artifacts" / "evaluations" / "segments.parquet",
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("placeholder", encoding="utf-8")
    processed_paths = {
        "observations": tmp_path
        / "data"
        / "processed"
        / "m5_demo_observations.parquet",
        "series_metadata": tmp_path
        / "data"
        / "processed"
        / "m5_demo_series_metadata.parquet",
        "data_quality": tmp_path / "data" / "processed" / "m5_demo_data_quality.json",
        "manifest": tmp_path / "data" / "processed" / "m5_demo_manifest.json",
    }
    for path in processed_paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("placeholder", encoding="utf-8")
    monkeypatch.setattr("stockpilot.ui.pages.overview.project_root", lambda: tmp_path)
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_backtest_manifest",
        lambda: {
            "output_paths": {
                key: str(path.relative_to(tmp_path)) for key, path in paths.items()
            }
        },
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_candidate_manifest",
        lambda: None,
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_probabilistic_manifest",
        lambda: None,
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_inventory_manifest",
        lambda: None,
    )

    status = application_status(
        {
            "output_paths": {
                key: str(path.relative_to(tmp_path))
                for key, path in processed_paths.items()
            }
        }
    )

    assert status["data_prepared"]
    assert status["baseline_backtesting_complete"]
    assert not status["candidate_model_backtesting_complete"]
    assert not status["probabilistic_backtesting_complete"]


def test_application_status_after_successful_candidate_backtest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = {
        "forecasts": tmp_path / "artifacts" / "forecasts" / "candidate.parquet",
        "metrics_parquet": tmp_path
        / "artifacts"
        / "evaluations"
        / "candidate_metrics.parquet",
        "metrics_json": tmp_path
        / "artifacts"
        / "evaluations"
        / "candidate_metrics.json",
        "manifest": tmp_path / "artifacts" / "evaluations" / "candidate_manifest.json",
        "diagnostics": tmp_path / "artifacts" / "evaluations" / "diagnostics.json",
        "feature_contract": tmp_path
        / "artifacts"
        / "evaluations"
        / "feature_contract.json",
        "feature_importance": tmp_path
        / "artifacts"
        / "evaluations"
        / "importance.json",
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("placeholder", encoding="utf-8")
    monkeypatch.setattr("stockpilot.ui.pages.overview.project_root", lambda: tmp_path)
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_backtest_manifest",
        lambda: None,
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_candidate_manifest",
        lambda: {
            "output_paths": {
                key: str(path.relative_to(tmp_path)) for key, path in paths.items()
            }
        },
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_probabilistic_manifest",
        lambda: None,
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_inventory_manifest",
        lambda: None,
    )

    status = application_status(None)

    assert status["candidate_model_backtesting_complete"]
    assert not status["probabilistic_backtesting_complete"]
    assert status["forecasting_artifacts_available"]
    assert not status["prediction_intervals_available"]


def test_application_status_after_successful_probabilistic_backtest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = {
        "forecasts": tmp_path / "artifacts" / "forecasts" / "probabilistic.parquet",
        "interval_metrics_parquet": tmp_path
        / "artifacts"
        / "evaluations"
        / "interval_metrics.parquet",
        "interval_metrics_json": tmp_path
        / "artifacts"
        / "evaluations"
        / "interval_metrics.json",
        "calibration_summary": tmp_path
        / "artifacts"
        / "evaluations"
        / "calibration.parquet",
        "manifest": tmp_path / "artifacts" / "evaluations" / "interval_manifest.json",
        "diagnostics": tmp_path / "artifacts" / "evaluations" / "diagnostics.json",
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("placeholder", encoding="utf-8")
    monkeypatch.setattr("stockpilot.ui.pages.overview.project_root", lambda: tmp_path)
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_backtest_manifest",
        lambda: None,
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_candidate_manifest",
        lambda: None,
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_probabilistic_manifest",
        lambda: {
            "output_paths": {
                key: str(path.relative_to(tmp_path)) for key, path in paths.items()
            }
        },
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_inventory_manifest",
        lambda: None,
    )

    status = application_status(None)

    assert status["probabilistic_backtesting_complete"]
    assert status["prediction_intervals_available"]
    assert not status["inventory_simulation_complete"]
    assert not status["constrained_optimization_complete"]


def test_application_status_after_successful_inventory_simulation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = {
        "logistics_scenarios": tmp_path / "artifacts" / "inventory" / "s.parquet",
        "lead_time_draws": tmp_path / "artifacts" / "inventory" / "lt.parquet",
        "replication_metrics": tmp_path / "artifacts" / "inventory" / "rm.parquet",
        "summary": tmp_path / "artifacts" / "inventory" / "summary.parquet",
        "daily_trace": tmp_path / "artifacts" / "inventory" / "trace.parquet",
        "replenishment_recommendations": tmp_path
        / "artifacts"
        / "inventory"
        / "rec.parquet",
        "comparison": tmp_path / "artifacts" / "inventory" / "comparison.json",
        "manifest": tmp_path / "artifacts" / "inventory" / "manifest.json",
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("placeholder", encoding="utf-8")
    monkeypatch.setattr("stockpilot.ui.pages.overview.project_root", lambda: tmp_path)
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_backtest_manifest",
        lambda: None,
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_candidate_manifest",
        lambda: None,
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_probabilistic_manifest",
        lambda: None,
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_inventory_manifest",
        lambda: {
            "output_paths": {
                key: str(path.relative_to(tmp_path)) for key, path in paths.items()
            }
        },
    )

    status = application_status(None)

    assert status["inventory_simulation_complete"]
    assert status["replenishment_recommendations_complete"]
    assert not status["constrained_optimization_complete"]


def test_application_status_after_final_evaluation_complete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_final_run_state",
        lambda: {"state": "recovery_evaluation_complete"},
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.final_evaluation_artifact_status",
        lambda: SimpleNamespace(exists=True),
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_backtest_manifest",
        lambda: None,
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_candidate_manifest",
        lambda: None,
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_probabilistic_manifest",
        lambda: None,
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_inventory_manifest",
        lambda: None,
    )

    status = application_status(None)

    assert status["final_evaluation_complete"]


def test_application_status_without_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_backtest_manifest",
        lambda: None,
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_candidate_manifest",
        lambda: None,
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_probabilistic_manifest",
        lambda: None,
    )
    monkeypatch.setattr(
        "stockpilot.ui.pages.overview.load_inventory_manifest",
        lambda: None,
    )
    status = application_status(None)

    assert status["raw_data_available"]
    assert not status["data_prepared"]
    assert not status["baseline_backtesting_complete"]
    assert not status["candidate_model_backtesting_complete"]
    assert not status["probabilistic_backtesting_complete"]
    assert not status["forecasting_artifacts_available"]
    assert not status["prediction_intervals_available"]
    assert not status["inventory_simulation_complete"]
    assert not status["constrained_optimization_complete"]
