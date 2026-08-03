import json
import re
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from stockpilot.release_audit import STREAMLIT_PAGE_TITLES
from stockpilot.ui import artifact_loader
from stockpilot.ui.app import PAGE_TITLES


def test_release_navigation_includes_required_pages() -> None:
    assert PAGE_TITLES == (
        "Executive Overview",
        "Forecast Explorer",
        "Model Evaluation",
        "Uncertainty Evaluation",
        "Inventory Simulator",
        "Service–Cost Trade-off",
        "Replenishment Recommendations",
        "Constrained Optimization",
        "Final Holdout Results",
        "Data and Methodology",
    )


def test_release_audit_page_titles_match_navigation() -> None:
    assert STREAMLIT_PAGE_TITLES == PAGE_TITLES


def test_streamlit_pages_do_not_import_pipeline_or_solver_modules() -> None:
    page_dir = Path("src/stockpilot/ui/pages")
    forbidden_import_tokens = (
        "from stockpilot.pipelines",
        "import stockpilot.pipelines",
        "from stockpilot.forecasting",
        "import stockpilot.forecasting",
        "from stockpilot.uncertainty",
        "import stockpilot.uncertainty",
        "from stockpilot.inventory.simulation",
        "import stockpilot.inventory.simulation",
        "from stockpilot.optimization.solver",
        "import stockpilot.optimization.solver",
        "from ortools",
        "import ortools",
    )
    for page in page_dir.glob("*.py"):
        source = page.read_text(encoding="utf-8")
        for token in forbidden_import_tokens:
            assert token not in source


def test_streamlit_pages_use_current_width_argument() -> None:
    page_dir = Path("src/stockpilot/ui/pages")

    for page in page_dir.glob("*.py"):
        source = page.read_text(encoding="utf-8")
        assert "use_container_width" not in source


def test_streamlit_config_disables_file_watcher_for_demo_server() -> None:
    config = tomllib.loads(Path(".streamlit/config.toml").read_text(encoding="utf-8"))

    assert config["server"]["fileWatcherType"] == "none"
    assert config["server"]["headless"] is True


def test_final_metric_loaders_prefer_json_summaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    point_json = tmp_path / "m5_final_point_metrics.json"
    interval_json = tmp_path / "m5_final_interval_metrics.json"
    point_json.write_text(
        json.dumps(
            {
                "overall": [
                    {
                        "aggregation_level": "overall",
                        "model": "lightgbm_global",
                        "wape": 0.83,
                    }
                ],
                "by_horizon_step": [
                    {
                        "aggregation_level": "horizon_step",
                        "horizon_step": 1,
                        "model": "lightgbm_global",
                        "wape": 0.7,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    interval_json.write_text(
        json.dumps(
            {
                "overall": [
                    {
                        "aggregation_level": "overall",
                        "model": "lightgbm_global",
                        "nominal_level": 0.95,
                        "empirical_coverage": 0.94,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    status = SimpleNamespace(
        point_metrics=tmp_path / "missing_point_metrics.parquet",
        point_metrics_json=point_json,
        interval_metrics=tmp_path / "missing_interval_metrics.parquet",
        interval_metrics_json=interval_json,
    )
    monkeypatch.setattr(
        artifact_loader,
        "final_evaluation_artifact_status",
        lambda prefix=artifact_loader.FINAL_PREFIX: status,
    )

    point_metrics = artifact_loader.load_final_point_metrics()
    interval_metrics = artifact_loader.load_final_interval_metrics()

    assert point_metrics is not None
    assert point_metrics["aggregation_level"].tolist() == ["overall", "horizon_step"]
    assert interval_metrics is not None
    assert interval_metrics["nominal_level"].tolist() == [0.95]


def test_streamlit_parquet_loaders_disable_pyarrow_threads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parquet_path = tmp_path / "m5_demo_policy_sensitivity.parquet"
    parquet_path.write_bytes(b"placeholder")
    status = SimpleNamespace(policy_sensitivity=parquet_path)
    calls: list[dict[str, object]] = []

    def fake_read_parquet(path: Path, **kwargs: object) -> pd.DataFrame:
        calls.append({"path": path, **kwargs})
        return pd.DataFrame([{"micro_fill_rate": 0.95}])

    monkeypatch.setattr(artifact_loader.pd, "read_parquet", fake_read_parquet)
    monkeypatch.setattr(
        artifact_loader,
        "inventory_analysis_artifact_status",
        lambda prefix=artifact_loader.DEMO_PREFIX: status,
    )

    sensitivity = artifact_loader.load_policy_sensitivity()

    assert sensitivity is not None
    assert sensitivity["micro_fill_rate"].tolist() == [0.95]
    assert calls == [
        {
            "path": parquet_path,
            "engine": "pyarrow",
            "use_threads": False,
        }
    ]


def test_release_pages_do_not_render_raw_dict_summaries() -> None:
    page_paths = (
        Path("src/stockpilot/ui/pages/overview.py"),
        Path("src/stockpilot/ui/pages/final_holdout_results.py"),
        Path("src/stockpilot/ui/pages/service_cost_tradeoff.py"),
    )

    for page_path in page_paths:
        source = page_path.read_text(encoding="utf-8")
        assert re.search(r"st\.write\(\s*\{", source) is None
        assert "Key takeaway:" in source


def test_streamlit_release_pages_render_without_exceptions() -> None:
    app = AppTest.from_file("src/stockpilot/ui/app.py")
    app.run(timeout=20)
    assert not app.exception

    for page in (
        "pages/forecast_explorer.py",
        "pages/model_evaluation.py",
        "pages/uncertainty_evaluation.py",
        "pages/inventory_simulator.py",
        "pages/service_cost_tradeoff.py",
        "pages/replenishment_recommendations.py",
        "pages/constrained_optimization.py",
        "pages/final_holdout_results.py",
        "pages/data_methodology.py",
    ):
        app.switch_page(page).run(timeout=20)
        assert not app.exception
