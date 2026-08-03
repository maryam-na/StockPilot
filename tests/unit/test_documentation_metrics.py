import json
from pathlib import Path

import pandas as pd
import pytest

from stockpilot.documentation_metrics import (
    GENERATED_BLOCK_END,
    GENERATED_BLOCK_START,
    DocumentationMetricsError,
    markdown_table,
    replace_documentation_metric_block,
    update_documentation_metric_blocks,
    validate_documentation_metric_blocks,
)


def test_markdown_table_aligns_numeric_columns() -> None:
    table = markdown_table(("Name", "Rate", "Cost"), [("Policy", "95.00%", "1.00")])

    assert table == "\n".join(
        [
            "| Name | Rate | Cost |",
            "| --- | ---: | ---: |",
            "| Policy | 95.00% | 1.00 |",
        ]
    )


def test_markdown_table_rejects_row_width_mismatch() -> None:
    with pytest.raises(DocumentationMetricsError, match="row width"):
        markdown_table(("Name", "Rate"), [("Policy",)])


def test_replace_documentation_metric_block_reuses_existing_markers() -> None:
    text = "\n".join(
        [
            "# Report",
            "",
            GENERATED_BLOCK_START,
            "old content",
            GENERATED_BLOCK_END,
            "",
            "after",
        ]
    )

    updated = replace_documentation_metric_block(
        text,
        relative_path="README.md",
        generated_body="new content\n",
    )

    assert "old content" not in updated
    assert f"{GENERATED_BLOCK_START}\nnew content\n{GENERATED_BLOCK_END}" in updated
    assert updated.endswith("after")


def test_update_and_validate_documentation_metric_blocks_are_idempotent(
    tmp_path: Path,
) -> None:
    _write_documentation_metric_fixture(tmp_path)

    first_update = update_documentation_metric_blocks(root=tmp_path)

    assert first_update == [
        {"relative_path": "README.md", "updated": True},
        {"relative_path": "docs/FINAL_HOLDOUT_RESULTS.md", "updated": True},
    ]
    assert validate_documentation_metric_blocks(root=tmp_path)["all_valid"] is True

    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    final_report = (tmp_path / "docs" / "FINAL_HOLDOUT_RESULTS.md").read_text(
        encoding="utf-8"
    )
    assert "old readme metrics" not in readme
    assert "old final metrics" not in final_report
    assert "66.00%" in readme
    assert "run-1" in final_report

    second_update = update_documentation_metric_blocks(root=tmp_path)

    assert all(not item["updated"] for item in second_update)


def test_validate_documentation_metric_blocks_detects_stale_content(
    tmp_path: Path,
) -> None:
    _write_documentation_metric_fixture(tmp_path)
    update_documentation_metric_blocks(root=tmp_path)
    readme_path = tmp_path / "README.md"
    readme_path.write_text(
        readme_path.read_text(encoding="utf-8").replace("66.00%", "65.00%", 1),
        encoding="utf-8",
    )

    result = validate_documentation_metric_blocks(root=tmp_path)

    assert result["all_valid"] is False
    assert result["items"][0]["errors"] == ["generated metrics block is stale"]


def _write_documentation_metric_fixture(root: Path) -> None:
    (root / "README.md").write_text(
        "# Fixture\n\n"
        "## Final Results\n\n"
        "old readme metrics\n\n"
        "## Architecture\n\n"
        "Next\n",
        encoding="utf-8",
    )
    final_doc = root / "docs" / "FINAL_HOLDOUT_RESULTS.md"
    final_doc.parent.mkdir(parents=True)
    final_doc.write_text(
        "# Final Holdout Results\n\nIntro.\n\n"
        "## Run State\n\nold final metrics\n\n"
        "## Recovery History\n\nRecovery details.\n",
        encoding="utf-8",
    )
    final_dir = root / "artifacts" / "final_evaluation"
    inventory_dir = root / "artifacts" / "inventory"
    final_dir.mkdir(parents=True)
    inventory_dir.mkdir(parents=True)
    (final_dir / "m5_final_results_summary.json").write_text(
        json.dumps(
            {
                "training_end": "2016-04-24",
                "final_holdout_start": "2016-04-25",
                "final_holdout_end": "2016-05-22",
                "point_forecast_row_count": 112,
                "solver_status_counts": {"OPTIMAL": 1},
            }
        ),
        encoding="utf-8",
    )
    (final_dir / "m5_final_run_state.json").write_text(
        json.dumps({"run_id": "run-1", "state": "complete"}),
        encoding="utf-8",
    )
    (final_dir / "m5_final_evaluation_manifest.json").write_text(
        json.dumps(
            {
                "locked_series_checksum_sha256": "series-checksum",
                "configuration_sha256": "config-checksum",
                "selected_model_and_benchmarks": {
                    "primary": "lightgbm_global",
                    "benchmark": "seasonal_naive_7",
                    "fallback": "autoets_7",
                },
            }
        ),
        encoding="utf-8",
    )
    (final_dir / "m5_final_validation_artifact_hashes.json").write_text(
        json.dumps({"artifact_count": 2, "artifacts": []}),
        encoding="utf-8",
    )
    pd.DataFrame({"unique_id": ["a", "b"]}).to_parquet(
        final_dir / "m5_final_locked_series.parquet",
        index=False,
    )
    pd.DataFrame(
        [
            {
                "aggregation_level": "overall",
                "model": "lightgbm_global",
                "wape": 0.66,
                "mae": 1.1,
                "rmse": 2.2,
                "forecast_bias": -0.1,
                "revenue_weighted_wape": 0.7,
            },
            {
                "aggregation_level": "overall",
                "model": "autoets_7",
                "wape": 0.75,
                "mae": 1.2,
                "rmse": 2.3,
                "forecast_bias": -0.2,
                "revenue_weighted_wape": 0.8,
            },
        ]
    ).to_parquet(final_dir / "m5_final_point_metrics.parquet", index=False)
    pd.DataFrame(
        [
            {
                "aggregation_level": "overall",
                "model": "lightgbm_global",
                "nominal_level": 0.8,
                "empirical_coverage": 0.79,
                "mean_interval_width": 1.5,
                "interval_score": 3.0,
            },
            {
                "aggregation_level": "overall",
                "model": "lightgbm_global",
                "nominal_level": 0.95,
                "empirical_coverage": 0.94,
                "mean_interval_width": 2.5,
                "interval_score": 4.0,
            },
        ]
    ).to_parquet(final_dir / "m5_final_interval_metrics.parquet", index=False)
    (final_dir / "m5_final_inventory_metrics.json").write_text(
        json.dumps(
            {
                "selected_inventory_policy": {
                    "policy": "probabilistic_forecast_sensitivity",
                    "forecast_model": "lightgbm_global",
                    "interval_level": 0.95,
                    "service_multiplier": 0.5,
                },
                "selected_policy_results": {
                    "policy": "probabilistic_forecast_sensitivity",
                    "forecast_model": "lightgbm_global",
                    "macro_fill_rate": 0.96,
                    "micro_fill_rate": 0.93,
                    "micro_total_operating_cost": 123.45,
                    "micro_total_lost_units": 7,
                    "target_service_level": 0.95,
                },
                "service_target_met_by_micro_fill_rate": False,
                "service_target_analysis": [
                    {
                        "policy": "point_forecast",
                        "forecast_model": "lightgbm_global",
                        "macro_fill_rate": 0.9,
                        "micro_fill_rate": 0.88,
                        "micro_total_operating_cost": 100.0,
                        "micro_total_lost_units": 9,
                        "replication_fill_rate_attainment_rate": 0.5,
                    },
                    {
                        "policy": "probabilistic_forecast_sensitivity",
                        "forecast_model": "lightgbm_global",
                        "macro_fill_rate": 0.96,
                        "micro_fill_rate": 0.93,
                        "micro_total_operating_cost": 123.45,
                        "micro_total_lost_units": 7,
                        "replication_fill_rate_attainment_rate": 0.75,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (final_dir / "m5_final_optimization_comparison.json").write_text(
        json.dumps(
            {
                "optimization_source_policy": "point_forecast",
                "optimization_source_forecast_model": "lightgbm_global",
                "constraint_scenarios": ["balanced"],
                "solver_status_counts": {"OPTIMAL": 1},
                "scenario_source_metrics": [
                    {
                        "constraint_scenario": "balanced",
                        "micro_fill_rate": 0.77,
                        "macro_fill_rate": 0.8,
                        "total_operating_cost": 99.0,
                        "lost_units": 8,
                        "total_deferred_units": 3,
                        "purchase_value": 12.0,
                        "source_policy": "point_forecast",
                        "source_forecast_model": "lightgbm_global",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (final_dir / "m5_final_validation_holdout_comparison.json").write_text(
        json.dumps(
            {
                "point_metric_changes": [
                    {
                        "model": "lightgbm_global",
                        "metric": "wape",
                        "validation_value": 0.7,
                        "holdout_value": 0.66,
                        "absolute_difference": -0.04,
                    },
                    {
                        "model": "autoets_7",
                        "metric": "wape",
                        "validation_value": 0.8,
                        "holdout_value": 0.75,
                        "absolute_difference": -0.05,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (inventory_dir / "m5_portfolio_sensitivity_summary.json").write_text(
        json.dumps(
            {
                "overall_lowest_cost_micro_fill_at_least_95": {
                    "micro_fill_rate": 0.95,
                    "macro_fill_rate": 0.97,
                    "total_operating_cost": 999.0,
                    "total_lost_units": 5,
                }
            }
        ),
        encoding="utf-8",
    )
