"""Generate final-result documentation tables from existing artifacts."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pandas as pd

from stockpilot.paths import project_root

GENERATED_BLOCK_START = "<!-- STOCKPILOT:FINAL_METRICS:START -->"
GENERATED_BLOCK_END = "<!-- STOCKPILOT:FINAL_METRICS:END -->"
DOCUMENTATION_METRIC_PATHS: tuple[str, ...] = (
    "README.md",
    "docs/FINAL_HOLDOUT_RESULTS.md",
)


@dataclass(frozen=True)
class DocumentationMetricArtifacts:
    """Loaded artifacts used to render final-result documentation."""

    summary: dict[str, Any]
    run_state: dict[str, Any]
    manifest: dict[str, Any]
    validation_hashes: dict[str, Any]
    point_metrics: pd.DataFrame
    interval_metrics: pd.DataFrame
    inventory_metrics: dict[str, Any]
    optimization_comparison: dict[str, Any]
    validation_holdout_comparison: dict[str, Any]
    portfolio_sensitivity_summary: dict[str, Any]
    locked_series_count: int


class DocumentationMetricsError(RuntimeError):
    """Raised when documentation metrics cannot be rendered safely."""


def markdown_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    alignments: Sequence[str] | None = None,
) -> str:
    """Render a simple GitHub-flavored Markdown table."""
    if not headers:
        raise DocumentationMetricsError("Markdown table requires at least one header")
    expected_width = len(headers)
    for row in rows:
        if len(row) != expected_width:
            raise DocumentationMetricsError("Markdown table row width mismatch")
    column_alignments = alignments or ("left", *("right" for _ in headers[1:]))
    if len(column_alignments) != expected_width:
        raise DocumentationMetricsError("Markdown table alignment width mismatch")
    separators = tuple(
        _markdown_separator(alignment) for alignment in column_alignments
    )
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(separators) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def render_readme_final_metrics(*, root: Path | None = None) -> str:
    """Render the generated README final-results section body."""
    artifacts = load_documentation_metric_artifacts(root=root)
    lines: list[str] = [
        _final_evaluation_intro(artifacts),
        "",
        _point_forecasts_section(
            artifacts,
            heading_level=3,
            readme_style=True,
            title="Forecast Accuracy",
        ),
        "",
        _readme_inventory_highlight_section(artifacts),
        "",
        _readme_optimization_summary_section(artifacts),
        "",
        _readme_detail_links_section(),
        "",
        _generalization_section(
            artifacts,
            heading_level=2,
            bullet_style=False,
            readme_style=True,
        ),
    ]
    return "\n".join(lines).strip() + "\n"


def render_final_holdout_result_metrics(*, root: Path | None = None) -> str:
    """Render the generated metric body for the final-holdout report."""
    artifacts = load_documentation_metric_artifacts(root=root)
    lines: list[str] = [
        _run_state_section(artifacts),
        "",
        _locked_choices_section(artifacts),
        "",
        _point_forecasts_section(artifacts, heading_level=2, readme_style=False),
        "",
        _prediction_intervals_section(artifacts, heading_level=2),
        "",
        _validation_holdout_section(artifacts, heading_level=2),
        "",
        _inventory_results_section(
            artifacts,
            heading_level=2,
            title="Inventory Policy Comparison",
            include_selection_intro=False,
        ),
        "",
        _optimization_section(
            artifacts,
            heading_level=2,
            title="Optimization Scenario Comparison",
            include_context_first=True,
        ),
        "",
        _generalization_section(
            artifacts,
            heading_level=2,
            bullet_style=True,
            readme_style=False,
        ),
    ]
    return "\n".join(lines).strip() + "\n"


def update_documentation_metric_blocks(
    *,
    root: Path | None = None,
    documentation_paths: tuple[str, ...] = DOCUMENTATION_METRIC_PATHS,
) -> list[dict[str, Any]]:
    """Update generated documentation metric blocks in place."""
    root_path = _resolve_root(root)
    results: list[dict[str, Any]] = []
    for relative_path in documentation_paths:
        path = root_path / relative_path
        original = path.read_text(encoding="utf-8")
        expected_body = _render_for_document(relative_path, root=root_path)
        updated = replace_documentation_metric_block(
            original,
            relative_path=relative_path,
            generated_body=expected_body,
        )
        changed = updated != original
        if changed:
            path.write_text(updated, encoding="utf-8")
        results.append({"relative_path": relative_path, "updated": changed})
    return results


def validate_documentation_metric_blocks(
    *,
    root: Path | None = None,
    documentation_paths: tuple[str, ...] = DOCUMENTATION_METRIC_PATHS,
) -> dict[str, Any]:
    """Validate that generated documentation metric blocks match artifacts."""
    root_path = _resolve_root(root)
    items: list[dict[str, Any]] = []
    for relative_path in documentation_paths:
        path = root_path / relative_path
        errors: list[str] = []
        if not path.exists():
            errors.append("documentation file is missing")
            items.append(
                {
                    "relative_path": relative_path,
                    "valid": False,
                    "errors": errors,
                }
            )
            continue
        text = path.read_text(encoding="utf-8")
        expected_body = _render_for_document(relative_path, root=root_path)
        expected_block = _marked_block(expected_body)
        current_block = _extract_marked_block(text)
        if current_block is None:
            errors.append("generated metrics block is missing")
        elif current_block != expected_block:
            errors.append("generated metrics block is stale")
        items.append(
            {
                "relative_path": relative_path,
                "valid": not errors,
                "errors": errors,
            }
        )
    return {
        "all_valid": all(bool(item["valid"]) for item in items),
        "checked_file_count": len(items),
        "items": items,
    }


def replace_documentation_metric_block(
    text: str,
    *,
    relative_path: str,
    generated_body: str,
) -> str:
    """Replace the generated metric block or insert it at known section anchors."""
    marked = _marked_block(generated_body)
    existing = _extract_marked_span(text)
    if existing is not None:
        start, end = existing
        return text[:start] + marked + text[end:]

    if relative_path == "README.md":
        return _replace_readme_final_results(text, marked)
    if relative_path == "docs/FINAL_HOLDOUT_RESULTS.md":
        return _replace_final_holdout_sections(text, marked)
    raise DocumentationMetricsError(
        f"No documentation metric replacement strategy for {relative_path}"
    )


def load_documentation_metric_artifacts(
    *,
    root: Path | None = None,
) -> DocumentationMetricArtifacts:
    """Load existing final-evaluation artifacts required for documentation."""
    root_path = _resolve_root(root)
    final_dir = root_path / "artifacts" / "final_evaluation"
    inventory_dir = root_path / "artifacts" / "inventory"
    locked_series = pd.read_parquet(final_dir / "m5_final_locked_series.parquet")
    return DocumentationMetricArtifacts(
        summary=_read_json_object(final_dir / "m5_final_results_summary.json"),
        run_state=_read_json_object(final_dir / "m5_final_run_state.json"),
        manifest=_read_json_object(final_dir / "m5_final_evaluation_manifest.json"),
        validation_hashes=_read_json_object(
            final_dir / "m5_final_validation_artifact_hashes.json"
        ),
        point_metrics=pd.read_parquet(final_dir / "m5_final_point_metrics.parquet"),
        interval_metrics=pd.read_parquet(
            final_dir / "m5_final_interval_metrics.parquet"
        ),
        inventory_metrics=_read_json_object(
            final_dir / "m5_final_inventory_metrics.json"
        ),
        optimization_comparison=_read_json_object(
            final_dir / "m5_final_optimization_comparison.json"
        ),
        validation_holdout_comparison=_read_json_object(
            final_dir / "m5_final_validation_holdout_comparison.json"
        ),
        portfolio_sensitivity_summary=_read_json_object(
            inventory_dir / "m5_portfolio_sensitivity_summary.json"
        ),
        locked_series_count=int(len(locked_series)),
    )


def _run_state_section(artifacts: DocumentationMetricArtifacts) -> str:
    validation_hash_count = artifacts.validation_hashes.get("artifact_count")
    if not isinstance(validation_hash_count, int):
        validation_hash_count = len(artifacts.validation_hashes.get("artifacts", []))
    run_id = _required_text(artifacts.run_state, "run_id")
    state = _required_text(artifacts.run_state, "state")
    lines = [
        "## Run State",
        "",
        f"- Successful result-producing run ID: `{run_id}`",
        f"- Run state: `{state}`",
        f"- Locked series count: `{artifacts.locked_series_count}`",
        "- Locked series checksum: "
        f"`{_required_text(artifacts.manifest, 'locked_series_checksum_sha256')}`",
        "- Final configuration SHA-256: "
        f"`{_required_text(artifacts.manifest, 'configuration_sha256')}`",
        f"- Validation artifact hashes verified: `{validation_hash_count}`",
        "- Point forecast rows: "
        f"`{_required_int(artifacts.summary, 'point_forecast_row_count'):,}`",
    ]
    return "\n".join(lines)


def _locked_choices_section(artifacts: DocumentationMetricArtifacts) -> str:
    selected_policy = _selected_inventory_policy(artifacts)
    lines = [
        "## Locked Choices",
        "",
        f"- Primary forecast model: `{_selected_model(artifacts, 'primary')}`",
        f"- Benchmark model: `{_selected_model(artifacts, 'benchmark')}`",
        f"- Fallback model: `{_selected_model(artifacts, 'fallback')}`",
        "- Selected inventory policy: "
        f"`{selected_policy['policy']} / {selected_policy['forecast_model']}`",
        "- Selected interval level: "
        f"`{_format_level(_required_float(selected_policy, 'interval_level'))}`",
        "- Selected service multiplier: "
        f"`{_required_float(selected_policy, 'service_multiplier'):.2f}`",
        "- Service target: "
        f"`micro_fill_rate >= {_format_level(_service_target(artifacts))}`",
        "- Optimization source: "
        f"`{_optimization_source_policy(artifacts)} / "
        f"{_optimization_source_model(artifacts)}`",
        "- Optimization scenarios: " + _scenario_list(artifacts),
        "",
        (
            "The selected service multiplier is an operational safety multiplier. "
            "It is not a conformal coverage guarantee."
        ),
    ]
    return "\n".join(lines)


def _point_forecasts_section(
    artifacts: DocumentationMetricArtifacts,
    *,
    heading_level: int,
    readme_style: bool,
    title: str = "Point Forecasts",
) -> str:
    rows = []
    for record in _overall_point_records(artifacts):
        rows.append(
            (
                _code(record["model"]),
                _format_percent(record["wape"]),
                _format_decimal(record["mae"]),
                _format_decimal(record["rmse"]),
                _format_percent(record["forecast_bias"]),
                _format_percent(record["revenue_weighted_wape"]),
            )
        )
    table = markdown_table(
        (
            "Model",
            "Holdout WAPE",
            "MAE",
            "RMSE",
            "Forecast bias",
            "Revenue-weighted WAPE",
        ),
        rows,
    )
    primary = _selected_model(artifacts, "primary")
    best_model = str(_overall_point_records(artifacts)[0]["model"])
    if readme_style:
        note = (
            f"`{primary}` was the locked primary model. `{best_model}` had the best "
            "final-holdout WAPE, and the selection was not changed afterward."
        )
    else:
        note = (
            f"`{best_model}` had the lowest holdout WAPE, but `{primary}` remains "
            "the selected primary model because the primary model was chosen before "
            "holdout target access."
        )
    return "\n".join(
        [
            f"{_heading(heading_level)} {title}",
            "",
            table,
            "",
            note,
        ]
    )


def _readme_inventory_highlight_section(
    artifacts: DocumentationMetricArtifacts,
) -> str:
    selected_policy = _selected_inventory_policy(artifacts)
    validation_selected = _validation_selected_policy(artifacts)
    selected_result = _selected_policy_result(artifacts)
    service_target = _service_target(artifacts)
    target_result = "met" if _micro_service_target_met(artifacts) else "missed"
    policy_label = f"{selected_policy['policy']} / {selected_policy['forecast_model']}"
    interval_level = _format_level(_required_float(selected_policy, "interval_level"))
    multiplier = _required_float(selected_policy, "service_multiplier")
    table = markdown_table(
        (
            "Selected policy",
            "Interval",
            "Multiplier",
            "Validation micro fill",
            "Holdout micro fill",
            "Target",
            "Result",
        ),
        [
            (
                _code(policy_label),
                interval_level,
                f"{multiplier:.2f}",
                _format_percent(validation_selected["micro_fill_rate"]),
                _format_percent(selected_result["micro_fill_rate"]),
                _format_percent(service_target, decimals=0),
                target_result,
            )
        ],
    )
    return "\n".join(
        [
            "### Inventory Policy Result",
            "",
            table,
            "",
            (
                "Macro fill rate is the mean of series-level fill rates; micro fill "
                "rate is total fulfilled demand divided by total demand."
            ),
        ]
    )


def _readme_optimization_summary_section(
    artifacts: DocumentationMetricArtifacts,
) -> str:
    source_label = (
        f"{_optimization_source_policy(artifacts)} / "
        f"{_optimization_source_model(artifacts)}"
    )
    scenarios = _scenario_list(artifacts)
    return "\n".join(
        [
            "### Constraint Stress Test",
            "",
            (
                f"The OR-Tools experiment uses `{source_label}` and scenarios "
                f"{scenarios}. This is a constraint stress test rather than the "
                "recommended inventory policy; its purpose is to show how shared "
                "budget and capacity restrictions force prioritization across SKUs."
            ),
        ]
    )


def _readme_detail_links_section() -> str:
    return (
        "Detailed evaluation tables and methodological definitions are available in "
        "`docs/FINAL_HOLDOUT_RESULTS.md`, `docs/MODEL_CARD.md`, "
        "`docs/INVENTORY_POLICY_CARD.md`, and `docs/OPTIMIZATION_MODEL_CARD.md`."
    )


def _prediction_intervals_section(
    artifacts: DocumentationMetricArtifacts,
    *,
    heading_level: int,
) -> str:
    rows = []
    for record in _overall_interval_records(artifacts):
        rows.append(
            (
                _code(record["model"]),
                _format_percent(record["nominal_level"], decimals=0),
                _format_percent(record["empirical_coverage"]),
                _format_decimal(record["mean_interval_width"]),
                _format_decimal(record["interval_score"]),
            )
        )
    table = markdown_table(
        (
            "Model",
            "Nominal interval",
            "Empirical coverage",
            "Mean width",
            "Interval score",
        ),
        rows,
    )
    return "\n".join(
        [
            f"{_heading(heading_level)} Prediction Intervals",
            "",
            table,
            "",
            (
                "Intervals are prediction intervals for future demand outcomes, "
                "not confidence intervals for a mean forecast."
            ),
        ]
    )


def _inventory_results_section(
    artifacts: DocumentationMetricArtifacts,
    *,
    heading_level: int,
    title: str = "Inventory Results",
    include_selection_intro: bool = True,
) -> str:
    rows = []
    for record in _inventory_policy_records(artifacts):
        rows.append(
            (
                _code(f"{record['policy']} / {record['forecast_model']}"),
                _format_percent(record["macro_fill_rate"]),
                _format_percent(record["micro_fill_rate"]),
                _format_cost(record["micro_total_operating_cost"]),
                _format_units(record["micro_total_lost_units"]),
                _format_percent(record["replication_fill_rate_attainment_rate"]),
            )
        )
    table = markdown_table(
        (
            "Policy / model",
            "Macro fill",
            "Micro fill",
            "Operating cost",
            "Lost units",
            "Replication attainment",
        ),
        rows,
    )
    lines = [f"{_heading(heading_level)} {title}", ""]
    if include_selection_intro:
        selected_policy = _selected_inventory_policy(artifacts)
        validation_selected = _validation_selected_policy(artifacts)
        selected_result = _selected_policy_result(artifacts)
        service_target = _service_target(artifacts)
        target_result = "met" if _micro_service_target_met(artifacts) else "missed"
        policy_label = (
            f"{selected_policy['policy']} / {selected_policy['forecast_model']}"
        )
        interval_level = _format_level(
            _required_float(selected_policy, "interval_level")
        )
        multiplier = _required_float(selected_policy, "service_multiplier")
        service_target_label = _format_percent(service_target, decimals=0)
        lines.extend(
            [
                (
                    "The selected inventory policy was "
                    f"`{policy_label}`, interval level `{interval_level}`, "
                    f"service multiplier `{multiplier:.2f}`. "
                    "Its validation micro fill rate was "
                    f"{_format_percent(validation_selected['micro_fill_rate'])}; "
                    "its final-holdout micro fill rate was "
                    f"{_format_percent(selected_result['micro_fill_rate'])}, so the "
                    f"locked {service_target_label} service target was {target_result}."
                ),
                "",
            ]
        )
    lines.extend(
        [
            table,
            "",
            (
                "Macro fill rate is the mean of series-level fill rates. Micro fill "
                "rate is total fulfilled demand divided by total demand and is not "
                "an average of series-level fill rates."
            ),
            "",
            (
                "Inventory costs, lead times, inventory state, purchase value, and "
                "service assumptions are synthetic scenario values."
            ),
        ]
    )
    return "\n".join(lines)


def _optimization_section(
    artifacts: DocumentationMetricArtifacts,
    *,
    heading_level: int,
    title: str = "Constrained Optimization",
    include_context_first: bool = False,
) -> str:
    source_label = (
        f"{_optimization_source_policy(artifacts)} / "
        f"{_optimization_source_model(artifacts)}"
    )
    context = (
        f"Optimization is a separate `{source_label}` "
        "allocation experiment. It is not a constrained version of the selected "
        "probabilistic inventory policy."
    )
    rows = []
    for record in _optimization_records(artifacts):
        rows.append(
            (
                _code(record["constraint_scenario"]),
                _format_percent(record["micro_fill_rate"]),
                _format_percent(record["macro_fill_rate"]),
                _format_cost(record["total_operating_cost"]),
                _format_units(record["lost_units"]),
                _format_units(record["total_deferred_units"]),
                _format_cost(record["purchase_value"]),
            )
        )
    table = markdown_table(
        (
            "Scenario",
            "Micro fill",
            "Macro fill",
            "Operating cost",
            "Lost units",
            "Deferred units",
            "Purchase value",
        ),
        rows,
    )
    lines = [f"{_heading(heading_level)} {title}", ""]
    if include_context_first:
        lines.extend([context, ""])
    lines.extend([table, "", _solver_status_summary(artifacts)])
    if not include_context_first:
        lines.insert(2, context)
        lines.insert(3, "")
    return "\n".join(lines)


def _validation_holdout_section(
    artifacts: DocumentationMetricArtifacts,
    *,
    heading_level: int,
) -> str:
    rows = []
    for record in _validation_wape_records(artifacts):
        rows.append(
            (
                _code(record["model"]),
                _format_percent(record["validation_value"]),
                _format_percent(record["holdout_value"]),
                _format_percentage_point_change(record["absolute_difference"]),
            )
        )
    point_table = markdown_table(
        ("Model", "Validation WAPE", "Holdout WAPE", "Difference"),
        rows,
    )
    selected_result = _selected_policy_result(artifacts)
    validation_selected = _validation_selected_policy(artifacts)
    inventory_table = markdown_table(
        (
            "Period",
            "Selected-policy micro fill",
            "Macro fill",
            "Operating cost",
            "Lost units",
        ),
        [
            (
                "Validation",
                _format_percent(validation_selected["micro_fill_rate"]),
                _format_percent(validation_selected["macro_fill_rate"]),
                _format_cost(validation_selected["total_operating_cost"]),
                _format_units(validation_selected["total_lost_units"]),
            ),
            (
                "Final holdout",
                _format_percent(selected_result["micro_fill_rate"]),
                _format_percent(selected_result["macro_fill_rate"]),
                _format_cost(selected_result["micro_total_operating_cost"]),
                _format_units(selected_result["micro_total_lost_units"]),
            ),
        ],
    )
    return "\n".join(
        [
            f"{_heading(heading_level)} Validation Versus Holdout",
            "",
            point_table,
            "",
            inventory_table,
            "",
            (
                "The selected inventory policy met the validation micro-fill threshold "
                "but missed it on the final holdout. Validation and holdout operating "
                "costs are reported on different aggregation scopes and should not be "
                "interpreted as directly comparable cost totals."
            ),
        ]
    )


def _generalization_section(
    artifacts: DocumentationMetricArtifacts,
    *,
    heading_level: int,
    bullet_style: bool,
    readme_style: bool,
) -> str:
    selected_result = _selected_policy_result(artifacts)
    service_target = _service_target(artifacts)
    primary = _selected_model(artifacts, "primary")
    best_model = str(_overall_point_records(artifacts)[0]["model"])
    heading = f"{_heading(heading_level)} What Did Not Generalize As Expected?"
    no_reselection = (
        "No post-holdout model reselection, retuning, interval recalibration, "
        "service-multiplier change, or policy replacement was performed."
    )
    model_sentence = (
        f"`{best_model}` achieved better final-holdout WAPE than the locked "
        f"`{primary}` primary model."
    )
    service_sentence = (
        "The selected inventory policy reached "
        f"{_format_percent(selected_result['micro_fill_rate'])} holdout micro fill "
        f"against a locked {_format_percent(service_target, decimals=0)} target."
    )
    if bullet_style:
        return "\n".join(
            [
                heading,
                "",
                f"- {model_sentence}",
                f"- {service_sentence}",
                f"- {no_reselection}",
                ("- These results show why an untouched temporal holdout matters."),
            ]
        )
    if readme_style:
        conclusion = (
            "The scientific takeaway is that the untouched temporal holdout revealed "
            "selection regret and a service shortfall that validation did not fully "
            "anticipate."
        )
    else:
        conclusion = (
            "These results show why an untouched temporal holdout matters: validation "
            "performance alone did not fully predict forecasting rank or "
            "inventory-service performance in the next period."
        )
    return "\n".join(
        [
            heading,
            "",
            f"{model_sentence} {service_sentence} {no_reselection}",
            "",
            conclusion,
        ]
    )


def _final_evaluation_intro(artifacts: DocumentationMetricArtifacts) -> str:
    training_end = _required_text(artifacts.summary, "training_end")
    holdout_start = _required_text(artifacts.summary, "final_holdout_start")
    holdout_end = _required_text(artifacts.summary, "final_holdout_end")
    return (
        f"The final evaluation used {artifacts.locked_series_count} locked item-store "
        f"series. Training ended on `{training_end}`; the final holdout was "
        f"`{holdout_start}` through `{holdout_end}`. "
        "The primary model, benchmark, fallback, inventory policy, interval method, "
        "service multiplier, and optimization source were locked before holdout "
        "target access."
    )


def _render_for_document(relative_path: str, *, root: Path) -> str:
    if relative_path == "README.md":
        return render_readme_final_metrics(root=root)
    if relative_path == "docs/FINAL_HOLDOUT_RESULTS.md":
        return render_final_holdout_result_metrics(root=root)
    raise DocumentationMetricsError(f"Unsupported documentation file: {relative_path}")


def _replace_readme_final_results(text: str, marked: str) -> str:
    header = (
        "## Final Holdout Findings"
        if "## Final Holdout Findings" in text
        else "## Final Results"
    )
    next_header = "\n## Architecture"
    header_start = text.find(header)
    end_start = text.find(next_header)
    if header_start < 0 or end_start < 0 or end_start <= header_start:
        raise DocumentationMetricsError("README final-results anchors were not found")
    content_start = text.find("\n", header_start)
    if content_start < 0:
        raise DocumentationMetricsError("README final-results header is malformed")
    return text[: content_start + 1] + "\n" + marked + "\n" + text[end_start:]


def _replace_final_holdout_sections(text: str, marked: str) -> str:
    start_anchor = "## Run State"
    end_anchor = "\n## Recovery History"
    start = text.find(start_anchor)
    end = text.find(end_anchor)
    if start < 0 or end < 0 or end <= start:
        raise DocumentationMetricsError(
            "Final-holdout report metric anchors were not found"
        )
    return text[:start] + marked + "\n" + text[end:]


def _marked_block(body: str) -> str:
    return f"{GENERATED_BLOCK_START}\n{body.strip()}\n{GENERATED_BLOCK_END}"


def _extract_marked_block(text: str) -> str | None:
    span = _extract_marked_span(text)
    if span is None:
        return None
    start, end = span
    return text[start:end]


def _extract_marked_span(text: str) -> tuple[int, int] | None:
    start = text.find(GENERATED_BLOCK_START)
    end_start = text.find(GENERATED_BLOCK_END)
    if start < 0 and end_start < 0:
        return None
    if start < 0 or end_start < 0 or end_start < start:
        raise DocumentationMetricsError(
            "Generated documentation block markers mismatch"
        )
    return start, end_start + len(GENERATED_BLOCK_END)


def _overall_point_records(
    artifacts: DocumentationMetricArtifacts,
) -> list[dict[str, Any]]:
    frame = artifacts.point_metrics
    _require_columns(
        frame,
        (
            "aggregation_level",
            "model",
            "wape",
            "mae",
            "rmse",
            "forecast_bias",
            "revenue_weighted_wape",
        ),
    )
    overall = frame.loc[frame["aggregation_level"] == "overall"].copy()
    if overall.empty:
        raise DocumentationMetricsError("Point metrics are missing overall rows")
    overall = overall.sort_values(["wape", "model"], kind="mergesort")
    return cast(list[dict[str, Any]], overall.to_dict("records"))


def _overall_interval_records(
    artifacts: DocumentationMetricArtifacts,
) -> list[dict[str, Any]]:
    frame = artifacts.interval_metrics
    _require_columns(
        frame,
        (
            "aggregation_level",
            "model",
            "nominal_level",
            "empirical_coverage",
            "mean_interval_width",
            "interval_score",
        ),
    )
    overall = frame.loc[frame["aggregation_level"] == "overall"].copy()
    if overall.empty:
        raise DocumentationMetricsError("Interval metrics are missing overall rows")
    overall = overall.sort_values(["nominal_level", "model"], kind="mergesort")
    return cast(list[dict[str, Any]], overall.to_dict("records"))


def _inventory_policy_records(
    artifacts: DocumentationMetricArtifacts,
) -> list[dict[str, Any]]:
    records = artifacts.inventory_metrics.get("service_target_analysis")
    if not isinstance(records, list) or not records:
        raise DocumentationMetricsError(
            "Inventory metrics are missing service_target_analysis records"
        )
    normalized: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, dict):
            raise DocumentationMetricsError("Inventory policy record is not an object")
        item = dict(record)
        if "macro_fill_rate" not in item and "macro_mean_series_fill_rate" in item:
            item["macro_fill_rate"] = item["macro_mean_series_fill_rate"]
        normalized.append(item)
    return normalized


def _optimization_records(
    artifacts: DocumentationMetricArtifacts,
) -> list[dict[str, Any]]:
    records = artifacts.optimization_comparison.get("scenario_source_metrics")
    if not isinstance(records, list) or not records:
        raise DocumentationMetricsError(
            "Optimization comparison is missing scenario_source_metrics records"
        )
    normalized: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, dict):
            raise DocumentationMetricsError(
                "Optimization scenario record is not an object"
            )
        normalized.append(record)
    return normalized


def _validation_wape_records(
    artifacts: DocumentationMetricArtifacts,
) -> list[dict[str, Any]]:
    records = artifacts.validation_holdout_comparison.get("point_metric_changes")
    if not isinstance(records, list) or not records:
        raise DocumentationMetricsError(
            "Validation-holdout comparison is missing point_metric_changes records"
        )
    wape_records: list[dict[str, Any]] = []
    holdout_order = {
        str(record["model"]): index
        for index, record in enumerate(_overall_point_records(artifacts))
    }
    for record in records:
        if not isinstance(record, dict):
            raise DocumentationMetricsError(
                "Point metric comparison record is not an object"
            )
        if record.get("metric") == "wape":
            wape_records.append(record)
    if not wape_records:
        raise DocumentationMetricsError(
            "Validation-holdout comparison has no WAPE rows"
        )
    return sorted(
        wape_records,
        key=lambda item: holdout_order.get(str(item["model"]), len(holdout_order)),
    )


def _selected_inventory_policy(
    artifacts: DocumentationMetricArtifacts,
) -> dict[str, Any]:
    policy = artifacts.inventory_metrics.get("selected_inventory_policy")
    if not isinstance(policy, dict):
        raise DocumentationMetricsError("Inventory metrics missing selected policy")
    return policy


def _selected_policy_result(
    artifacts: DocumentationMetricArtifacts,
) -> dict[str, Any]:
    result = artifacts.inventory_metrics.get("selected_policy_results")
    if not isinstance(result, dict):
        raise DocumentationMetricsError(
            "Inventory metrics missing selected policy results"
        )
    if "macro_fill_rate" not in result and "macro_mean_series_fill_rate" in result:
        result = dict(result)
        result["macro_fill_rate"] = result["macro_mean_series_fill_rate"]
    return result


def _validation_selected_policy(
    artifacts: DocumentationMetricArtifacts,
) -> dict[str, Any]:
    result = artifacts.portfolio_sensitivity_summary.get(
        "overall_lowest_cost_micro_fill_at_least_95"
    )
    if not isinstance(result, dict):
        raise DocumentationMetricsError(
            "Portfolio sensitivity summary missing selected row"
        )
    return result


def _service_target(artifacts: DocumentationMetricArtifacts) -> float:
    result = _selected_policy_result(artifacts)
    if "target_service_level" in result:
        return _required_float(result, "target_service_level")
    target = artifacts.inventory_metrics.get("service_target_level")
    if isinstance(target, int | float):
        return float(target)
    return 0.95


def _micro_service_target_met(artifacts: DocumentationMetricArtifacts) -> bool:
    explicit = artifacts.inventory_metrics.get("service_target_met_by_micro_fill_rate")
    if isinstance(explicit, bool):
        return explicit
    return _required_float(
        _selected_policy_result(artifacts), "micro_fill_rate"
    ) >= _service_target(artifacts)


def _selected_model(artifacts: DocumentationMetricArtifacts, key: str) -> str:
    models = artifacts.manifest.get("selected_model_and_benchmarks")
    if not isinstance(models, dict):
        raise DocumentationMetricsError(
            "Manifest missing selected_model_and_benchmarks"
        )
    value = models.get(key)
    if not isinstance(value, str):
        raise DocumentationMetricsError(f"Manifest missing selected model key: {key}")
    return value


def _optimization_source_policy(artifacts: DocumentationMetricArtifacts) -> str:
    value = artifacts.optimization_comparison.get("optimization_source_policy")
    if not isinstance(value, str):
        records = _optimization_records(artifacts)
        value = str(records[0]["source_policy"])
    return value


def _optimization_source_model(artifacts: DocumentationMetricArtifacts) -> str:
    value = artifacts.optimization_comparison.get("optimization_source_forecast_model")
    if not isinstance(value, str):
        records = _optimization_records(artifacts)
        value = str(records[0]["source_forecast_model"])
    return value


def _scenario_list(artifacts: DocumentationMetricArtifacts) -> str:
    scenarios = artifacts.optimization_comparison.get("constraint_scenarios")
    if isinstance(scenarios, list) and all(isinstance(item, str) for item in scenarios):
        values = scenarios
    else:
        values = [
            str(record["constraint_scenario"])
            for record in _optimization_records(artifacts)
        ]
    return ", ".join(_code(value) for value in values)


def _solver_status_summary(artifacts: DocumentationMetricArtifacts) -> str:
    counts = artifacts.optimization_comparison.get("solver_status_counts")
    if not isinstance(counts, dict) or not counts:
        counts = artifacts.summary.get("solver_status_counts")
    if not isinstance(counts, dict) or not counts:
        raise DocumentationMetricsError("Solver status counts are missing")
    summary = ", ".join(
        f"`{status} = {int(count)}`" for status, count in sorted(counts.items())
    )
    return f"Solver status summary: {summary}."


def _required_text(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or value == "":
        raise DocumentationMetricsError(f"Missing text field: {key}")
    return value


def _required_int(payload: dict[str, Any], key: str) -> int:
    value = payload.get(key)
    if not isinstance(value, int):
        raise DocumentationMetricsError(f"Missing integer field: {key}")
    return value


def _required_float(payload: dict[str, Any], key: str) -> float:
    value = payload.get(key)
    if not isinstance(value, int | float) or _is_missing_number(value):
        raise DocumentationMetricsError(f"Missing numeric field: {key}")
    return float(value)


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...]) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise DocumentationMetricsError(
            "Missing required metric columns: " + ", ".join(missing)
        )


def _read_json_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise DocumentationMetricsError(f"JSON payload must be an object: {path}")
    return cast(dict[str, Any], payload)


def _resolve_root(root: Path | None) -> Path:
    return (root or project_root()).resolve()


def _markdown_separator(alignment: str) -> str:
    if alignment == "left":
        return "---"
    if alignment == "right":
        return "---:"
    if alignment == "center":
        return ":---:"
    raise DocumentationMetricsError(f"Unsupported Markdown alignment: {alignment}")


def _heading(level: int) -> str:
    if level < 1:
        raise DocumentationMetricsError("Heading level must be positive")
    return "#" * level


def _code(value: object) -> str:
    return f"`{value}`"


def _format_percent(value: object, *, decimals: int = 2) -> str:
    number = _as_float(value)
    return f"{number:.{decimals}%}"


def _format_percentage_point_change(value: object) -> str:
    number = _as_float(value) * 100
    return f"{number:+.2f} pp"


def _format_decimal(value: object) -> str:
    return f"{_as_float(value):.6f}"


def _format_cost(value: object) -> str:
    return f"{_as_float(value):,.2f}"


def _format_units(value: object) -> str:
    return f"{_as_float(value):,.0f}"


def _format_level(value: float) -> str:
    if value == 0.8:
        return "0.80"
    return f"{value:.2f}"


def _as_float(value: object) -> float:
    if not isinstance(value, int | float) or _is_missing_number(value):
        raise DocumentationMetricsError(f"Expected finite numeric value, got {value!r}")
    return float(value)


def _is_missing_number(value: int | float) -> bool:
    return isinstance(value, float) and (math.isnan(value) or math.isinf(value))
