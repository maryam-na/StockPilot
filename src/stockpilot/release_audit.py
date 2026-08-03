"""Release-audit utilities for artifact-contract validation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import pandas as pd

from stockpilot.documentation_metrics import (
    DOCUMENTATION_METRIC_PATHS,
    validate_documentation_metric_blocks,
)
from stockpilot.paths import EXPECTED_RAW_FILENAMES, project_root

ManifestSection = dict[str, Any]
ArtifactKind = Literal["json", "parquet", "file"]

DOCUMENTATION_PATHS: tuple[str, ...] = (
    "README.md",
    "docs/FINAL_HOLDOUT_RESULTS.md",
    "docs/FINAL_EVALUATION_PLAN.md",
    "docs/DECISION_SCIENCE_FRAMEWORK.md",
    "docs/METHODOLOGY.md",
    "docs/PROJECT_SPEC.md",
    "docs/DATA_CONTRACT.md",
    "docs/MODEL_CARD.md",
    "docs/INVENTORY_POLICY_CARD.md",
    "docs/OPTIMIZATION_MODEL_CARD.md",
    "docs/UNCERTAINTY_METHOD.md",
    "docs/SERVICE_DESIGN.md",
    "docs/STREAMLIT_DESIGN.md",
    "docs/screenshots/SCREENSHOT_PLAN.md",
    "docs/INTERVIEW_NOTES.md",
    "docs/CV_PROJECT_ENTRY.md",
    "docs/RELEASE_CHECKLIST.md",
)

STREAMLIT_PAGE_PATHS: tuple[str, ...] = (
    "src/stockpilot/ui/pages/overview.py",
    "src/stockpilot/ui/pages/forecast_explorer.py",
    "src/stockpilot/ui/pages/model_evaluation.py",
    "src/stockpilot/ui/pages/uncertainty_evaluation.py",
    "src/stockpilot/ui/pages/inventory_simulator.py",
    "src/stockpilot/ui/pages/service_cost_tradeoff.py",
    "src/stockpilot/ui/pages/replenishment_recommendations.py",
    "src/stockpilot/ui/pages/constrained_optimization.py",
    "src/stockpilot/ui/pages/final_holdout_results.py",
    "src/stockpilot/ui/pages/data_methodology.py",
)

STREAMLIT_PAGE_TITLES: tuple[str, ...] = (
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


@dataclass(frozen=True)
class ArtifactContract:
    """Minimal artifact contract used by the release audit."""

    relative_path: str
    kind: ArtifactKind
    required_keys: tuple[str, ...] = ()
    required_columns: tuple[str, ...] = ()


REQUIRED_ARTIFACT_CONTRACTS: tuple[ArtifactContract, ...] = (
    ArtifactContract(
        "artifacts/final_evaluation/m5_final_results_summary.json",
        "json",
        required_keys=(
            "run_state",
            "point_metrics_overall",
            "inventory_selected_policy",
            "raw_data_modified",
        ),
    ),
    ArtifactContract(
        "artifacts/final_evaluation/m5_final_evaluation_manifest.json",
        "json",
        required_keys=(
            "configuration_sha256",
            "output_paths",
            "raw_input_integrity",
            "selected_model_and_benchmarks",
        ),
    ),
    ArtifactContract(
        "artifacts/final_evaluation/m5_final_run_state.json",
        "json",
        required_keys=("run_id", "state"),
    ),
    ArtifactContract(
        "artifacts/final_evaluation/m5_final_point_forecasts.parquet",
        "parquet",
        required_columns=(
            "unique_id",
            "ds",
            "model",
            "prediction",
            "y",
            "target_used_for_prediction",
            "future_price_used_as_model_input",
        ),
    ),
    ArtifactContract(
        "artifacts/final_evaluation/m5_final_probabilistic_forecasts.parquet",
        "parquet",
        required_columns=(
            "unique_id",
            "ds",
            "model",
            "prediction",
            "y",
            "lower_80",
            "upper_80",
            "lower_95",
            "upper_95",
            "final_holdout_used_for_interval_calibration",
        ),
    ),
    ArtifactContract(
        "artifacts/final_evaluation/m5_final_point_metrics.parquet",
        "parquet",
        required_columns=("aggregation_level", "model", "wape"),
    ),
    ArtifactContract(
        "artifacts/final_evaluation/m5_final_interval_metrics.parquet",
        "parquet",
        required_columns=(
            "aggregation_level",
            "model",
            "nominal_level",
            "empirical_coverage",
        ),
    ),
    ArtifactContract(
        "artifacts/final_evaluation/m5_final_inventory_metrics.json",
        "json",
        required_keys=("selected_policy_results", "service_target_analysis"),
    ),
    ArtifactContract(
        "artifacts/final_evaluation/m5_final_optimization_comparison.json",
        "json",
        required_keys=("scenario_source_metrics", "solver_status_counts"),
    ),
    ArtifactContract(
        "artifacts/final_evaluation/m5_final_validation_holdout_comparison.json",
        "json",
        required_keys=(
            "point_metric_changes",
            "inventory_service_level_change",
            "no_post_holdout_reselection",
        ),
    ),
    ArtifactContract(
        "artifacts/final_evaluation/m5_final_recovery_readiness.json",
        "json",
        required_keys=(
            "exact_failure_cause",
            "holdout_results_exposure",
            "scientific_settings_unchanged",
        ),
    ),
    ArtifactContract(
        "artifacts/inventory/m5_portfolio_policy_sensitivity.parquet",
        "parquet",
        required_columns=(
            "forecast_model",
            "interval_level",
            "service_multiplier",
            "micro_fill_rate",
            "total_operating_cost",
            "final_holdout_used",
        ),
    ),
    ArtifactContract(
        "artifacts/inventory/m5_portfolio_sensitivity_summary.json",
        "json",
        required_keys=(
            "combination_count",
            "multiobjective_pareto",
            "qualifications",
        ),
    ),
)


class ReleaseAuditError(RuntimeError):
    """Raised when release-audit validation fails."""


def build_release_manifest(
    *,
    root: Path | None = None,
    output_path: Path | None = None,
    documentation_paths: tuple[str, ...] = DOCUMENTATION_PATHS,
    documentation_metric_paths: tuple[str, ...] = DOCUMENTATION_METRIC_PATHS,
    artifact_contracts: tuple[ArtifactContract, ...] = REQUIRED_ARTIFACT_CONTRACTS,
    streamlit_page_paths: tuple[str, ...] = STREAMLIT_PAGE_PATHS,
) -> ManifestSection:
    """Build a release manifest from current artifact metadata."""
    root_path = (root or project_root()).resolve()
    output = _resolve_output_path(output_path, root=root_path)
    previous = _read_previous_manifest(output)

    docs = [file_metadata(path, root=root_path) for path in documentation_paths]
    artifacts = [
        file_metadata(contract.relative_path, root=root_path)
        for contract in artifact_contracts
    ]
    pages = [file_metadata(path, root=root_path) for path in streamlit_page_paths]
    artifact_validations = validate_artifact_contracts(
        artifact_contracts,
        root=root_path,
    )
    documentation_metrics = validate_documentation_metric_blocks(
        root=root_path,
        documentation_paths=documentation_metric_paths,
    )
    manifest_path_validation = validate_manifest_output_paths(root=root_path)
    validation_hashes = validate_validation_artifact_hashes(root=root_path)
    raw_integrity = raw_input_integrity(root=root_path)
    final_manifest = _read_json_object(
        root_path
        / "artifacts"
        / "final_evaluation"
        / "m5_final_evaluation_manifest.json"
    )
    run_state = _read_json_object(
        root_path / "artifacts" / "final_evaluation" / "m5_final_run_state.json"
    )

    quality = cast(
        ManifestSection,
        previous.get("quality_check_results", _default_quality_check_results()),
    )
    test_count = _extract_test_count(quality)
    manifest = {
        "project_name": "StockPilot",
        "project_version": _project_version(root=root_path),
        "release_date": previous.get("release_date", _today()),
        "generated_timestamp_utc": _timestamp(),
        "generated_by": (
            "UV_CACHE_DIR=.uv-cache uv run python -m "
            "stockpilot.pipelines.run_release_audit"
        ),
        "final_configuration_checksum_sha256": _sha256_file(
            root_path / "configs" / "final_evaluation.yaml"
        ),
        "locked_series_checksum_sha256": final_manifest.get(
            "locked_series_checksum_sha256"
        ),
        "final_evaluation_completion_state": run_state.get("state"),
        "final_evaluation_run_id": run_state.get("run_id"),
        "documentation_availability": docs,
        "required_artifact_availability": artifacts,
        "streamlit_page_availability": {
            "modules": pages,
            "page_titles": list(STREAMLIT_PAGE_TITLES),
        },
        "raw_input_integrity": raw_integrity["files"],
        "validation_artifact_hashes": {
            "artifact_count": validation_hashes.get("artifact_count"),
            "all_hashes_verified_before_final": validation_hashes.get(
                "all_hashes_verified"
            ),
            "hash_file": "artifacts/final_evaluation/"
            "m5_final_validation_artifact_hashes.json",
            "hash_file_sha256": _sha256_file(
                root_path
                / "artifacts"
                / "final_evaluation"
                / "m5_final_validation_artifact_hashes.json"
            ),
        },
        "release_audit_validations": {
            "all_valid": _all_valid(
                docs,
                artifacts,
                pages,
                artifact_validations,
                documentation_metrics,
                manifest_path_validation,
                validation_hashes,
                raw_integrity,
            ),
            "artifact_contracts": {
                "all_valid": all(bool(item["valid"]) for item in artifact_validations),
                "items": artifact_validations,
            },
            "documentation_metric_blocks": documentation_metrics,
            "manifest_output_paths": manifest_path_validation,
            "raw_input_integrity": raw_integrity,
            "validation_artifact_hashes": validation_hashes,
        },
        "release_audit_confirmations": {
            "no_final_evaluation_rerun_during_release_audit": True,
            "no_forecasting_rerun_during_release_audit": True,
            "no_interval_recalibration_during_release_audit": True,
            "no_inventory_simulation_rerun_during_release_audit": True,
            "no_sensitivity_simulation_rerun_during_release_audit": True,
            "no_optimization_rerun_during_release_audit": True,
            "raw_data_modified_by_release_audit": False,
            "release_manifest_generated_by_command": True,
        },
        "release_audit_scope": (
            "metadata, path, checksum, and lightweight schema validation only; "
            "no scientific pipeline execution"
        ),
        "quality_check_results": quality,
        "test_count": test_count,
        "known_limitations": previous.get("known_limitations", _known_limitations()),
        "recovery_history_presence": previous.get("recovery_history_presence", {}),
        "streamlit_startup_result": previous.get("streamlit_startup_result", {}),
    }
    return manifest


def write_release_manifest(
    *,
    root: Path | None = None,
    output_path: Path | None = None,
    documentation_paths: tuple[str, ...] = DOCUMENTATION_PATHS,
    documentation_metric_paths: tuple[str, ...] = DOCUMENTATION_METRIC_PATHS,
    artifact_contracts: tuple[ArtifactContract, ...] = REQUIRED_ARTIFACT_CONTRACTS,
    streamlit_page_paths: tuple[str, ...] = STREAMLIT_PAGE_PATHS,
) -> ManifestSection:
    """Validate contracts and write the release manifest."""
    root_path = (root or project_root()).resolve()
    output = _resolve_output_path(output_path, root=root_path)
    manifest = build_release_manifest(
        root=root_path,
        output_path=output,
        documentation_paths=documentation_paths,
        documentation_metric_paths=documentation_metric_paths,
        artifact_contracts=artifact_contracts,
        streamlit_page_paths=streamlit_page_paths,
    )
    if not bool(manifest["release_audit_validations"]["all_valid"]):
        raise ReleaseAuditError("release audit failed; manifest was not written")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def file_metadata(relative_path: str, *, root: Path) -> ManifestSection:
    """Return existence, size, and SHA-256 metadata for a project-relative file."""
    valid_path = is_project_relative_path(relative_path, root=root)
    path = (root / relative_path).resolve() if valid_path else Path(relative_path)
    exists = valid_path and path.exists()
    return {
        "relative_path": relative_path,
        "exists": exists,
        "byte_size": path.stat().st_size if exists else 0,
        "sha256": _sha256_file(path) if exists else None,
        "path_is_project_relative": valid_path,
    }


def is_project_relative_path(path_value: str, *, root: Path) -> bool:
    """Return whether a manifest path is relative and stays inside the project."""
    path = Path(path_value)
    if path.is_absolute():
        return False
    try:
        (root / path).resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def validate_artifact_contracts(
    contracts: tuple[ArtifactContract, ...],
    *,
    root: Path,
) -> list[ManifestSection]:
    """Validate required keys or columns for release-critical artifacts."""
    validations: list[ManifestSection] = []
    for contract in contracts:
        metadata = file_metadata(contract.relative_path, root=root)
        errors: list[str] = []
        if not metadata["path_is_project_relative"]:
            errors.append("path is not project-relative")
        if not metadata["exists"]:
            errors.append("artifact is missing")
        elif contract.kind == "json":
            errors.extend(
                _missing_json_keys(
                    root / contract.relative_path,
                    contract.required_keys,
                )
            )
        elif contract.kind == "parquet":
            errors.extend(
                _missing_parquet_columns(
                    root / contract.relative_path,
                    contract.required_columns,
                )
            )
        validations.append(
            {
                "relative_path": contract.relative_path,
                "kind": contract.kind,
                "valid": not errors,
                "errors": errors,
            }
        )
    return validations


def validate_manifest_output_paths(*, root: Path) -> ManifestSection:
    """Validate project-relative output paths stored in generated manifests."""
    manifest_paths = sorted(
        [
            *root.joinpath("data", "processed").glob("*_manifest.json"),
            *root.joinpath("artifacts", "evaluations").glob("*_manifest.json"),
            *root.joinpath("artifacts", "inventory").glob("*_manifest.json"),
            *root.joinpath("artifacts", "optimization").glob("*_manifest.json"),
            *root.joinpath("artifacts", "final_evaluation").glob("*_manifest.json"),
        ]
    )
    checked: list[ManifestSection] = []
    for manifest_path in manifest_paths:
        relative_manifest = manifest_path.relative_to(root).as_posix()
        payload = _read_json_object(manifest_path)
        output_paths = payload.get("output_paths")
        if not isinstance(output_paths, dict):
            continue
        errors: list[str] = []
        for key, value in output_paths.items():
            if not isinstance(value, str):
                errors.append(f"{key}: output path is not a string")
                continue
            if not is_project_relative_path(value, root=root):
                errors.append(f"{key}: output path is not project-relative")
                continue
            if not (root / value).exists():
                errors.append(f"{key}: output path does not exist")
        checked.append(
            {
                "relative_path": relative_manifest,
                "valid": not errors,
                "errors": errors,
            }
        )
    return {
        "all_valid": all(bool(item["valid"]) for item in checked),
        "manifest_count": len(checked),
        "items": checked,
    }


def validate_validation_artifact_hashes(*, root: Path) -> ManifestSection:
    """Recompute and verify the locked validation-artifact hash file."""
    hash_path = (
        root
        / "artifacts"
        / "final_evaluation"
        / "m5_final_validation_artifact_hashes.json"
    )
    if not hash_path.exists():
        return {
            "artifact_count": 0,
            "all_hashes_verified": False,
            "mismatches": ["hash manifest is missing"],
        }
    payload = _read_json_object(hash_path)
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, list):
        return {
            "artifact_count": 0,
            "all_hashes_verified": False,
            "mismatches": ["hash manifest artifacts must be a list"],
        }
    mismatches: list[str] = []
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            mismatches.append("artifact hash entry is not an object")
            continue
        relative_path = artifact.get("relative_path")
        expected_hash = artifact.get("sha256")
        expected_size = artifact.get("file_size_bytes")
        if not isinstance(relative_path, str):
            mismatches.append("artifact hash entry missing relative_path")
            continue
        if not is_project_relative_path(relative_path, root=root):
            mismatches.append(f"{relative_path}: path is not project-relative")
            continue
        path = root / relative_path
        if not path.exists():
            mismatches.append(f"{relative_path}: missing")
            continue
        if isinstance(expected_size, int) and path.stat().st_size != expected_size:
            mismatches.append(f"{relative_path}: byte size changed")
        if isinstance(expected_hash, str) and _sha256_file(path) != expected_hash:
            mismatches.append(f"{relative_path}: sha256 changed")
    return {
        "artifact_count": len(artifacts),
        "all_hashes_verified": not mismatches,
        "mismatches": mismatches,
    }


def raw_input_integrity(*, root: Path) -> ManifestSection:
    """Record raw input metadata without modifying raw files."""
    labels = ("calendar", "prices", "sales")
    files: ManifestSection = {}
    missing: list[str] = []
    for label, filename in zip(labels, EXPECTED_RAW_FILENAMES, strict=True):
        relative_path = f"data/raw/{filename}"
        metadata = file_metadata(relative_path, root=root)
        files[label] = {
            "relative_path": relative_path,
            "byte_size": metadata["byte_size"],
            "sha256": metadata["sha256"],
            "verified": bool(metadata["exists"]),
        }
        if not metadata["exists"]:
            missing.append(relative_path)
    return {
        "all_raw_files_present": not missing,
        "raw_files_modified_by_audit": False,
        "missing": missing,
        "files": files,
    }


def _all_valid(*sections: object) -> bool:
    for section in sections:
        if isinstance(section, list):
            if not all(
                bool(item.get("exists", item.get("valid", False))) for item in section
            ):
                return False
        elif isinstance(section, dict):
            if "all_valid" in section and not bool(section["all_valid"]):
                return False
            if "all_hashes_verified" in section and not bool(
                section["all_hashes_verified"]
            ):
                return False
            if "all_raw_files_present" in section and not bool(
                section["all_raw_files_present"]
            ):
                return False
    return True


def _missing_json_keys(path: Path, required_keys: tuple[str, ...]) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return ["JSON payload is not an object"]
    return [f"missing key: {key}" for key in required_keys if key not in payload]


def _missing_parquet_columns(
    path: Path, required_columns: tuple[str, ...]
) -> list[str]:
    frame = pd.read_parquet(path)
    missing = sorted(set(required_columns) - set(frame.columns))
    return [f"missing column: {column}" for column in missing]


def _read_previous_manifest(path: Path) -> ManifestSection:
    if not path.exists():
        return {}
    return _read_json_object(path)


def _resolve_output_path(output_path: Path | None, *, root: Path) -> Path:
    if output_path is None:
        return root / "artifacts" / "release" / "m5_release_manifest.json"
    if output_path.is_absolute():
        return output_path
    return root / output_path


def _read_json_object(path: Path) -> ManifestSection:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ReleaseAuditError(f"JSON payload must be an object: {path}")
    return cast(ManifestSection, payload)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _timestamp() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _today() -> str:
    return datetime.now(UTC).date().isoformat()


def _project_version(*, root: Path) -> str:
    init_file = root / "src" / "stockpilot" / "__init__.py"
    if not init_file.exists():
        return "unknown"
    for line in init_file.read_text(encoding="utf-8").splitlines():
        if line.startswith("__version__"):
            return line.split("=", maxsplit=1)[1].strip().strip('"')
    return "unknown"


def _extract_test_count(quality: ManifestSection) -> int | None:
    pytest_result = quality.get("pytest")
    if isinstance(pytest_result, dict):
        count = pytest_result.get("test_count")
        if isinstance(count, int):
            return count
    return None


def _default_quality_check_results() -> ManifestSection:
    return {
        "ruff_check": {"status": "not_recorded"},
        "mypy": {"status": "not_recorded"},
        "pytest": {"status": "not_recorded"},
    }


def _known_limitations() -> list[str]:
    return [
        "Inventory, logistics, costs, budgets, capacities, and constraints are "
        "synthetic.",
        "The selected service multiplier has no conformal coverage guarantee.",
        "The final holdout covers one locked temporal period and is not a tuning set.",
        "No production deployment or measured business savings are claimed.",
    ]
