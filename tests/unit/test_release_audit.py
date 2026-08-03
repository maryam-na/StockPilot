import hashlib
import json
from pathlib import Path

import pandas as pd

from stockpilot.release_audit import (
    ArtifactContract,
    build_release_manifest,
    file_metadata,
    is_project_relative_path,
    validate_artifact_contracts,
    validate_manifest_output_paths,
    validate_validation_artifact_hashes,
    write_release_manifest,
)


def test_project_relative_path_validation_rejects_absolute_and_escape(
    tmp_path: Path,
) -> None:
    assert is_project_relative_path("artifacts/result.json", root=tmp_path)
    assert not is_project_relative_path(str(tmp_path / "result.json"), root=tmp_path)
    assert not is_project_relative_path("../outside.json", root=tmp_path)


def test_file_metadata_records_size_and_checksum(tmp_path: Path) -> None:
    path = tmp_path / "artifacts" / "result.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"ok": true}\n', encoding="utf-8")

    metadata = file_metadata("artifacts/result.json", root=tmp_path)

    assert metadata["exists"] is True
    assert metadata["byte_size"] == path.stat().st_size
    assert metadata["sha256"] == _sha256(path)
    assert metadata["path_is_project_relative"] is True


def test_artifact_contract_validation_checks_json_keys_and_parquet_columns(
    tmp_path: Path,
) -> None:
    json_path = tmp_path / "artifact.json"
    json_path.write_text('{"present": true}\n', encoding="utf-8")
    parquet_path = tmp_path / "artifact.parquet"
    pd.DataFrame({"present": [1]}).to_parquet(parquet_path, index=False)

    validations = validate_artifact_contracts(
        (
            ArtifactContract("artifact.json", "json", required_keys=("missing",)),
            ArtifactContract(
                "artifact.parquet",
                "parquet",
                required_columns=("missing",),
            ),
        ),
        root=tmp_path,
    )

    assert validations[0]["valid"] is False
    assert validations[0]["errors"] == ["missing key: missing"]
    assert validations[1]["valid"] is False
    assert validations[1]["errors"] == ["missing column: missing"]


def test_manifest_output_path_validation_rejects_absolute_paths(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "data" / "processed" / "m5_demo_manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        json.dumps({"output_paths": {"observations": str(tmp_path / "obs.parquet")}}),
        encoding="utf-8",
    )

    result = validate_manifest_output_paths(root=tmp_path)

    assert result["all_valid"] is False
    assert "not project-relative" in result["items"][0]["errors"][0]


def test_validation_artifact_hashes_detect_changes(tmp_path: Path) -> None:
    artifact = tmp_path / "artifacts" / "evaluations" / "metric.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("before\n", encoding="utf-8")
    hash_path = (
        tmp_path
        / "artifacts"
        / "final_evaluation"
        / "m5_final_validation_artifact_hashes.json"
    )
    hash_path.parent.mkdir(parents=True)
    hash_path.write_text(
        json.dumps(
            {
                "artifact_count": 1,
                "artifacts": [
                    {
                        "relative_path": "artifacts/evaluations/metric.json",
                        "file_size_bytes": artifact.stat().st_size,
                        "sha256": _sha256(artifact),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    assert validate_validation_artifact_hashes(root=tmp_path)["all_hashes_verified"]

    artifact.write_text("after\n", encoding="utf-8")

    result = validate_validation_artifact_hashes(root=tmp_path)
    assert result["all_hashes_verified"] is False
    assert result["mismatches"]


def test_build_and_write_release_manifest_from_fixture(tmp_path: Path) -> None:
    _write_release_fixture(tmp_path)
    output = tmp_path / "artifacts" / "release" / "m5_release_manifest.json"

    manifest = build_release_manifest(
        root=tmp_path,
        output_path=output,
        documentation_paths=("README.md",),
        documentation_metric_paths=(),
        artifact_contracts=(
            ArtifactContract(
                "artifacts/final_evaluation/unit_result.json",
                "json",
                required_keys=("ok",),
            ),
        ),
        streamlit_page_paths=("src/stockpilot/ui/pages/overview.py",),
    )

    assert manifest["release_audit_validations"]["all_valid"] is True
    assert manifest["release_audit_confirmations"][
        "no_final_evaluation_rerun_during_release_audit"
    ]

    written = write_release_manifest(
        root=tmp_path,
        output_path=output,
        documentation_paths=("README.md",),
        documentation_metric_paths=(),
        artifact_contracts=(
            ArtifactContract(
                "artifacts/final_evaluation/unit_result.json",
                "json",
                required_keys=("ok",),
            ),
        ),
        streamlit_page_paths=("src/stockpilot/ui/pages/overview.py",),
    )
    assert output.exists()
    assert written["release_audit_validations"]["all_valid"] is True


def _write_release_fixture(root: Path) -> None:
    (root / "README.md").write_text("# Fixture\n", encoding="utf-8")
    page = root / "src" / "stockpilot" / "ui" / "pages" / "overview.py"
    page.parent.mkdir(parents=True)
    page.write_text("# page\n", encoding="utf-8")
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "final_evaluation.yaml").write_text(
        "name: fixture\n",
        encoding="utf-8",
    )
    for relative_path in (
        "data/raw/calendar.csv",
        "data/raw/sell_prices.csv",
        "data/raw/sales_train_evaluation.csv",
    ):
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("raw\n", encoding="utf-8")
    final_dir = root / "artifacts" / "final_evaluation"
    final_dir.mkdir(parents=True)
    (final_dir / "m5_final_evaluation_manifest.json").write_text(
        json.dumps(
            {
                "configuration_sha256": "abc",
                "locked_series_checksum_sha256": "series",
                "output_paths": {},
                "raw_input_integrity": {},
                "selected_model_and_benchmarks": {},
            }
        ),
        encoding="utf-8",
    )
    (final_dir / "m5_final_run_state.json").write_text(
        json.dumps({"run_id": "unit", "state": "evaluation_complete"}),
        encoding="utf-8",
    )
    result = final_dir / "unit_result.json"
    result.write_text(json.dumps({"ok": True}), encoding="utf-8")
    (final_dir / "m5_final_validation_artifact_hashes.json").write_text(
        json.dumps(
            {
                "artifact_count": 1,
                "artifacts": [
                    {
                        "relative_path": "artifacts/final_evaluation/unit_result.json",
                        "file_size_bytes": result.stat().st_size,
                        "sha256": _sha256(result),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
