from pathlib import Path

import pytest

import stockpilot.paths as stockpilot_paths


def test_project_root_resolves_to_repository() -> None:
    root = stockpilot_paths.project_root()

    assert root.name == "StockPilot"
    assert (root / "AGENTS.md").exists()


def test_raw_data_dir_resolves() -> None:
    raw_dir = stockpilot_paths.raw_data_dir()

    assert raw_dir == stockpilot_paths.project_root() / "data" / "raw"


def test_raw_paths_point_inside_project() -> None:
    root = stockpilot_paths.project_root()

    for path in stockpilot_paths.expected_raw_file_paths():
        path.relative_to(root)


def test_expected_raw_filenames_are_defined() -> None:
    assert stockpilot_paths.EXPECTED_RAW_FILENAMES == (
        "calendar.csv",
        "sell_prices.csv",
        "sales_train_evaluation.csv",
    )


def test_output_directory_creation_never_modifies_raw_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stockpilot_paths, "project_root", lambda: tmp_path)
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    for filename in stockpilot_paths.EXPECTED_RAW_FILENAMES:
        (raw_dir / filename).write_text("placeholder\n", encoding="utf-8")
    raw_paths = stockpilot_paths.expected_raw_file_paths()
    before = {
        path.name: (path.stat().st_size, path.stat().st_mtime_ns) for path in raw_paths
    }

    created_dirs = stockpilot_paths.ensure_generated_output_dirs()

    after = {
        path.name: (path.stat().st_size, path.stat().st_mtime_ns) for path in raw_paths
    }
    assert before == after
    assert stockpilot_paths.raw_data_dir() not in created_dirs
    assert tmp_path / "data" / "demo" not in created_dirs
    assert all(isinstance(path, Path) for path in created_dirs)
