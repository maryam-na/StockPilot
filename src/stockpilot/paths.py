"""Project-relative path helpers for StockPilot."""

from pathlib import Path

EXPECTED_RAW_FILENAMES: tuple[str, str, str] = (
    "calendar.csv",
    "sell_prices.csv",
    "sales_train_evaluation.csv",
)

ARTIFACT_SUBDIRECTORIES: tuple[str, ...] = (
    "forecasts",
    "evaluations",
    "inventory",
    "optimization",
)


def project_root() -> Path:
    """Return the repository root derived from this package location."""
    return Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    """Return the project data directory."""
    return project_root() / "data"


def raw_data_dir() -> Path:
    """Return the immutable raw data directory without creating it."""
    return data_dir() / "raw"


def processed_data_dir() -> Path:
    """Return the generated processed data directory."""
    return data_dir() / "processed"


def artifacts_dir() -> Path:
    """Return the generated artifacts directory."""
    return project_root() / "artifacts"


def configs_dir() -> Path:
    """Return the configuration directory."""
    return project_root() / "configs"


def expected_raw_file_paths() -> tuple[Path, ...]:
    """Return expected immutable raw file paths."""
    raw_dir = raw_data_dir()
    return tuple(raw_dir / filename for filename in EXPECTED_RAW_FILENAMES)


def generated_output_dirs() -> tuple[Path, ...]:
    """Return directories that may contain generated outputs."""
    artifact_dirs = tuple(artifacts_dir() / name for name in ARTIFACT_SUBDIRECTORIES)
    return (
        processed_data_dir(),
        artifacts_dir(),
        *artifact_dirs,
    )


def ensure_generated_output_dirs() -> tuple[Path, ...]:
    """Create generated-output directories without touching raw data."""
    directories = generated_output_dirs()
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    return directories
