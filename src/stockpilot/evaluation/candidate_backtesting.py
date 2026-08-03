"""Candidate model comparison backtesting and artifact writing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pandas as pd

from stockpilot import __version__
from stockpilot.config import StockPilotConfig
from stockpilot.evaluation.artifacts import output_paths_from_config
from stockpilot.evaluation.backtesting import BacktestResult, run_backtest
from stockpilot.evaluation.metrics import (
    metric_definitions,
    metrics_summary,
)
from stockpilot.forecasting.base import ForecastModel
from stockpilot.forecasting.baselines import baseline_models
from stockpilot.forecasting.diagnostics import (
    diagnostics_summary,
    forecasting_package_versions,
)
from stockpilot.forecasting.feature_contract import build_feature_contract
from stockpilot.forecasting.mlforecast_model import LightGBMGlobalModel
from stockpilot.forecasting.statistical import AutoETSModel
from stockpilot.paths import artifacts_dir, project_root


class CandidateBacktestError(ValueError):
    """Raised when candidate model artifacts would violate the evaluation contract."""


@dataclass(frozen=True)
class CandidateArtifactPaths:
    """Paths written by the candidate model comparison pipeline."""

    forecasts: Path
    metrics_parquet: Path
    metrics_json: Path
    manifest: Path
    diagnostics: Path
    feature_contract: Path
    feature_importance: Path

    def as_relative_strings(self) -> dict[str, str]:
        """Return artifact paths without absolute user-specific prefixes."""
        return {
            "forecasts": _relative_to_project(self.forecasts),
            "metrics_parquet": _relative_to_project(self.metrics_parquet),
            "metrics_json": _relative_to_project(self.metrics_json),
            "manifest": _relative_to_project(self.manifest),
            "diagnostics": _relative_to_project(self.diagnostics),
            "feature_contract": _relative_to_project(self.feature_contract),
            "feature_importance": _relative_to_project(self.feature_importance),
        }


@dataclass(frozen=True)
class CandidateBacktestResult:
    """Candidate backtest output and side artifacts."""

    backtest: BacktestResult
    artifact_paths: CandidateArtifactPaths
    feature_contract: dict[str, Any]
    feature_importance: pd.DataFrame
    package_versions: dict[str, str]
    warnings: tuple[str, ...]


def candidate_artifact_paths(
    output_filename_prefix: str,
    artifact_root: Path | None = None,
) -> CandidateArtifactPaths:
    """Return deterministic candidate artifact paths for a configured prefix."""
    root = artifacts_dir() if artifact_root is None else artifact_root
    return CandidateArtifactPaths(
        forecasts=root
        / "forecasts"
        / f"{output_filename_prefix}_candidate_backtest.parquet",
        metrics_parquet=root
        / "evaluations"
        / f"{output_filename_prefix}_candidate_metrics.parquet",
        metrics_json=root
        / "evaluations"
        / f"{output_filename_prefix}_candidate_metrics.json",
        manifest=root
        / "evaluations"
        / f"{output_filename_prefix}_candidate_manifest.json",
        diagnostics=root
        / "evaluations"
        / f"{output_filename_prefix}_model_diagnostics.json",
        feature_contract=root
        / "evaluations"
        / f"{output_filename_prefix}_feature_contract.json",
        feature_importance=root
        / "evaluations"
        / f"{output_filename_prefix}_lightgbm_feature_importance.json",
    )


def run_candidate_backtest(
    observations: pd.DataFrame,
    config: StockPilotConfig,
) -> tuple[BacktestResult, pd.DataFrame]:
    """Run all configured candidate models over the shared rolling origins."""
    models = configured_candidate_models(observations, config)
    lightgbm_model = _lightgbm_model_from(models)
    backtest = run_backtest(observations, config, models)
    _validate_candidate_backtest(backtest, config, expected_model_count=len(models))
    feature_importance = (
        _feature_importance_with_windows(lightgbm_model.feature_importance, backtest)
        if lightgbm_model is not None
        else pd.DataFrame()
    )
    return backtest, feature_importance


def configured_candidate_models(
    observations: pd.DataFrame,
    config: StockPilotConfig,
) -> tuple[ForecastModel, ...]:
    """Create the configured candidate model set used by validation pipelines."""
    models: list[ForecastModel] = list(
        baseline_models(config.forecasting.seasonal_naive_periods)
    )
    if config.forecasting.autoets_enabled:
        models.append(
            AutoETSModel(
                season_length=config.forecasting.autoets_season_length,
                nonnegative_clipping=config.forecasting.nonnegative_clipping,
                n_jobs=1,
            )
        )
    if config.forecasting.lightgbm_enabled:
        models.append(
            LightGBMGlobalModel(
                panel=observations,
                config=config.forecasting,
                random_seed=config.random_seed,
            )
        )
    return tuple(models)


def _lightgbm_model_from(
    models: tuple[ForecastModel, ...],
) -> LightGBMGlobalModel | None:
    for model in models:
        if isinstance(model, LightGBMGlobalModel):
            return model
    return None


def write_candidate_artifacts(
    result: BacktestResult,
    feature_importance: pd.DataFrame,
    config: StockPilotConfig,
    config_path: str | Path,
    artifact_root: Path | None = None,
) -> CandidateBacktestResult:
    """Write candidate forecasts, metrics, diagnostics, manifest, and contract."""
    paths = candidate_artifact_paths(
        config.dataset.output_filename_prefix,
        artifact_root=artifact_root,
    )
    for relative_path in paths.as_relative_strings().values():
        _validate_artifact_path(project_root() / relative_path)
    for artifact_path in (
        paths.forecasts,
        paths.metrics_parquet,
        paths.metrics_json,
        paths.manifest,
        paths.diagnostics,
        paths.feature_contract,
        paths.feature_importance,
    ):
        _validate_artifact_path(artifact_path)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)

    package_versions = forecasting_package_versions()
    feature_contract = build_feature_contract(config.forecasting, package_versions)
    result.forecasts.to_parquet(paths.forecasts, index=False)
    result.metrics.to_parquet(paths.metrics_parquet, index=False)
    paths.metrics_json.write_text(
        json.dumps(metrics_summary(result.metrics), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    paths.diagnostics.write_text(
        json.dumps(
            _json_records(result.model_diagnostics),
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    paths.feature_contract.write_text(
        json.dumps(feature_contract, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    feature_importance.to_json(
        paths.feature_importance,
        orient="records",
        indent=2,
    )
    manifest = build_candidate_manifest(
        result=result,
        config=config,
        config_path=config_path,
        output_paths=paths,
        package_versions=package_versions,
    )
    paths.manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    warnings = tuple(str(warning) for warning in manifest["warnings"])
    return CandidateBacktestResult(
        backtest=result,
        artifact_paths=paths,
        feature_contract=feature_contract,
        feature_importance=feature_importance,
        package_versions=package_versions,
        warnings=warnings,
    )


def build_candidate_manifest(
    result: BacktestResult,
    config: StockPilotConfig,
    config_path: str | Path,
    output_paths: CandidateArtifactPaths,
    package_versions: dict[str, str],
) -> dict[str, Any]:
    """Build a JSON-serializable manifest for candidate model backtesting."""
    prepared_paths = output_paths_from_config(config)
    prepared_manifest = _read_json_if_present(prepared_paths["manifest"])
    selected_series_count = int(result.forecasts["unique_id"].nunique())
    model_names = sorted(result.forecasts["model"].astype(str).unique().tolist())
    expected_demo_rows = (
        selected_series_count
        * len(result.windows)
        * (config.forecasting.horizon)
        * len(model_names)
    )
    return {
        "generated_timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "project_version": __version__,
        "configuration_name": Path(config_path).name,
        "source_prepared_artifact_paths": {
            key: _relative_to_project(path) for key, path in prepared_paths.items()
        },
        "source_prepared_manifest_timestamp": prepared_manifest.get(
            "generated_timestamp"
        ),
        "selected_series_count": selected_series_count,
        "validation_window_count": len(result.windows),
        "validation_cutoffs": [
            window.cutoff.date().isoformat() for window in result.windows
        ],
        "validation_windows": [window.as_dict() for window in result.windows],
        "forecast_horizon": config.forecasting.horizon,
        "rolling_step_size": config.validation.rolling_step_size,
        "final_holdout_start": result.final_holdout_start.date().isoformat(),
        "final_holdout_end": result.final_holdout_end.date().isoformat(),
        "models": model_names,
        "expected_forecast_row_count": result.expected_forecast_row_count,
        "actual_forecast_row_count": int(len(result.forecasts)),
        "expected_demo_formula_row_count": expected_demo_rows,
        "output_paths": output_paths.as_relative_strings(),
        "package_versions": package_versions,
        "random_seed": config.random_seed,
        "metric_definitions": metric_definitions(),
        "model_diagnostics_summary": diagnostics_summary(result.model_diagnostics),
        "warnings": _build_candidate_warnings(config, selected_series_count),
        "final_holdout_untouched": True,
        "future_targets_used": False,
        "actual_future_prices_used_as_model_inputs": False,
        "prediction_intervals_implemented": False,
        "inventory_simulation_implemented": False,
        "optimization_implemented": False,
        "synthetic_logistics_variables_used": False,
        "model_selection_statement": (
            "Candidate artifacts identify lowest validation metrics only; no "
            "production model is automatically selected."
        ),
        "price_feature_statement": (
            "LightGBM receives carried-forward forecast_sell_price values based "
            "only on prices observed at or before each cutoff. Validation-period "
            "sell_price is retained only for revenue-weighted evaluation."
        ),
    }


def _validate_candidate_backtest(
    result: BacktestResult,
    config: StockPilotConfig,
    expected_model_count: int,
) -> None:
    forecasts = result.forecasts
    expected_models = expected_model_count
    actual_models = int(forecasts["model"].nunique())
    if actual_models != expected_models:
        raise CandidateBacktestError(
            f"expected {expected_models} models, found {actual_models}"
        )
    if len(forecasts) != result.expected_forecast_row_count:
        raise CandidateBacktestError("candidate forecast row count mismatch")
    if (forecasts["ds"] >= result.final_holdout_start).any():
        raise CandidateBacktestError("candidate forecasts include final holdout dates")
    if forecasts["prediction"].isna().any():
        raise CandidateBacktestError("candidate forecasts contain missing predictions")
    if (pd.to_numeric(forecasts["prediction"], errors="coerce") < 0).any():
        raise CandidateBacktestError("candidate forecasts contain negative predictions")
    _validate_identical_validation_rows(forecasts)
    if (
        config.dataset.output_filename_prefix == "m5_demo"
        and result.expected_forecast_row_count != 5600
    ):
        raise CandidateBacktestError(
            "m5_demo candidate comparison must contain exactly 5,600 forecast rows"
        )


def _validate_identical_validation_rows(forecasts: pd.DataFrame) -> None:
    key_columns = ["unique_id", "ds", "cutoff", "validation_window", "horizon_step"]
    base: set[tuple[object, ...]] | None = None
    for _, group in forecasts.groupby("model", sort=True):
        keys = set(group[key_columns].itertuples(index=False, name=None))
        if base is None:
            base = keys
        elif keys != base:
            raise CandidateBacktestError(
                "candidate models do not use identical validation rows"
            )


def _feature_importance_with_windows(
    feature_importance: pd.DataFrame,
    result: BacktestResult,
) -> pd.DataFrame:
    if feature_importance.empty:
        return feature_importance
    cutoff_to_window = {
        window.cutoff.date().isoformat(): window.validation_window
        for window in result.windows
    }
    importance = feature_importance.copy()
    importance["validation_window"] = importance["cutoff"].map(cutoff_to_window)
    return importance.sort_values(
        ["validation_window", "feature"],
        ignore_index=True,
    )


def _build_candidate_warnings(
    config: StockPilotConfig,
    selected_series_count: int,
) -> list[str]:
    warnings = [
        (
            "Final holdout observations were excluded from candidate validation "
            "forecasts and metrics."
        ),
        (
            "Candidate comparison metrics are historical validation results, not "
            "final-holdout results."
        ),
        (
            "No prediction intervals, inventory simulation, replenishment logic, "
            "or optimization logic was run."
        ),
        "No synthetic logistics variables were used.",
        (
            "Feature importance is predictive model diagnostics only and is not "
            "causal evidence."
        ),
    ]
    if (
        config.dataset.output_filename_prefix == "m5_demo"
        or selected_series_count <= 20
    ):
        warnings.append(
            "Results are based on a 20-series demonstration subset and are not "
            "portfolio-wide performance claims."
        )
    return warnings


def _read_json_if_present(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def _json_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        _json_safe_record(record)
        for record in frame.sort_values(["model", "validation_window"]).to_dict(
            orient="records"
        )
    ]


def _json_safe_record(record: dict[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in record.items():
        if isinstance(value, pd.Timestamp):
            safe[key] = value.date().isoformat()
        elif isinstance(value, list):
            safe[key] = value
        elif pd.isna(value):
            safe[key] = None
        else:
            safe[key] = value
    return safe


def _validate_artifact_path(path: Path) -> None:
    parts = path.resolve().parts
    if any(
        parts[index : index + 2] in (("data", "raw"), ("data", "processed"))
        for index in range(max(len(parts) - 1, 0))
    ):
        raise CandidateBacktestError(
            f"candidate artifacts must not be written under data: {path}"
        )


def _relative_to_project(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(project_root().resolve()))
    except ValueError:
        return path.name
