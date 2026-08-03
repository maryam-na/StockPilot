"""Summaries over precomputed inventory policy-sensitivity artifacts."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pandas as pd

SERVICE_TARGETS: tuple[float, ...] = (0.90, 0.95, 0.97)
MATERIAL_FILL_RATE_DIFFERENCE = 0.02
SENSITIVITY_SUMMARY_FILENAME = "m5_portfolio_sensitivity_summary.json"

REQUIRED_SENSITIVITY_COLUMNS: tuple[str, ...] = (
    "forecast_model",
    "interval_level",
    "service_multiplier",
    "macro_fill_rate",
    "micro_fill_rate",
    "total_lost_units",
    "total_operating_cost",
    "total_purchase_value",
    "common_random_numbers",
    "conformal_coverage_claim",
    "final_holdout_used",
)


class SensitivitySummaryError(ValueError):
    """Raised when a sensitivity summary cannot be built safely."""


def build_sensitivity_summary(
    sensitivity: pd.DataFrame,
    *,
    source_artifact_path: str,
    expected_combination_count: int | None = 50,
    target_thresholds: tuple[float, ...] = SERVICE_TARGETS,
    material_difference_threshold: float = MATERIAL_FILL_RATE_DIFFERENCE,
) -> dict[str, Any]:
    """Build a concise summary from existing policy-sensitivity rows."""
    prepared = _prepare_sensitivity_frame(
        sensitivity,
        expected_combination_count=expected_combination_count,
    )
    lowest_cost_by_target = lowest_cost_by_model_and_target(
        prepared,
        target_thresholds=target_thresholds,
    )
    marginal_costs = marginal_cost_per_fill_rate_point(prepared)
    pareto = multiobjective_pareto(prepared)
    overall_95 = overall_lowest_cost_at_target(prepared, target=0.95)
    macro_micro = macro_micro_fill_rate_flags(
        prepared,
        material_difference_threshold=material_difference_threshold,
    )

    payload: dict[str, Any] = {
        "generated_timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "analysis_scope": (
            "Precomputed policy-sensitivity analysis for the M5 portfolio "
            "validation periods."
        ),
        "source_artifact_path": source_artifact_path,
        "combination_count": int(len(prepared)),
        "forecast_models": sorted(prepared["forecast_model"].astype(str).unique()),
        "interval_levels": sorted(
            float(level) for level in prepared["interval_level"].unique()
        ),
        "service_multipliers": sorted(
            float(multiplier) for multiplier in prepared["service_multiplier"].unique()
        ),
        "target_thresholds": [float(target) for target in target_thresholds],
        "lowest_total_operating_cost_by_model_and_target": lowest_cost_by_target,
        "overall_lowest_cost_micro_fill_at_least_95": overall_95,
        "marginal_operating_cost_per_additional_fill_rate_percentage_point": (
            marginal_costs
        ),
        "multiobjective_pareto": pareto,
        "macro_micro_fill_rate_comparison": macro_micro,
        "validations": {
            "all_common_random_numbers": bool(
                prepared["common_random_numbers"].astype(bool).all()
            ),
            "any_conformal_coverage_claim": bool(
                prepared["conformal_coverage_claim"].astype(bool).any()
            ),
            "final_holdout_used": bool(
                prepared["final_holdout_used"].astype(bool).any()
            ),
        },
        "qualifications": [
            "Logistics variables and costs are synthetic scenario values.",
            "Results use the M5 portfolio validation periods.",
            (
                "Interpolated service multipliers do not have a conformal coverage "
                "guarantee."
            ),
            "The final holdout was not used.",
        ],
    }
    return cast(dict[str, Any], _json_safe(payload))


def write_sensitivity_summary(
    *,
    sensitivity_artifact_path: Path,
    output_path: Path,
    expected_combination_count: int | None = 50,
) -> dict[str, Any]:
    """Load an existing sensitivity artifact and write its JSON summary."""
    if not sensitivity_artifact_path.exists():
        raise FileNotFoundError(
            f"Missing sensitivity artifact: {sensitivity_artifact_path}"
        )
    sensitivity = pd.read_parquet(sensitivity_artifact_path)
    summary = build_sensitivity_summary(
        sensitivity,
        source_artifact_path=str(sensitivity_artifact_path),
        expected_combination_count=expected_combination_count,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def lowest_cost_by_model_and_target(
    sensitivity: pd.DataFrame,
    *,
    target_thresholds: tuple[float, ...] = SERVICE_TARGETS,
) -> list[dict[str, Any]]:
    """Return each model's lowest-cost combination at each service threshold."""
    records: list[dict[str, Any]] = []
    for forecast_model, model_group in sensitivity.groupby("forecast_model", sort=True):
        for target in target_thresholds:
            eligible = model_group.loc[model_group["micro_fill_rate"] >= target]
            record = {
                "forecast_model": str(forecast_model),
                "target_micro_fill_rate": float(target),
                "feasible": not eligible.empty,
            }
            if eligible.empty:
                record.update(
                    {
                        "interval_level": None,
                        "service_multiplier": None,
                        "micro_fill_rate": None,
                        "macro_fill_rate": None,
                        "total_operating_cost": None,
                        "total_lost_units": None,
                        "total_purchase_value": None,
                    }
                )
            else:
                best = _lowest_cost_row(eligible)
                record.update(_combination_record(best))
            records.append(record)
    return records


def marginal_cost_per_fill_rate_point(
    sensitivity: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Calculate marginal operating cost per added micro-fill percentage point."""
    records: list[dict[str, Any]] = []
    group_columns = ["forecast_model", "interval_level"]
    for group_key, group in sensitivity.groupby(group_columns, sort=True):
        forecast_model, interval_level = _group_key_values(group_key, 2)
        ordered = group.sort_values("service_multiplier").reset_index(drop=True)
        for index in range(1, len(ordered)):
            prior = ordered.iloc[index - 1]
            current = ordered.iloc[index]
            delta_fill = float(current["micro_fill_rate"]) - float(
                prior["micro_fill_rate"]
            )
            delta_cost = float(current["total_operating_cost"]) - float(
                prior["total_operating_cost"]
            )
            fill_percentage_points = delta_fill * 100.0
            if fill_percentage_points > 0:
                marginal_cost = delta_cost / fill_percentage_points
                note = "defined"
            else:
                marginal_cost = None
                note = "undefined_no_positive_fill_rate_gain"
            records.append(
                {
                    "forecast_model": str(forecast_model),
                    "interval_level": _as_float(interval_level),
                    "from_service_multiplier": float(prior["service_multiplier"]),
                    "to_service_multiplier": float(current["service_multiplier"]),
                    "from_micro_fill_rate": float(prior["micro_fill_rate"]),
                    "to_micro_fill_rate": float(current["micro_fill_rate"]),
                    "delta_micro_fill_rate": delta_fill,
                    "delta_fill_rate_percentage_points": fill_percentage_points,
                    "delta_total_operating_cost": delta_cost,
                    "marginal_operating_cost_per_fill_rate_percentage_point": (
                        marginal_cost
                    ),
                    "note": note,
                }
            )
    return records


def multiobjective_pareto(sensitivity: pd.DataFrame) -> dict[str, Any]:
    """Classify combinations with four-objective Pareto dominance."""
    status_records: list[dict[str, Any]] = []
    candidates = sensitivity.sort_values(
        [
            "total_operating_cost",
            "total_lost_units",
            "total_purchase_value",
            "forecast_model",
            "interval_level",
            "service_multiplier",
        ],
        ascending=[True, True, True, True, True, True],
    )
    for _, row in candidates.iterrows():
        dominator = _pareto_dominator(row, candidates)
        record = _combination_record(row)
        record.update(
            {
                "is_pareto_efficient": dominator is None,
                "dominated_by": None
                if dominator is None
                else _combination_identity(dominator),
            }
        )
        status_records.append(record)
    efficient = [
        record for record in status_records if bool(record["is_pareto_efficient"])
    ]
    dominated = [
        record for record in status_records if not bool(record["is_pareto_efficient"])
    ]
    return {
        "objectives": {
            "micro_fill_rate": "maximize",
            "total_operating_cost": "minimize",
            "total_lost_units": "minimize",
            "total_purchase_value": "minimize",
        },
        "efficient_count": len(efficient),
        "dominated_count": len(dominated),
        "efficient_combinations": efficient,
        "dominated_combinations": dominated,
        "all_combinations": status_records,
    }


def overall_lowest_cost_at_target(
    sensitivity: pd.DataFrame,
    *,
    target: float,
) -> dict[str, Any]:
    """Return the overall lowest-cost combination meeting the target."""
    eligible = sensitivity.loc[sensitivity["micro_fill_rate"] >= target]
    if eligible.empty:
        return {"target_micro_fill_rate": float(target), "feasible": False}
    record = {
        "target_micro_fill_rate": float(target),
        "feasible": True,
    }
    record.update(_combination_record(_lowest_cost_row(eligible)))
    return record


def macro_micro_fill_rate_flags(
    sensitivity: pd.DataFrame,
    *,
    material_difference_threshold: float = MATERIAL_FILL_RATE_DIFFERENCE,
) -> dict[str, Any]:
    """Flag combinations whose macro and micro fill rates materially differ."""
    records: list[dict[str, Any]] = []
    comparison = sensitivity.copy()
    comparison["macro_minus_micro_fill_rate"] = (
        comparison["macro_fill_rate"] - comparison["micro_fill_rate"]
    )
    comparison["absolute_difference"] = comparison["macro_minus_micro_fill_rate"].abs()
    comparison["difference_percentage_points"] = (
        comparison["macro_minus_micro_fill_rate"] * 100.0
    )
    comparison["material_difference"] = (
        comparison["absolute_difference"] >= material_difference_threshold
    )
    for _, row in comparison.sort_values(
        ["absolute_difference", "forecast_model", "interval_level"],
        ascending=[False, True, True],
    ).iterrows():
        if not bool(row["material_difference"]):
            continue
        record = _combination_record(row)
        record.update(
            {
                "macro_minus_micro_fill_rate": float(
                    row["macro_minus_micro_fill_rate"]
                ),
                "difference_percentage_points": float(
                    row["difference_percentage_points"]
                ),
            }
        )
        records.append(record)
    return {
        "material_difference_threshold": float(material_difference_threshold),
        "material_difference_threshold_percentage_points": (
            material_difference_threshold * 100.0
        ),
        "material_difference_count": len(records),
        "max_absolute_difference_percentage_points": (
            float(comparison["absolute_difference"].max() * 100.0)
            if not comparison.empty
            else None
        ),
        "flagged_combinations": records,
    }


def _prepare_sensitivity_frame(
    sensitivity: pd.DataFrame,
    *,
    expected_combination_count: int | None,
) -> pd.DataFrame:
    missing = sorted(set(REQUIRED_SENSITIVITY_COLUMNS) - set(sensitivity.columns))
    if missing:
        raise SensitivitySummaryError(
            f"sensitivity artifact missing columns: {missing}"
        )
    prepared = sensitivity.copy()
    numeric_columns = [
        "interval_level",
        "service_multiplier",
        "macro_fill_rate",
        "micro_fill_rate",
        "total_lost_units",
        "total_operating_cost",
        "total_purchase_value",
    ]
    for column in numeric_columns:
        prepared[column] = pd.to_numeric(prepared[column], errors="raise")
    if expected_combination_count is not None and len(prepared) != int(
        expected_combination_count
    ):
        raise SensitivitySummaryError(
            "unexpected sensitivity combination count: "
            f"expected={expected_combination_count}, actual={len(prepared)}"
        )
    if prepared["final_holdout_used"].astype(bool).any():
        raise SensitivitySummaryError("sensitivity artifact indicates holdout use")
    return prepared.sort_values(
        ["forecast_model", "interval_level", "service_multiplier"],
        ignore_index=True,
    )


def _lowest_cost_row(frame: pd.DataFrame) -> pd.Series:
    ordered = frame.sort_values(
        [
            "total_operating_cost",
            "total_lost_units",
            "total_purchase_value",
            "micro_fill_rate",
            "forecast_model",
            "interval_level",
            "service_multiplier",
        ],
        ascending=[True, True, True, False, True, True, True],
    )
    return ordered.iloc[0]


def _pareto_dominator(
    candidate: pd.Series, candidates: pd.DataFrame
) -> pd.Series | None:
    for _, other in candidates.iterrows():
        if _same_combination(candidate, other):
            continue
        fill_ok = _greater_or_close(
            other["micro_fill_rate"], candidate["micro_fill_rate"]
        )
        cost_ok = _less_or_close(
            other["total_operating_cost"],
            candidate["total_operating_cost"],
        )
        lost_ok = _less_or_close(
            other["total_lost_units"], candidate["total_lost_units"]
        )
        purchase_ok = _less_or_close(
            other["total_purchase_value"],
            candidate["total_purchase_value"],
        )
        strict = (
            _strictly_greater(other["micro_fill_rate"], candidate["micro_fill_rate"])
            or _strictly_less(
                other["total_operating_cost"],
                candidate["total_operating_cost"],
            )
            or _strictly_less(other["total_lost_units"], candidate["total_lost_units"])
            or _strictly_less(
                other["total_purchase_value"],
                candidate["total_purchase_value"],
            )
        )
        if fill_ok and cost_ok and lost_ok and purchase_ok and strict:
            return other
    return None


def _combination_identity(row: pd.Series) -> dict[str, Any]:
    return {
        "forecast_model": str(row["forecast_model"]),
        "interval_level": float(row["interval_level"]),
        "service_multiplier": float(row["service_multiplier"]),
    }


def _combination_record(row: pd.Series) -> dict[str, Any]:
    record = _combination_identity(row)
    record.update(
        {
            "micro_fill_rate": float(row["micro_fill_rate"]),
            "macro_fill_rate": float(row["macro_fill_rate"]),
            "total_operating_cost": float(row["total_operating_cost"]),
            "total_lost_units": float(row["total_lost_units"]),
            "total_purchase_value": float(row["total_purchase_value"]),
        }
    )
    return record


def _same_combination(candidate: pd.Series, other: pd.Series) -> bool:
    return (
        str(candidate["forecast_model"]) == str(other["forecast_model"])
        and math.isclose(
            float(candidate["interval_level"]),
            float(other["interval_level"]),
        )
        and math.isclose(
            float(candidate["service_multiplier"]),
            float(other["service_multiplier"]),
        )
    )


def _as_float(value: object) -> float:
    return float(cast(Any, value))


def _less_or_close(left: Any, right: Any) -> bool:
    return float(left) < float(right) or math.isclose(float(left), float(right))


def _greater_or_close(left: Any, right: Any) -> bool:
    return float(left) > float(right) or math.isclose(float(left), float(right))


def _strictly_less(left: Any, right: Any) -> bool:
    return float(left) < float(right) and not math.isclose(float(left), float(right))


def _strictly_greater(left: Any, right: Any) -> bool:
    return float(left) > float(right) and not math.isclose(float(left), float(right))


def _group_key_values(group_key: object, expected_count: int) -> tuple[object, ...]:
    values = group_key if isinstance(group_key, tuple) else (group_key,)
    if len(values) != expected_count:
        raise SensitivitySummaryError(
            f"unexpected grouping key length {len(values)}; expected {expected_count}"
        )
    return values


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return cast(Any, value).item()
    return value
