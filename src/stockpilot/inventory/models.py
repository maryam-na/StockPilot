"""Shared inventory policy/model identifiers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ForecastModelName = Literal[
    "last_value",
    "seasonal_naive_7",
    "seasonal_naive_28",
    "autoets_7",
    "lightgbm_global",
]
InventoryPolicyName = Literal[
    "historical_average",
    "point_forecast",
    "probabilistic_forecast",
]

FORECAST_MODELS: tuple[str, ...] = (
    "last_value",
    "seasonal_naive_7",
    "seasonal_naive_28",
    "autoets_7",
    "lightgbm_global",
)
HISTORICAL_BENCHMARK_MODEL = "historical_benchmark"


@dataclass(frozen=True)
class PolicyModelCombination:
    """One policy/model combination evaluated by inventory simulation."""

    policy: str
    forecast_model: str

    @property
    def label(self) -> str:
        """Return a stable display label."""
        return f"{self.policy}:{self.forecast_model}"


def policy_model_combinations() -> tuple[PolicyModelCombination, ...]:
    """Return the 11 approved inventory policy/model combinations."""
    combinations = [
        PolicyModelCombination("historical_average", HISTORICAL_BENCHMARK_MODEL)
    ]
    combinations.extend(
        PolicyModelCombination("point_forecast", model) for model in FORECAST_MODELS
    )
    combinations.extend(
        PolicyModelCombination("probabilistic_forecast", model)
        for model in FORECAST_MODELS
    )
    return tuple(combinations)
