"""Training-only demand segmentation for forecast evaluation."""

from __future__ import annotations

import pandas as pd

from stockpilot.data.schemas import INTERMITTENT_NONZERO_SHARE_THRESHOLD

SEGMENT_VALUES: tuple[str, ...] = ("zero", "low", "medium", "high")


class SegmentationError(ValueError):
    """Raised when demand segmentation cannot be computed."""


def classify_training_segments(
    history: pd.DataFrame,
    cutoff: pd.Timestamp,
) -> pd.DataFrame:
    """Classify series using demand observed at or before the cutoff only."""
    required = {"unique_id", "ds", "y"}
    missing = sorted(required - set(history.columns))
    if missing:
        raise SegmentationError(f"history is missing required columns: {missing}")

    training = history.copy()
    training["ds"] = pd.to_datetime(training["ds"], errors="coerce")
    training = training.loc[training["ds"] <= cutoff]
    if training.empty:
        raise SegmentationError("cannot segment an empty training panel")

    grouped = training.groupby("unique_id", sort=True)["y"]
    segments = grouped.agg(
        training_observation_count="size",
        training_total_demand="sum",
        training_nonzero_share=lambda values: float((values > 0).mean()),
    ).reset_index()
    segments["cutoff"] = pd.Timestamp(cutoff)
    segments["demand_volume_segment"] = _volume_segments(
        segments["training_total_demand"],
    )
    segments["is_intermittent"] = (segments["training_nonzero_share"] > 0) & (
        segments["training_nonzero_share"] <= INTERMITTENT_NONZERO_SHARE_THRESHOLD
    )
    return segments[
        [
            "unique_id",
            "cutoff",
            "demand_volume_segment",
            "is_intermittent",
            "training_total_demand",
            "training_nonzero_share",
            "training_observation_count",
        ]
    ]


def _volume_segments(total_demand: pd.Series) -> pd.Series:
    segments = pd.Series("zero", index=total_demand.index, dtype="object")
    positive_mask = total_demand > 0
    positive_values = total_demand.loc[positive_mask]
    if positive_values.empty:
        return segments

    unique_values = positive_values.drop_duplicates().sort_values()
    if len(unique_values) == 1:
        segments.loc[positive_mask] = "medium"
        return segments
    if len(unique_values) == 2:
        lower = unique_values.iloc[0]
        segments.loc[positive_mask & (total_demand <= lower)] = "low"
        segments.loc[positive_mask & (total_demand > lower)] = "high"
        return segments

    percentile_rank = positive_values.rank(method="average", pct=True)
    low_index = percentile_rank[percentile_rank <= (1 / 3)].index
    medium_index = percentile_rank[
        (percentile_rank > (1 / 3)) & (percentile_rank <= (2 / 3))
    ].index
    high_index = percentile_rank[percentile_rank > (2 / 3)].index
    segments.loc[low_index] = "low"
    segments.loc[medium_index] = "medium"
    segments.loc[high_index] = "high"
    return segments
