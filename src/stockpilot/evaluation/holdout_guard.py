"""Reusable safeguards for final-holdout target access."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from stockpilot.config import StockPilotConfig


class FinalHoldoutAccessError(PermissionError):
    """Raised when code attempts to read protected final-holdout targets."""


class FinalHoldoutMetadataError(ValueError):
    """Raised when the final-holdout window cannot be derived from metadata."""


@dataclass(frozen=True)
class FinalHoldoutWindow:
    """Inclusive final-holdout date range."""

    start: pd.Timestamp
    end: pd.Timestamp

    def __post_init__(self) -> None:
        """Normalize and validate timestamp bounds."""
        start = pd.Timestamp(self.start).normalize()
        end = pd.Timestamp(self.end).normalize()
        if start > end:
            raise FinalHoldoutMetadataError("final-holdout start must be <= end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    def as_dict(self) -> dict[str, str]:
        """Return JSON-serializable date bounds."""
        return {
            "final_holdout_start": self.start.date().isoformat(),
            "final_holdout_end": self.end.date().isoformat(),
        }

    def overlaps(self, dates: pd.Series | pd.DatetimeIndex) -> bool:
        """Return whether any date falls inside this window."""
        date_index = pd.DatetimeIndex(pd.to_datetime(dates, errors="coerce"))
        if date_index.isna().any():
            raise FinalHoldoutMetadataError("date metadata contains invalid dates")
        return bool(((date_index >= self.start) & (date_index <= self.end)).any())


@dataclass
class FinalHoldoutAccessGuard:
    """Block protected final-holdout target reads and record access attempts."""

    window: FinalHoldoutWindow
    target_columns: tuple[str, ...] = ("y",)
    access_attempts: list[dict[str, Any]] = field(default_factory=list)

    def check_read(
        self,
        frame: pd.DataFrame,
        *,
        requested_columns: tuple[str, ...] | list[str] | set[str],
        date_column: str = "ds",
        context: str,
    ) -> None:
        """Validate that a planned read does not expose final-holdout targets."""
        columns = tuple(str(column) for column in requested_columns)
        requested_targets = sorted(set(columns).intersection(self.target_columns))
        protected_dates_present = False
        if date_column in frame.columns:
            protected_dates_present = self.window.overlaps(frame[date_column])

        if requested_targets and protected_dates_present:
            attempt = self._attempt_record(
                context=context,
                requested_columns=columns,
                status="blocked",
                reason="final_holdout_target_access",
                protected_dates_present=protected_dates_present,
            )
            self.access_attempts.append(attempt)
            raise FinalHoldoutAccessError(
                "blocked read of final-holdout target column(s) "
                f"{requested_targets} for {self.window.start.date().isoformat()} "
                f"through {self.window.end.date().isoformat()}"
            )

        if requested_targets and date_column not in frame.columns:
            attempt = self._attempt_record(
                context=context,
                requested_columns=columns,
                status="blocked",
                reason="target_access_without_date_metadata",
                protected_dates_present=None,
            )
            self.access_attempts.append(attempt)
            raise FinalHoldoutAccessError(
                "blocked target-column read because date metadata was unavailable"
            )

        self.access_attempts.append(
            self._attempt_record(
                context=context,
                requested_columns=columns,
                status="allowed",
                reason="metadata_or_non_holdout_read",
                protected_dates_present=protected_dates_present,
            )
        )

    def record_metadata_read(
        self,
        *,
        requested_columns: tuple[str, ...] | list[str] | set[str],
        context: str,
    ) -> None:
        """Record an allowed schema/date metadata read."""
        columns = tuple(str(column) for column in requested_columns)
        if set(columns).intersection(self.target_columns):
            raise FinalHoldoutAccessError(
                "record_metadata_read cannot be used for target columns"
            )
        self.access_attempts.append(
            self._attempt_record(
                context=context,
                requested_columns=columns,
                status="allowed",
                reason="metadata_read",
                protected_dates_present=None,
            )
        )

    def _attempt_record(
        self,
        *,
        context: str,
        requested_columns: tuple[str, ...],
        status: str,
        reason: str,
        protected_dates_present: bool | None,
    ) -> dict[str, Any]:
        return {
            "context": context,
            "requested_columns": list(requested_columns),
            "status": status,
            "reason": reason,
            "protected_dates_present": protected_dates_present,
            "final_holdout_start": self.window.start.date().isoformat(),
            "final_holdout_end": self.window.end.date().isoformat(),
        }


def derive_final_holdout_window(
    config: StockPilotConfig,
    metadata: pd.DataFrame | Mapping[str, Any],
) -> FinalHoldoutWindow:
    """Derive final-holdout bounds from config and prepared metadata only."""
    last_date = _extract_last_date(metadata)
    end = pd.Timestamp(last_date).normalize()
    start = end - pd.Timedelta(days=config.validation.final_holdout_days - 1)
    return FinalHoldoutWindow(start=start, end=end)


def _extract_last_date(metadata: pd.DataFrame | Mapping[str, Any]) -> pd.Timestamp:
    if isinstance(metadata, pd.DataFrame):
        if "last_date" not in metadata.columns:
            raise FinalHoldoutMetadataError("metadata frame must include last_date")
        values = pd.to_datetime(metadata["last_date"], errors="coerce")
        if values.isna().any() or values.empty:
            raise FinalHoldoutMetadataError("metadata frame has invalid last_date")
        return pd.Timestamp(values.max())

    candidate: Any = metadata.get("last_date")
    if candidate is None:
        quality = metadata.get("data_quality_metrics")
        if isinstance(quality, Mapping):
            candidate = quality.get("last_date")
    if candidate is None:
        raise FinalHoldoutMetadataError("metadata mapping must include last_date")
    value = pd.Timestamp(candidate)
    if pd.isna(value):
        raise FinalHoldoutMetadataError("metadata mapping has invalid last_date")
    return value
