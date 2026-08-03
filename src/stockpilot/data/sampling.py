"""Complete-series sampling for M5 data preparation."""

import hashlib
from typing import Any, cast

import pandas as pd

from stockpilot.config import DatasetConfig
from stockpilot.data.schemas import SamplingError
from stockpilot.data.validation import validate_sales_identifiers

STRATIFICATION_COLUMNS: tuple[str, ...] = ("store_id", "cat_id", "dept_id")


def create_unique_id(data: pd.DataFrame) -> pd.Series:
    """Create stable item-store unique IDs."""
    return data["item_id"].astype(str) + "__" + data["store_id"].astype(str)


def apply_series_filters(metadata: pd.DataFrame, config: DatasetConfig) -> pd.DataFrame:
    """Apply explicit store, department, and category filters."""
    filtered = metadata.copy()
    if config.store_ids is not None:
        filtered = filtered[filtered["store_id"].isin(config.store_ids)]
    if config.department_ids is not None:
        filtered = filtered[filtered["dept_id"].isin(config.department_ids)]
    if config.category_ids is not None:
        filtered = filtered[filtered["cat_id"].isin(config.category_ids)]

    if filtered.empty:
        raise SamplingError(
            "Configured filters produced zero eligible item-store series"
        )
    return filtered


def select_series(
    metadata: pd.DataFrame,
    config: DatasetConfig,
    random_seed: int,
) -> pd.DataFrame:
    """Select complete item-store series using the configured strategy."""
    validate_sales_identifiers(metadata)
    filtered = apply_series_filters(metadata, config)

    if config.sampling_strategy == "stratified":
        selected = _select_stratified_series(
            filtered,
            requested_series_count=config.max_series,
            random_seed=random_seed,
        )
    elif len(filtered) <= config.max_series:
        selected = filtered.copy()
    elif config.sampling_strategy == "first":
        selected = filtered.head(config.max_series).copy()
    elif config.sampling_strategy == "random":
        selected = filtered.sample(
            n=config.max_series,
            random_state=random_seed,
            replace=False,
        ).sort_values("source_row_number")
    else:
        raise SamplingError(
            f"Unsupported sampling strategy: {config.sampling_strategy}"
        )

    selected = selected.copy()
    selected["unique_id"] = create_unique_id(selected)
    if selected["unique_id"].duplicated().any():
        duplicates = selected.loc[
            selected["unique_id"].duplicated(),
            "unique_id",
        ].tolist()
        raise SamplingError(
            f"Selected data contains duplicate unique_id values: {duplicates}"
        )
    sampling_report = build_sampling_report(
        eligible=filtered,
        selected=selected,
        requested_series_count=config.max_series,
        sampling_strategy=config.sampling_strategy,
        config=config,
    )
    selected = selected.reset_index(drop=True)
    selected.attrs["sampling_report"] = sampling_report
    return selected


def sampling_report_from_selection(selected_series: pd.DataFrame) -> dict[str, Any]:
    """Return the sampling report attached during series selection."""
    report = selected_series.attrs.get("sampling_report")
    if isinstance(report, dict):
        return report
    return {}


def build_sampling_report(
    *,
    eligible: pd.DataFrame,
    selected: pd.DataFrame,
    requested_series_count: int,
    sampling_strategy: str,
    config: DatasetConfig,
) -> dict[str, Any]:
    """Build a serializable selected-series sampling report."""
    eligible_counts = _stratum_counts(eligible, "available_series_count")
    selected_counts = _stratum_counts(selected, "selected_series_count")
    by_stratum = eligible_counts.merge(
        selected_counts,
        on=list(STRATIFICATION_COLUMNS),
        how="left",
        validate="one_to_one",
    )
    by_stratum["selected_series_count"] = (
        by_stratum["selected_series_count"].fillna(0).astype("int64")
    )
    by_stratum = by_stratum.sort_values(
        list(STRATIFICATION_COLUMNS),
        ignore_index=True,
    )

    return {
        "sampling_strategy": sampling_strategy,
        "requested_series_count": int(requested_series_count),
        "eligible_series_count": int(len(eligible)),
        "selected_series_count": int(len(selected)),
        "produced_exact_requested_count": int(len(selected))
        == int(requested_series_count),
        "filters": {
            "store_ids": _optional_tuple_to_list(config.store_ids),
            "category_ids": _optional_tuple_to_list(config.category_ids),
            "department_ids": _optional_tuple_to_list(config.department_ids),
        },
        "sampling_unit": "complete item-store time series",
        "stratification_columns": list(STRATIFICATION_COLUMNS),
        "by_store": _group_count_report(eligible, selected, ("store_id",)),
        "by_category": _group_count_report(eligible, selected, ("cat_id",)),
        "by_department": _group_count_report(eligible, selected, ("dept_id",)),
        "by_stratum": by_stratum.to_dict(orient="records"),
    }


def _select_stratified_series(
    filtered: pd.DataFrame,
    *,
    requested_series_count: int,
    random_seed: int,
) -> pd.DataFrame:
    total_available = int(len(filtered))
    if total_available < requested_series_count:
        raise SamplingError(
            "Stratified sampling cannot satisfy requested max_series: "
            f"requested={requested_series_count}, available={total_available}"
        )

    _validate_stratification_columns(filtered)
    stratum_counts = _stratum_counts(filtered, "available_series_count")
    store_capacities = (
        stratum_counts.groupby("store_id", sort=True)["available_series_count"]
        .sum()
        .to_dict()
    )
    store_allocations = _allocate_evenly(
        store_capacities,
        requested_series_count,
        entity_label="store",
    )
    allocations: dict[tuple[str, str, str], int] = {}
    for store_id, store_requested in store_allocations.items():
        store_strata = stratum_counts.loc[stratum_counts["store_id"] == store_id]
        capacities = {
            (
                str(row["store_id"]),
                str(row["cat_id"]),
                str(row["dept_id"]),
            ): int(row["available_series_count"])
            for row in store_strata.to_dict(orient="records")
        }
        allocations.update(
            _allocate_evenly(
                capacities,
                store_requested,
                entity_label=f"stratum in {store_id}",
            )
        )

    if sum(allocations.values()) != requested_series_count:
        raise SamplingError(
            "Stratified allocation did not produce the requested sample size"
        )

    selected_frames: list[pd.DataFrame] = []
    grouped = filtered.groupby(list(STRATIFICATION_COLUMNS), sort=True)
    for stratum_key, group in grouped:
        normalized_key = tuple(
            str(value) for value in _normalize_group_key(stratum_key)
        )
        if len(normalized_key) != len(STRATIFICATION_COLUMNS):
            raise SamplingError(
                f"Unexpected stratification key length: {normalized_key}"
            )
        key = cast(tuple[str, str, str], normalized_key)
        allocation = allocations.get(key, 0)
        if allocation <= 0:
            continue
        if allocation > len(group):
            raise SamplingError(
                f"Stratified allocation for {key} exceeds available series"
            )
        selected_frames.append(
            group.sample(
                n=allocation,
                random_state=_stable_stratum_seed(random_seed, key),
                replace=False,
            )
        )
    if not selected_frames:
        raise SamplingError("Stratified sampling selected zero series")

    selected = pd.concat(selected_frames, ignore_index=True).sort_values(
        "source_row_number",
        ignore_index=True,
    )
    if len(selected) != requested_series_count:
        raise SamplingError(
            "Stratified sampling selected "
            f"{len(selected)} series instead of requested {requested_series_count}"
        )
    return selected


def _allocate_evenly(
    capacities: dict[Any, int],
    requested: int,
    *,
    entity_label: str,
) -> dict[Any, int]:
    if requested < 0:
        raise SamplingError("requested allocation must be nonnegative")
    if not capacities and requested:
        raise SamplingError(f"no eligible {entity_label} capacity")
    if sum(capacities.values()) < requested:
        raise SamplingError(
            f"not enough eligible {entity_label} capacity: "
            f"requested={requested}, available={sum(capacities.values())}"
        )

    ordered_keys = sorted(capacities)
    allocations = dict.fromkeys(ordered_keys, 0)
    if requested == 0:
        return allocations

    base = requested // len(ordered_keys)
    remainder = requested % len(ordered_keys)
    for index, key in enumerate(ordered_keys):
        desired = base + int(index < remainder)
        allocations[key] = min(capacities[key], desired)

    remaining = requested - sum(allocations.values())
    while remaining > 0:
        changed = False
        for key in ordered_keys:
            if allocations[key] >= capacities[key]:
                continue
            allocations[key] += 1
            remaining -= 1
            changed = True
            if remaining == 0:
                break
        if not changed:
            raise SamplingError(f"unable to redistribute {entity_label} allocation")
    return allocations


def _stratum_counts(data: pd.DataFrame, count_name: str) -> pd.DataFrame:
    _validate_stratification_columns(data)
    return (
        data.groupby(list(STRATIFICATION_COLUMNS), dropna=False, sort=True)
        .size()
        .rename(count_name)
        .reset_index()
    )


def _group_count_report(
    eligible: pd.DataFrame,
    selected: pd.DataFrame,
    group_columns: tuple[str, ...],
) -> list[dict[str, Any]]:
    available = (
        eligible.groupby(list(group_columns), dropna=False, sort=True)
        .size()
        .rename("available_series_count")
        .reset_index()
    )
    selected_counts = (
        selected.groupby(list(group_columns), dropna=False, sort=True)
        .size()
        .rename("selected_series_count")
        .reset_index()
    )
    report = available.merge(
        selected_counts,
        on=list(group_columns),
        how="left",
        validate="one_to_one",
    )
    report["selected_series_count"] = (
        report["selected_series_count"].fillna(0).astype("int64")
    )
    return cast(list[dict[str, Any]], report.to_dict(orient="records"))


def _validate_stratification_columns(data: pd.DataFrame) -> None:
    missing = sorted(set(STRATIFICATION_COLUMNS) - set(data.columns))
    if missing:
        raise SamplingError(f"metadata missing stratification columns: {missing}")
    if data[list(STRATIFICATION_COLUMNS)].isna().any().any():
        raise SamplingError("stratification columns must not contain null values")


def _stable_stratum_seed(random_seed: int, key: tuple[str, ...]) -> int:
    payload = "|".join((str(random_seed), *key)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def _normalize_group_key(value: object) -> tuple[object, ...]:
    if isinstance(value, tuple):
        return value
    return (value,)


def _optional_tuple_to_list(values: tuple[str, ...] | None) -> list[str] | None:
    if values is None:
        return None
    return list(values)
