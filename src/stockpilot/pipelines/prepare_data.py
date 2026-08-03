"""CLI pipeline for validating and preparing M5 data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from stockpilot.config import StockPilotConfig, load_config
from stockpilot.data.io import (
    output_paths,
    output_paths_as_relative_strings,
    read_calendar,
    read_prices_for_selected_series,
    read_sales_daily_columns,
    read_sales_identifiers,
    read_selected_sales_rows,
    resolve_raw_input_paths,
    write_outputs,
)
from stockpilot.data.joins import join_calendar, join_prices
from stockpilot.data.quality import (
    build_data_quality_summary,
    build_manifest,
    build_series_metadata,
    compute_raw_file_integrity,
    format_percentage,
    verify_raw_file_integrity_unchanged,
    warnings_from_quality,
)
from stockpilot.data.reshape import reshape_sales_long
from stockpilot.data.sampling import sampling_report_from_selection, select_series
from stockpilot.data.schemas import PreparationResult
from stockpilot.data.validation import (
    validate_calendar,
    validate_expected_row_count,
    validate_no_duplicate_observations,
    validate_nonnegative_demand,
    validate_required_files,
)


def prepare_data(
    config: StockPilotConfig,
    config_path: str | Path,
) -> PreparationResult:
    """Validate raw M5 inputs and write prepared long-form artifacts."""
    raw_paths = resolve_raw_input_paths(config.dataset)
    validate_required_files(raw_paths)
    raw_integrity_before = compute_raw_file_integrity(raw_paths)

    daily_columns = read_sales_daily_columns(raw_paths.sales)
    calendar = validate_calendar(read_calendar(raw_paths.calendar))
    identifiers = read_sales_identifiers(raw_paths.sales)
    selected_series = select_series(
        identifiers,
        config.dataset,
        random_seed=config.random_seed,
    )
    selected_source_rows = set(selected_series["source_row_number"].astype(int))
    selected_sales = read_selected_sales_rows(
        raw_paths.sales,
        selected_source_rows,
        daily_columns,
    )
    _validate_selected_sales_match(selected_sales, selected_series)

    long_sales = reshape_sales_long(selected_sales, daily_columns)
    with_calendar = join_calendar(long_sales, calendar)
    prices = read_prices_for_selected_series(
        raw_paths.prices,
        selected_item_ids=set(selected_series["item_id"].astype(str)),
        selected_store_ids=set(selected_series["store_id"].astype(str)),
    )
    observations = join_prices(with_calendar, prices)

    validate_nonnegative_demand(observations)
    validate_no_duplicate_observations(observations)
    validate_expected_row_count(
        observations,
        selected_series_count=len(selected_series),
        daily_column_count=len(daily_columns),
    )

    observations = observations.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    series_metadata = build_series_metadata(observations)
    paths = output_paths(config.dataset)
    relative_output_paths = output_paths_as_relative_strings(paths)
    data_quality = build_data_quality_summary(
        observations=observations,
        series_metadata=series_metadata,
        raw_paths=raw_paths,
        daily_columns=daily_columns,
        output_paths=relative_output_paths,
        config_name=Path(config_path).name,
        random_seed=config.random_seed,
        sampling_report=sampling_report_from_selection(selected_series),
    )
    manifest = build_manifest(
        config=config,
        raw_paths=raw_paths,
        output_paths=relative_output_paths,
        observations=observations,
        series_metadata=series_metadata,
        data_quality=data_quality,
    )
    verify_raw_file_integrity_unchanged(
        raw_integrity_before,
        compute_raw_file_integrity(raw_paths),
    )
    write_outputs(observations, series_metadata, data_quality, manifest, paths)

    return PreparationResult(
        observations=observations,
        series_metadata=series_metadata,
        data_quality=data_quality,
        manifest=manifest,
        output_paths=paths,
        warnings=warnings_from_quality(data_quality),
    )


def main(argv: list[str] | None = None) -> int:
    """Run the data-preparation CLI."""
    parser = argparse.ArgumentParser(description="Prepare M5 data for StockPilot.")
    parser.add_argument("--config", required=True, help="YAML configuration path.")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        result = prepare_data(config, args.config)
    except Exception as exc:
        print(f"Data preparation failed: {exc}", file=sys.stderr)
        return 1

    _print_summary(result)
    return 0


def _validate_selected_sales_match(
    selected_sales: pd.DataFrame,
    selected_series: pd.DataFrame,
) -> None:
    selected_ids = set(selected_series["id"].astype(str))
    loaded_ids = set(selected_sales["id"].astype(str))
    if loaded_ids != selected_ids:
        missing = sorted(selected_ids - loaded_ids)
        unexpected = sorted(loaded_ids - selected_ids)
        raise ValueError(
            "Selective sales loading did not preserve selected rows; "
            f"missing={missing}, unexpected={unexpected}"
        )


def _print_summary(result: PreparationResult) -> None:
    quality = result.data_quality
    sampling_report = quality.get("sampling_report", {})
    print("StockPilot data preparation complete")
    print(f"Selected series: {quality['selected_series_count']}")
    if isinstance(sampling_report, dict) and sampling_report:
        print(f"Sampling strategy: {sampling_report.get('sampling_strategy')}")
        print(f"Eligible series: {sampling_report.get('eligible_series_count')}")
    print(f"Observations: {quality['observation_count']}")
    print(f"Date range: {quality['first_date']} to {quality['last_date']}")
    print(f"Missing price rate: {quality['missing_price_rate']:.6f}")
    print(
        "Missing price percentage: "
        f"{format_percentage(float(quality['missing_price_rate']))}"
    )
    print("Outputs:")
    print(f"  observations: {quality['output_filenames']['observations']}")
    print(f"  series_metadata: {quality['output_filenames']['series_metadata']}")
    print(f"  data_quality: {quality['output_filenames']['data_quality']}")
    print(f"  manifest: {quality['output_filenames']['manifest']}")
    if result.warnings:
        print("Warnings:")
        for warning in result.warnings:
            print(f"  - {warning}")


if __name__ == "__main__":
    raise SystemExit(main())
