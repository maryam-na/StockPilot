"""CLI for summarizing the existing portfolio policy-sensitivity artifact."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from stockpilot.inventory.sensitivity_summary import (
    SENSITIVITY_SUMMARY_FILENAME,
    write_sensitivity_summary,
)


def main(argv: list[str] | None = None) -> int:
    """Read existing sensitivity Parquet rows and write a concise JSON summary."""
    parser = argparse.ArgumentParser(
        description="Summarize existing StockPilot portfolio sensitivity rows.",
    )
    parser.add_argument(
        "--input",
        default="artifacts/inventory/m5_portfolio_policy_sensitivity.parquet",
        help="Existing policy-sensitivity Parquet artifact.",
    )
    parser.add_argument(
        "--output",
        default=f"artifacts/inventory/{SENSITIVITY_SUMMARY_FILENAME}",
        help="JSON summary path to write.",
    )
    args = parser.parse_args(argv)

    try:
        summary = write_sensitivity_summary(
            sensitivity_artifact_path=Path(args.input),
            output_path=Path(args.output),
            expected_combination_count=50,
        )
    except Exception as exc:
        print(f"Portfolio sensitivity summary failed: {exc}", file=sys.stderr)
        return 1

    best_95 = summary["overall_lowest_cost_micro_fill_at_least_95"]
    print("StockPilot portfolio sensitivity summary complete")
    print(f"Combinations analysed: {summary['combination_count']}")
    if best_95["feasible"]:
        print(
            "Lowest cost at micro fill >= 95%: "
            f"{best_95['forecast_model']} "
            f"interval={best_95['interval_level']:.0%} "
            f"lambda={best_95['service_multiplier']:.2f} "
            f"micro_fill={best_95['micro_fill_rate']:.2%} "
            f"cost={best_95['total_operating_cost']:.2f}"
        )
    else:
        print("No combination achieved micro fill >= 95%.")
    pareto = summary["multiobjective_pareto"]
    print(
        "Pareto combinations: "
        f"{pareto['efficient_count']} efficient, {pareto['dominated_count']} dominated"
    )
    print(f"Output: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
