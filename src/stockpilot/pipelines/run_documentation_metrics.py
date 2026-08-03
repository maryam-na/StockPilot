"""CLI for regenerating artifact-derived documentation metric blocks."""

from __future__ import annotations

import argparse
import sys

from stockpilot.documentation_metrics import (
    DocumentationMetricsError,
    update_documentation_metric_blocks,
    validate_documentation_metric_blocks,
)


def main(argv: list[str] | None = None) -> int:
    """Regenerate or check documentation metric blocks from existing artifacts."""
    parser = argparse.ArgumentParser(
        description=(
            "Regenerate StockPilot final-result documentation metric blocks from "
            "existing artifacts without running forecasting, simulation, or "
            "optimization."
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate that generated documentation metric blocks are current.",
    )
    args = parser.parse_args(argv)

    try:
        if args.check:
            validation = validate_documentation_metric_blocks()
            print("StockPilot documentation metrics check complete")
            print(f"Files checked: {validation['checked_file_count']}")
            print(f"All generated blocks current: {validation['all_valid']}")
            if not bool(validation["all_valid"]):
                for item in validation["items"]:
                    if item["valid"]:
                        continue
                    errors = "; ".join(item["errors"])
                    print(f"- {item['relative_path']}: {errors}", file=sys.stderr)
                return 1
            return 0

        updates = update_documentation_metric_blocks()
    except DocumentationMetricsError as exc:
        print(f"Documentation metrics generation failed: {exc}", file=sys.stderr)
        return 1

    print("StockPilot documentation metrics regenerated")
    for item in updates:
        status = "updated" if item["updated"] else "already current"
        print(f"- {item['relative_path']}: {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
