"""CLI for creating the validation-only final evaluation lock."""

from __future__ import annotations

import argparse
import sys

from stockpilot.final_evaluation import build_final_evaluation_lock


def main(argv: list[str] | None = None) -> int:
    """Write locked final-evaluation config, report, series, and hashes."""
    parser = argparse.ArgumentParser(
        description="Create StockPilot final-evaluation lock artifacts.",
    )
    parser.parse_args(argv)

    try:
        result = build_final_evaluation_lock()
    except Exception as exc:
        print(f"Final evaluation lock failed: {exc}", file=sys.stderr)
        return 1

    report = result["report"]
    forecast = report["forecast_selection"]
    inventory = report["inventory_policy_selection"]
    print("StockPilot final evaluation lock complete")
    print(f"Primary model: {forecast['primary_forecast_model']}")
    print(f"Benchmark model: {forecast['benchmark_model']}")
    print(f"Fallback model: {forecast['fallback_model']}")
    print(
        "Inventory policy: "
        f"{inventory['policy']} "
        f"{inventory['forecast_model']} "
        f"interval={inventory['interval_level']:.0%} "
        f"lambda={inventory['service_multiplier']:.2f}"
    )
    print(f"Locked series checksum: {report['locked_series_checksum_sha256']}")
    print(f"Validation artifacts hashed: {report['validation_artifact_hash_count']}")
    print(f"Config: {result['config_path']}")
    print(f"Report: {result['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
