"""CLI for the one-time locked final-holdout evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from stockpilot.final_holdout_evaluation import run_final_evaluation_pipeline


def main(argv: list[str] | None = None) -> int:
    """Run the final-holdout evaluation once."""
    parser = argparse.ArgumentParser(
        description="Run StockPilot locked final-holdout evaluation exactly once.",
    )
    parser.add_argument("--config", required=True, help="YAML configuration path.")
    parser.add_argument(
        "--authorized-recovery",
        action="store_true",
        help="Run one explicitly authorized controlled recovery attempt.",
    )
    args = parser.parse_args(argv)

    try:
        result = run_final_evaluation_pipeline(
            config_path=Path(args.config),
            authorized_recovery=args.authorized_recovery,
            progress_callback=print,
        )
    except Exception as exc:
        print(f"Final evaluation failed: {exc}", file=sys.stderr)
        return 1

    summary = result.results_summary
    print("StockPilot final holdout evaluation complete")
    print(f"Run ID: {summary['run_id']}")
    print(f"Run state: {summary['run_state']}")
    print(
        "Holdout: "
        f"{summary['final_holdout_start']} to {summary['final_holdout_end']}; "
        f"training end: {summary['training_end']}"
    )
    print(f"Point forecast rows: {len(result.point_forecasts)}")
    print("Point metrics:")
    for row in summary["point_metrics_overall"]:
        print(
            "  "
            f"{row['model']}: "
            f"WAPE={float(row['wape']):.4%}, "
            f"MAE={float(row['mae']):.4f}, "
            f"RMSE={float(row['rmse']):.4f}, "
            f"bias={float(row['forecast_bias']):.4%}"
        )
    selected = summary["inventory_selected_policy"]
    print(
        "Selected inventory policy: "
        f"{selected['policy']} / {selected['forecast_model']} "
        f"micro_fill={float(selected['micro_fill_rate']):.4%}, "
        f"target_met={summary['inventory_service_target_met']}"
    )
    print(f"Solver status counts: {summary['solver_status_counts']}")
    print("Outputs:")
    for label, path in summary["generated_artifact_paths"].items():
        print(f"  {label}: {path}")
    print("Warnings:")
    for warning in summary["warnings"]:
        print(f"  - {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
