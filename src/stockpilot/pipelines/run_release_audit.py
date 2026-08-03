"""CLI for regenerating the release manifest from existing artifacts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from stockpilot.release_audit import ReleaseAuditError, write_release_manifest


def main(argv: list[str] | None = None) -> int:
    """Validate release artifact contracts and write the release manifest."""
    parser = argparse.ArgumentParser(
        description=(
            "Validate StockPilot release artifacts and regenerate the release manifest "
            "without running scientific pipelines."
        ),
    )
    parser.add_argument(
        "--output",
        default="artifacts/release/m5_release_manifest.json",
        help="Project-relative release manifest path to write.",
    )
    args = parser.parse_args(argv)

    try:
        manifest = write_release_manifest(output_path=Path(args.output))
    except ReleaseAuditError as exc:
        print(f"Release audit failed: {exc}", file=sys.stderr)
        return 1

    validations = manifest["release_audit_validations"]
    print("StockPilot release audit complete")
    print(f"Release manifest: {args.output}")
    print(f"Required artifacts: {len(manifest['required_artifact_availability'])}")
    print(f"Documentation files: {len(manifest['documentation_availability'])}")
    print(f"Streamlit pages: {len(manifest['streamlit_page_availability']['modules'])}")
    print(f"All validations passed: {validations['all_valid']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
