"""Run a pipeline module and record lightweight resource usage."""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def main(argv: list[str] | None = None) -> int:
    """Run a Python module in a subprocess and write resource metadata."""
    parser = argparse.ArgumentParser(description="Run a module with resource logging.")
    parser.add_argument("--phase", required=True, help="Human-readable phase name.")
    parser.add_argument("--output", required=True, help="Resource JSON output path.")
    parser.add_argument("--module", required=True, help="Python module to run.")
    parser.add_argument("module_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    module_args = list(args.module_args)
    if module_args and module_args[0] == "--":
        module_args = module_args[1:]

    command = [sys.executable, "-m", str(args.module), *module_args]
    started_at = datetime.now(UTC)
    start = time.perf_counter()
    exit_code = 1
    error: str | None = None

    try:
        result = subprocess.run(command, check=False)
        exit_code = int(result.returncode)
    except FileNotFoundError as exc:
        error = str(exc)
        print(f"Resource-wrapped command failed: {exc}", file=sys.stderr)
        exit_code = 127
    finally:
        elapsed_seconds = time.perf_counter() - start
        completed_at = datetime.now(UTC)
        _write_resource_record(
            Path(args.output),
            {
                "phase": str(args.phase),
                "command": command,
                "started_at": _timestamp(started_at),
                "completed_at": _timestamp(completed_at),
                "elapsed_seconds": elapsed_seconds,
                "peak_rss_bytes": _peak_child_rss_bytes(),
                "peak_rss_megabytes": _bytes_to_megabytes(_peak_child_rss_bytes()),
                "exit_code": exit_code,
                "error": error,
            },
        )

    return exit_code


def _write_resource_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _peak_child_rss_bytes() -> int | None:
    max_rss = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    if max_rss <= 0:
        return None
    if sys.platform == "darwin":
        return max_rss
    return max_rss * 1024


def _bytes_to_megabytes(value: int | None) -> float | None:
    if value is None:
        return None
    return value / (1024 * 1024)


def _timestamp(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


if __name__ == "__main__":
    raise SystemExit(main())
