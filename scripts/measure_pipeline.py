#!/usr/bin/env python3
"""Measure generation performance for single cells and blood smears.

Runs the cell generation pipeline multiple times and reports wall-clock
timing statistics. Optionally tracks peak memory usage via tracemalloc.

Usage:
    python scripts/measure_pipeline.py --mode all
    python scripts/measure_pipeline.py --mode single --type neutrophil --runs 5
    python scripts/measure_pipeline.py --mode smear --json results.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

# Ensure cell_gen is importable when running from the repo root.
_repo_root = Path(__file__).resolve().parent.parent
_src_root = _repo_root / "src"
if _src_root.is_dir():
    sys.path.insert(0, str(_src_root))

from cell_gen.composition.blood_smear import generate_blood_smear  # noqa: E402
from cell_gen.composition.single_cell import generate_single_cell  # noqa: E402
from cell_gen.types import WBCType  # noqa: E402

_FIXED_SMEAR_COUNTS: dict[WBCType, int] = {
    WBCType.NEUTROPHIL: 2,
    WBCType.EOSINOPHIL: 1,
    WBCType.BASOPHIL: 1,
    WBCType.MONOCYTE: 1,
    WBCType.LYMPHOCYTE_SMALL: 1,
    WBCType.LYMPHOCYTE_LARGE: 1,
    WBCType.BAND_NEUTROPHIL: 1,
}


def _parse_wbc_type(value: str) -> WBCType:
    """Parse a WBCType enum member from a string."""
    try:
        return WBCType(value)
    except ValueError as exc:
        valid = ", ".join(w.value for w in WBCType)
        raise argparse.ArgumentTypeError(
            f"Invalid WBC type '{value}'. Valid options: {valid}"
        ) from exc


def _format_table(headers: list[str], rows: list[list[str]]) -> str:
    """Format a simple text table with aligned columns."""
    if not rows:
        return ""
    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            col_widths[i] = max(col_widths[i], len(cell))

    fmt = "  ".join(f"{{:<{w}}}" for w in col_widths)
    lines = [fmt.format(*headers)]
    lines.append("-" * len(fmt.format(*["-" * w for w in col_widths])))
    for row in rows:
        lines.append(fmt.format(*row))
    return "\n".join(lines)


def _measure_single(
    wbc_type: WBCType,
    runs: int,
    size: int,
    microscopy: bool,
    track_memory: bool,
) -> dict[str, Any]:
    """Measure timing for generate_single_cell."""
    times: list[float] = []
    peak_mem_mb: float = 0.0

    for run_idx in range(runs):
        seed = 1000 + run_idx
        tracing = False
        if track_memory:
            tracemalloc.start()
            tracing = True
        try:
            t0 = time.perf_counter()
            generate_single_cell(
                wbc_type=wbc_type,
                image_size=(size, size),
                rng=np.random.default_rng(seed=seed),
                apply_microscopy=microscopy,
            )
            elapsed = time.perf_counter() - t0
            times.append(elapsed)
            if track_memory:
                _current, peak = tracemalloc.get_traced_memory()
                peak_mem_mb = max(peak_mem_mb, peak / (1024 * 1024))
        finally:
            if tracing:
                tracemalloc.stop()

    return {
        "name": wbc_type.value,
        "runs": runs,
        "mean": float(np.mean(times)),
        "min": float(np.min(times)),
        "max": float(np.max(times)),
        "std": float(np.std(times)),
        "peak_memory_mib": round(peak_mem_mb, 2) if track_memory else None,
    }


def _measure_smear(
    runs: int,
    size: int,
    rbc_count: int,
    track_memory: bool,
) -> dict[str, Any]:
    """Measure timing for generate_blood_smear."""
    times: list[float] = []
    peak_mem_mb: float = 0.0

    for run_idx in range(runs):
        seed = 2000 + run_idx
        tracing = False
        if track_memory:
            tracemalloc.start()
            tracing = True
        try:
            t0 = time.perf_counter()
            generate_blood_smear(
                image_size=(size, size),
                cell_counts=_FIXED_SMEAR_COUNTS,
                rbc_count=rbc_count,
                rng=np.random.default_rng(seed=seed),
            )
            elapsed = time.perf_counter() - t0
            times.append(elapsed)
            if track_memory:
                _current, peak = tracemalloc.get_traced_memory()
                peak_mem_mb = max(peak_mem_mb, peak / (1024 * 1024))
        finally:
            if tracing:
                tracemalloc.stop()

    return {
        "name": "blood_smear",
        "runs": runs,
        "mean": float(np.mean(times)),
        "min": float(np.min(times)),
        "max": float(np.max(times)),
        "std": float(np.std(times)),
        "peak_memory_mib": round(peak_mem_mb, 2) if track_memory else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure generation performance for single cells and blood smears."
    )
    parser.add_argument(
        "--mode",
        choices=["single", "smear", "all"],
        default="all",
        help="Measurement mode (default: all)",
    )
    parser.add_argument(
        "--type",
        type=_parse_wbc_type,
        default=None,
        help="WBC type for single mode (default: all types)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of runs per measurement (default: 3)",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=512,
        help="Image size in pixels (default: 512)",
    )
    parser.add_argument(
        "--microscopy",
        action="store_true",
        default=False,
        help="Apply microscopy effects for single-cell timing",
    )
    parser.add_argument(
        "--smear-rbc-count",
        type=int,
        default=40,
        help="RBC count for smear mode (default: 40)",
    )
    parser.add_argument(
        "--json",
        dest="json_path",
        default=None,
        help="Optional path to write JSON results",
    )
    parser.add_argument(
        "--memory",
        action="store_true",
        default=False,
        help="Track peak memory usage via tracemalloc",
    )
    args = parser.parse_args()

    results: list[dict[str, Any]] = []

    if args.mode in ("single", "all"):
        types_to_measure: list[WBCType]
        types_to_measure = [args.type] if args.type is not None else list(WBCType)

        for wbc_type in types_to_measure:
            result = _measure_single(
                wbc_type=wbc_type,
                runs=args.runs,
                size=args.size,
                microscopy=args.microscopy,
                track_memory=args.memory,
            )
            results.append(result)

    if args.mode in ("smear", "all"):
        result = _measure_smear(
            runs=args.runs,
            size=args.size,
            rbc_count=args.smear_rbc_count,
            track_memory=args.memory,
        )
        results.append(result)

    # Print table
    headers = ["name", "runs", "mean(s)", "min(s)", "max(s)", "std(s)"]
    if args.memory:
        headers.append("peak_mem(MiB)")

    rows: list[list[str]] = []
    for r in results:
        row = [
            r["name"],
            str(r["runs"]),
            f"{r['mean']:.4f}",
            f"{r['min']:.4f}",
            f"{r['max']:.4f}",
            f"{r['std']:.4f}",
        ]
        if args.memory:
            mem = r.get("peak_memory_mib")
            row.append(f"{mem:.2f}" if mem is not None else "N/A")
        rows.append(row)

    print(_format_table(headers, rows))

    # Write JSON if requested
    if args.json_path:
        output = {
            "timestamp": datetime.now(UTC).isoformat(),
            "python_version": sys.version,
            "numpy_version": np.__version__,
            "mode": args.mode,
            "size": args.size,
            "runs": args.runs,
            "microscopy": args.microscopy,
            "results": results,
        }
        json_path = Path(args.json_path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\nJSON results written to: {json_path}")


if __name__ == "__main__":
    main()
