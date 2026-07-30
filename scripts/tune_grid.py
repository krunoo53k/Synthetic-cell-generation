#!/usr/bin/env python3
"""Generate a small deterministic grid of images for visual tuning.

Produces a grid of single-cell images across combinations of cell type,
seed, size, and microscopy mode for visual inspection and parameter
tuning.

Usage:
    python scripts/tune_grid.py --cell-types neutrophil,eosinophil
    python scripts/tune_grid.py --cell-types all --seeds 0,1,2 --sizes 256,512
    python scripts/tune_grid.py --microscopy --output-dir outputs/tune
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Ensure cell_gen is importable when running from the repo root.
_repo_root = Path(__file__).resolve().parent.parent
_src_root = _repo_root / "src"
if _src_root.is_dir():
    sys.path.insert(0, str(_src_root))

from cell_gen.composition.single_cell import generate_single_cell  # noqa: E402
from cell_gen.types import WBCType  # noqa: E402


def _parse_csv(value: str) -> list[str]:
    """Parse a comma-separated string into a list of stripped values."""
    return [v.strip() for v in value.split(",") if v.strip()]


def _parse_cell_types(values: list[str]) -> list[WBCType]:
    """Parse cell type strings into WBCType enum values."""
    if "all" in values:
        return list(WBCType)
    result: list[WBCType] = []
    for v in values:
        try:
            result.append(WBCType(v))
        except ValueError as exc:
            valid = ", ".join(w.value for w in WBCType)
            raise argparse.ArgumentTypeError(
                f"Invalid cell type '{v}'. Valid options: {valid}"
            ) from exc
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a deterministic grid of single-cell images for visual tuning."
    )
    parser.add_argument(
        "--cell-types",
        type=_parse_csv,
        default=["neutrophil"],
        help='Comma-separated WBCType values, or "all" (default: neutrophil)',
    )
    parser.add_argument(
        "--seeds",
        type=_parse_csv,
        default=["0", "1"],
        help="Comma-separated integer seeds (default: 0,1)",
    )
    parser.add_argument(
        "--sizes",
        type=_parse_csv,
        default=["256"],
        help="Comma-separated integer sizes in pixels (default: 256)",
    )
    parser.add_argument(
        "--microscopy",
        action="store_true",
        default=False,
        help="Apply microscopy effects",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/tune"),
        help="Output directory for generated images (default: outputs/tune)",
    )
    args = parser.parse_args()

    cell_types = _parse_cell_types(args.cell_types)
    seeds = [int(s) for s in args.seeds]
    sizes = [int(s) for s in args.sizes]

    args.output_dir.mkdir(parents=True, exist_ok=True)

    microscopy_mode = "microscopy" if args.microscopy else "raw"
    manifest: list[dict[str, str]] = []

    for wbc_type in cell_types:
        for seed in seeds:
            for size in sizes:
                filename = f"{wbc_type.value}_{size}px_seed{seed}_{microscopy_mode}.png"
                filepath = args.output_dir / filename

                rng = np.random.default_rng(seed=seed)
                image = generate_single_cell(
                    wbc_type=wbc_type,
                    image_size=(size, size),
                    rng=rng,
                    apply_microscopy=args.microscopy,
                )

                pil_img = Image.fromarray(image, mode="RGBA")  # type: ignore[arg-type]
                pil_img.save(str(filepath))

                manifest.append(
                    {
                        "cell_type": wbc_type.value,
                        "seed": str(seed),
                        "size": str(size),
                        "microscopy": str(args.microscopy),
                        "filename": filename,
                    }
                )

                print(f"  Generated: {filename}")

    manifest_path = args.output_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest written to: {manifest_path}")
    print(f"Total images: {len(manifest)}")


if __name__ == "__main__":
    main()
