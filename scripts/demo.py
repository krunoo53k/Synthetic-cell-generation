#!/usr/bin/env python3
"""One-shot demo: generate all WBC types as PNG images."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from cell_gen.composition.single_cell import generate_single_cell
from cell_gen.types import WBCType

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed=42)

    for wbc in WBCType:
        print(f"Generating {wbc.value}...", file=sys.stderr)
        img = generate_single_cell(wbc, rng=rng)
        path = OUTPUT_DIR / f"{wbc.value}.png"
        Image.fromarray(img).save(str(path))
        print(f"  -> {path}", file=sys.stderr)

    total = len(list(WBCType))
    print(f"\nDone. {total} images saved to {OUTPUT_DIR}/", file=sys.stderr)


if __name__ == "__main__":
    main()
