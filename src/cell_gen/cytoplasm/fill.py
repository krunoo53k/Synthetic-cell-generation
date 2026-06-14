from __future__ import annotations

import numpy as np

from cell_gen.color.palette import CELL_PALETTE
from cell_gen.types import BoolArray, UInt8Array, WBCType

__all__: list[str] = ["render_cytoplasm"]


def render_cytoplasm(
    cell_mask: BoolArray,
    nucleus_mask: BoolArray,
    wbc_type: WBCType,
    rng: np.random.Generator,
) -> UInt8Array:
    """Render the cytoplasm fill for a cell.

    The cytoplasm is the region between the cell boundary and the nucleus.
    It is filled with the base cytoplasm colour for the given cell type,
    with subtle perlin noise for texture.

    Args:
        cell_mask: Boolean mask of the full cell region.
        nucleus_mask: Boolean mask of the nucleus region.
        wbc_type: Type of white blood cell.
        rng: Random number generator.

    Returns:
        RGB image array with cytoplasm rendered.
    """
    cytoplasm_mask = cell_mask & ~nucleus_mask
    h, w = cell_mask.shape
    image = np.zeros((h, w, 3), dtype=np.uint8)

    base_color = CELL_PALETTE[wbc_type]["cytoplasm"]

    # Fill with base colour and subtle variation
    for y in range(h):
        for x in range(w):
            if cytoplasm_mask[y, x]:
                variation = rng.uniform(-0.03, 0.03)
                r = int(base_color[0] * (1 + variation))
                g = int(base_color[1] * (1 + variation))
                b = int(base_color[2] * (1 + variation))
                image[y, x] = (
                    max(0, min(255, r)),
                    max(0, min(255, g)),
                    max(0, min(255, b)),
                )

    return image
