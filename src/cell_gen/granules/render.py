from __future__ import annotations

import numpy as np

from cell_gen.color.palette import GRANULE_PALETTE
from cell_gen.granules.placement import GranulePosition
from cell_gen.types import UInt8Array, WBCType

__all__: list[str] = ["render_granules"]


def render_granules(
    image: UInt8Array,
    positions: list[GranulePosition],
    wbc_type: WBCType,
    rng: np.random.Generator,
) -> UInt8Array:
    """Render granules onto an image at given positions.

    Each granule is a filled circle with colour sampled from the
    cell-type-specific granule palette. A small random brightness
    variation is applied per granule.

    Args:
        image: RGB image array to render granules onto.
        positions: List of granule positions and radii.
        wbc_type: Type of white blood cell.
        rng: Random number generator.

    Returns:
        Image with granules rendered.
    """
    result = image.copy()
    granule_color = GRANULE_PALETTE.get(wbc_type, (180, 80, 40))

    for pos in positions:
        x_center = int(pos.x)
        y_center = int(pos.y)
        radius = int(max(1, pos.radius))

        # Brightness variation per granule
        variation = rng.uniform(-0.15, 0.15)
        r = int(max(0, min(255, granule_color[0] * (1 + variation))))
        g = int(max(0, min(255, granule_color[1] * (1 + variation))))
        b = int(max(0, min(255, granule_color[2] * (1 + variation))))
        color = (r, g, b)

        # Render filled circle
        for dy in range(-radius, radius + 1):
            y = y_center + dy
            if y < 0 or y >= result.shape[0]:
                continue
            dx_max = int(np.sqrt(radius**2 - dy**2))
            for dx in range(-dx_max, dx_max + 1):
                x = x_center + dx
                if x < 0 or x >= result.shape[1]:
                    continue
                result[y, x] = color

    return result
