from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cell_gen.color.palette import CYTOPLASM_BASE
from cell_gen.types import BoolArray, UInt8Array, WBCType

__all__: list[str] = ["VacuolePosition", "place_and_render_vacuoles"]


@dataclass
class VacuolePosition:
    """Position and size of a single vacuole.

    Attributes:
        x: X coordinate in pixels.
        y: Y coordinate in pixels.
        radius: Vacuole radius in pixels.
    """

    x: float
    y: float
    radius: float


def place_and_render_vacuoles(
    image: UInt8Array,
    cytoplasm_mask: BoolArray,
    nucleus_mask: BoolArray,
    wbc_type: WBCType,
    rng: np.random.Generator,
) -> UInt8Array:
    """Place and render vacuoles in the cytoplasm.

    Vacuoles are rendered as clear (background-coloured) circles.
    Only MONOCYTE and LYMPHOCYTE_LARGE types have vacuoles.

    Args:
        image: RGB image array to render vacuoles onto.
        cytoplasm_mask: Boolean mask of the cytoplasm region.
        nucleus_mask: Boolean mask of the nucleus region.
        wbc_type: Type of white blood cell.
        rng: Random number generator.

    Returns:
        Image with vacuoles rendered.
    """
    vacuole_count = VACUOLE_COUNTS.get(wbc_type, 0)
    if vacuole_count == 0:
        return image

    result = image.copy()
    vacuole_color = CYTOPLASM_BASE

    # Get valid pixel coordinates
    valid_pixels = np.argwhere(cytoplasm_mask & ~nucleus_mask)
    if len(valid_pixels) == 0:
        return result

    for _ in range(vacuole_count):
        idx = int(rng.integers(len(valid_pixels)))
        vy = int(valid_pixels[idx, 0])
        vx = int(valid_pixels[idx, 1])
        radius = int(VACUOLE_RADIUS_MIN + rng.uniform(0, VACUOLE_RADIUS_MAX - VACUOLE_RADIUS_MIN))
        radius = max(2, radius)

        # Render clear circle (background colour)
        for dy in range(-radius, radius + 1):
            y = vy + dy
            if y < 0 or y >= result.shape[0]:
                continue
            dx_max = int(np.sqrt(radius**2 - dy**2))
            for dx in range(-dx_max, dx_max + 1):
                x = vx + dx
                if x < 0 or x >= result.shape[1]:
                    continue
                result[y, x] = vacuole_color

    return result


# Vacuole counts per cell type — per SPEC §6
VACUOLE_COUNTS: dict[WBCType, int] = {
    WBCType.NEUTROPHIL: 0,
    WBCType.EOSINOPHIL: 0,
    WBCType.BASOPHIL: 0,
    WBCType.LYMPHOCYTE_SMALL: 0,
    WBCType.LYMPHOCYTE_LARGE: 1,
    WBCType.MONOCYTE: 3,
}

# Vacuole radius range in pixels — per SPEC §6
VACUOLE_RADIUS_MIN: float = 3.0
VACUOLE_RADIUS_MAX: float = 8.0
