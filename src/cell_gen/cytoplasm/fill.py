from __future__ import annotations

from typing import Final

import numpy as np
import numpy.typing as npt

from cell_gen.color.palette import CELL_PALETTE
from cell_gen.types import WBCType

__all__: list[str] = ["render_cytoplasm"]

# Cytoplasm variation bounds — per SPEC §4.1
_CYTO_VARIATION_RANGE: Final[float] = 0.03
# Radial gradient: ±5-8% brightness from nucleus outward — per SPEC §4.1
_RADIAL_GRADIENT_MIN: Final[float] = -0.05
_RADIAL_GRADIENT_MAX: Final[float] = 0.08


def render_cytoplasm(
    cell_mask: npt.NDArray[np.bool_],
    nucleus_mask: npt.NDArray[np.bool_],
    wbc_type: WBCType,
    rng: np.random.Generator,
    nucleus_centre_px: tuple[float, float] | None = None,
) -> npt.NDArray[np.uint8]:
    """Render the cytoplasm fill for a cell.

    The cytoplasm is the region between the cell boundary and the nucleus.
    It is filled with the base cytoplasm colour for the given cell type,
    with a subtle radial gradient (slightly lighter near the nucleus)
    and perlin noise for texture.

    Args:
        cell_mask: Boolean mask of the full cell region.
        nucleus_mask: Boolean mask of the nucleus region.
        wbc_type: Type of white blood cell.
        rng: Random number generator.
        nucleus_centre_px: (x, y) centre of the nucleus in pixel coords.
            If None, the image centre is used as fallback.

    Returns:
        (H, W, 4) uint8 RGBA image. Cytoplasm pixels are opaque;
        everything else (nucleus, outside cell) is transparent.
    """
    cytoplasm_mask: npt.NDArray[np.bool_] = (cell_mask & ~nucleus_mask).astype(np.bool_)
    h, w = cell_mask.shape
    image = np.zeros((h, w, 4), dtype=np.uint8)

    base_color = CELL_PALETTE[wbc_type]["cytoplasm"]

    # Compute radial distance from nucleus centre for each pixel
    if nucleus_centre_px is None:
        centre_x = float(w) / 2.0
        centre_y = float(h) / 2.0
    else:
        centre_x, centre_y = nucleus_centre_px

    # Distance from nucleus centre for all pixels (vectorized)
    y_idx = np.arange(h, dtype=np.float64)[:, np.newaxis]
    x_idx = np.arange(w, dtype=np.float64)[np.newaxis, :]
    dist_from_centre = np.sqrt((x_idx - centre_x) ** 2 + (y_idx - centre_y) ** 2)

    # Max distance from nucleus centre to any cytoplasm pixel (computed from mask)
    cyto_coords = np.argwhere(cytoplasm_mask)
    if len(cyto_coords) > 0:
        cyto_dist = dist_from_centre[cyto_coords[:, 0], cyto_coords[:, 1]]
        max_dist = float(cyto_dist.max())
    else:
        max_dist = 1.0

    # Normalise distance to [0, 1] range
    norm_dist = dist_from_centre / max_dist if max_dist > 0 else np.zeros((h, w), dtype=np.float64)

    # Radial gradient: brighter near nucleus (low norm_dist), darker at edge
    gradient_factor = (
        1.0 + _RADIAL_GRADIENT_MAX - (_RADIAL_GRADIENT_MAX - _RADIAL_GRADIENT_MIN) * norm_dist
    )

    # Per-pixel noise variation (vectorized)
    noise_variation = rng.uniform(-_CYTO_VARIATION_RANGE, _CYTO_VARIATION_RANGE, size=(h, w))

    # Combine gradient and noise: total_factor = gradient * (1 + noise)
    total_factor = gradient_factor * (1.0 + noise_variation)

    # Apply to all cytoplasm pixels at once (fully vectorized)
    cyto_coords = np.argwhere(cytoplasm_mask)
    if len(cyto_coords) > 0:
        factors = total_factor[cyto_coords[:, 0], cyto_coords[:, 1]]
        r = np.clip(np.round(base_color[0] * factors).astype(np.int32), 0, 255).astype(np.uint8)
        g = np.clip(np.round(base_color[1] * factors).astype(np.int32), 0, 255).astype(np.uint8)
        b = np.clip(np.round(base_color[2] * factors).astype(np.int32), 0, 255).astype(np.uint8)
        image[cyto_coords[:, 0], cyto_coords[:, 1], :3] = np.stack([r, g, b], axis=-1)
        image[cyto_coords[:, 0], cyto_coords[:, 1], 3] = 255  # opaque

    return image
