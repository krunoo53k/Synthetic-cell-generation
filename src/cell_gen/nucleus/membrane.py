from __future__ import annotations

import numpy as np

from cell_gen.types import BoolArray, UInt8Array

__all__: list[str] = ["render_nuclear_membrane"]


def render_nuclear_membrane(
    nucleus_mask: BoolArray,
    color: tuple[int, int, int] = (60, 20, 80),
) -> UInt8Array:
    """Render a nuclear membrane outline around a nucleus mask.

    The membrane is a thin (2-3 px) border around the nucleus boundary,
    rendered in a darker purple than the nucleus interior.

    Args:
        nucleus_mask: Boolean mask of the nucleus region.
        color: RGB colour for the nuclear membrane.

    Returns:
        (H, W, 4) uint8 RGBA image. Membrane pixels are opaque;
        everything else is transparent.
    """
    h, w = nucleus_mask.shape
    membrane = np.zeros((h, w, 4), dtype=np.uint8)

    # Compute morphological erosion to find the boundary
    eroded = _erosion(nucleus_mask, 2)
    boundary = nucleus_mask & ~eroded

    # Render membrane at boundary
    for y in range(h):
        for x in range(w):
            if boundary[y, x]:
                membrane[y, x, :3] = color
                membrane[y, x, 3] = 255

    return membrane


def _erosion(mask: BoolArray, radius: int) -> BoolArray:
    """Simple morphological erosion using a circular structuring element.

    Args:
        mask: Boolean mask array.
        radius: Radius of the structuring element.

    Returns:
        Eroded mask.
    """
    h, w = mask.shape
    result = mask.copy()

    for y in range(radius, h - radius):
        for x in range(radius, w - radius):
            neighborhood = mask[y - radius : y + radius + 1, x - radius : x + radius + 1]
            dy = np.arange(-radius, radius + 1)[:, np.newaxis]
            dx = np.arange(-radius, radius + 1)
            dist = (dy**2 + dx**2) ** 0.5
            circle = dist <= radius
            if not np.all(neighborhood[circle]):
                result[y, x] = False

    # Zero-pad edges
    result[:radius, :] = False
    result[h - radius :, :] = False
    result[:, :radius] = False
    result[:, w - radius :] = False

    return result
