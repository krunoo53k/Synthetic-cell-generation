from __future__ import annotations

import numpy as np
from scipy.ndimage import (
    binary_erosion,  # pyright: ignore[reportMissingImports, reportUnknownVariableType]  # scipy has no PEP 561 stubs
)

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
    struct = np.zeros((5, 5), dtype=bool)
    yy, xx = np.ogrid[:5, :5]
    struct[(yy - 2) ** 2 + (xx - 2) ** 2 <= 4] = True
    eroded = binary_erosion(nucleus_mask, structure=struct)  # pyright: ignore[reportUnknownVariableType]  # scipy.ndimage return type unknown
    boundary = nucleus_mask & ~eroded  # pyright: ignore[reportOperatorIssue, reportUnknownVariableType]  # boolean op on unknown-typed array

    # Render membrane at boundary — vectorized
    membrane[boundary, :3] = color  # pyright: ignore[reportUnknownMemberType]  # boolean indexing on unknown-typed array
    membrane[boundary, 3] = 255

    return membrane
