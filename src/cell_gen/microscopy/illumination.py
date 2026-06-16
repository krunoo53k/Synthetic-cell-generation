from __future__ import annotations

import numpy as np

from cell_gen.types import UInt8Array

__all__: list[str] = ["apply_illumination"]


def apply_illumination(
    image: UInt8Array,
    center_x: float | None = None,
    center_y: float | None = None,
    vignette_strength: float = 0.3,
) -> UInt8Array:
    """Apply illumination effects to simulate microscope lighting.

    Applies a vignette effect (darkening at edges) and optional
    uneven illumination gradient to simulate K ohler illumination
    imperfections. Alpha channel is preserved.

    Args:
        image: RGBA image array.
        center_x: X coordinate of light source centre. Defaults to image centre.
        center_y: Y coordinate of light source centre. Defaults to image centre.
        vignette_strength: Strength of vignette (0 = none, 1 = full darkness at edges).

    Returns:
        Image with illumination effects applied.
    """
    h, w = image.shape[:2]
    result = image.astype(np.float64)

    cx: float = w / 2 if center_x is None else center_x
    cy: float = h / 2 if center_y is None else center_y

    y_idx = np.arange(h, dtype=np.float64)[:, np.newaxis]
    x_idx = np.arange(w, dtype=np.float64)[np.newaxis, :]

    # Vignette: distance from centre
    dist = np.sqrt((x_idx - cx) ** 2 + (y_idx - cy) ** 2)
    max_dist = np.sqrt(cx**2 + cy**2)
    normalized_dist = dist / max(max_dist, 1.0)

    # Vignette mask: 1 at centre, 0 at edges
    vignette = 1.0 - vignette_strength * normalized_dist**2

    # Apply vignette to RGB channels only
    vignette_3 = vignette[:, :, np.newaxis]
    result[:, :, :3] = result[:, :, :3] * vignette_3

    # Clip to valid range
    result[:, :, :3] = np.clip(result[:, :, :3], 0, 255)

    # Preserve alpha
    result[:, :, 3] = image[:, :, 3]

    return result.astype(np.uint8)
