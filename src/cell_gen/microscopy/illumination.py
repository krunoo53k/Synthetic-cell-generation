from __future__ import annotations

import numpy as np

from cell_gen.config import (
    CENTRE_BRIGHTNESS_VAR,
    DIRECTIONAL_BIAS_STRENGTH,
    VIGNETTE_STRENGTH,
)
from cell_gen.types import UInt8Array

__all__: list[str] = ["apply_illumination"]


def apply_illumination(
    image: UInt8Array,
    center_x: float | None = None,
    center_y: float | None = None,
    vignette_strength: float = VIGNETTE_STRENGTH,
) -> UInt8Array:
    """Apply illumination effects to simulate microscope lighting.

    Applies three effects per SPEC §8.3:
    1. Vignetting — 8% darker at corners (radial falloff).
    2. Directional bias — top-left ~5% brighter than bottom-right.
    3. Centre-to-edge gradient — centre 3-5% brighter than edges.

    Alpha channel is preserved.

    Args:
        image: RGBA image array (H, W, 4) uint8.
        center_x: X coordinate of light source centre. Defaults to image centre.
        center_y: Y coordinate of light source centre. Defaults to image centre.
        vignette_strength: Strength of vignette (0 = none, 1 = full darkness at edges).

    Returns:
        Image with illumination effects applied (uint8, same shape).
    """
    h, w = image.shape[:2]
    result = image.astype(np.float64)

    cx: float = w / 2 if center_x is None else center_x
    cy: float = h / 2 if center_y is None else center_y

    y_idx = np.arange(h, dtype=np.float64)[:, np.newaxis]
    x_idx = np.arange(w, dtype=np.float64)[np.newaxis, :]

    # --- Effect 1: Vignette (radial falloff) ---
    dist = np.sqrt((x_idx - cx) ** 2 + (y_idx - cy) ** 2)
    max_dist = np.sqrt(cx**2 + cy**2)
    normalized_dist = dist / max(max_dist, 1.0)
    vignette = 1.0 - vignette_strength * normalized_dist**2

    # --- Effect 2: Directional bias (top-left brighter) ---
    # Normalised coordinates: (0,0) = top-left, (1,1) = bottom-right
    nx = x_idx / w
    ny = y_idx / h
    directional = 1.0 + DIRECTIONAL_BIAS_STRENGTH * (1.0 - nx - ny) / 2.0

    # --- Effect 3: Centre-to-edge gradient ---
    centre_grad = 1.0 + CENTRE_BRIGHTNESS_VAR * (1.0 - normalized_dist)

    # Combine all factors
    combined = vignette * directional * centre_grad

    # Apply to RGB channels only
    combined_3 = combined[:, :, np.newaxis]
    result[:, :, :3] = result[:, :, :3] * combined_3

    # Clip to valid range
    result[:, :, :3] = np.clip(result[:, :, :3], 0, 255)

    # Preserve alpha
    result[:, :, 3] = image[:, :, 3]

    return result.astype(np.uint8)
