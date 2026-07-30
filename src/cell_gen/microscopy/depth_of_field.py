from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.ndimage import (  # pyright: ignore[reportMissingTypeStubs]  # scipy has no PEP 561 stubs
    binary_erosion,  # pyright: ignore[reportUnknownVariableType]
    gaussian_filter,  # pyright: ignore[reportUnknownVariableType]
)

from cell_gen.config import (
    DOF_SIGMA_BACKGROUND,
    DOF_SIGMA_CYTOPLASM,
    DOF_SIGMA_NUCLEUS,
    DOF_SIGMA_PERIPHERY,
)
from cell_gen.types import UInt8Array

__all__: list[str] = ["apply_depth_of_field_blur"]


def apply_depth_of_field_blur(
    image: UInt8Array,
    nucleus_mask: npt.NDArray[np.bool_],
    cytoplasm_mask: npt.NDArray[np.bool_],
    cell_mask: npt.NDArray[np.bool_] | None = None,
    sigma_nucleus: float = DOF_SIGMA_NUCLEUS,
    sigma_cytoplasm: float = DOF_SIGMA_CYTOPLASM,
    sigma_periphery: float = DOF_SIGMA_PERIPHERY,
) -> UInt8Array:
    """Apply spatially-varying Gaussian blur to simulate shallow depth of field.

    Blur sigma values come from SPEC §8.2. The nucleus is the focus plane.
    The image is RGBA — blur is applied only to RGB channels; alpha is
    preserved unchanged.

    Since scipy.ndimage.gaussian_filter does not accept per-pixel sigma,
    we apply the maximum blur and blend back toward the original based on
    the per-pixel sigma map.

    Args:
        image: RGBA image array (H, W, 4) uint8.
        nucleus_mask: Boolean mask of the nucleus region.
        cytoplasm_mask: Boolean mask of the cytoplasm region (cell minus nucleus).
        cell_mask: Boolean mask of the full cell (nucleus + cytoplasm). If provided,
            a thin periphery band is extracted around the cell boundary and assigned
            sigma_periphery. Defaults to None for backward compatibility.
        sigma_nucleus: Blur sigma for the nucleus (focus plane).
        sigma_cytoplasm: Blur sigma for the cytoplasm.
        sigma_periphery: Blur sigma for the cell periphery / membrane.

    Returns:
        Blurred RGBA image (uint8, same shape as input).
    """
    h, w = image.shape[:2]

    # Compute periphery mask when cell_mask is provided.
    # A thin boundary band (2px erosion) around the cell boundary.
    periphery_mask: npt.NDArray[np.bool_] = np.zeros((h, w), dtype=np.bool_)
    if cell_mask is not None:
        eroded = binary_erosion(cell_mask, iterations=2).astype(np.bool_)
        periphery_mask = cell_mask & ~eroded

    # Compute inner cytoplasm (cytoplasm excluding periphery band).
    cytoplasm_inner_mask = cytoplasm_mask & ~periphery_mask

    # Build per-pixel sigma map: start with background sigma,
    # then layer cytoplasm, nucleus, and periphery.
    sigma_map: npt.NDArray[np.float64] = np.full((h, w), DOF_SIGMA_BACKGROUND, dtype=np.float64)
    sigma_map[cytoplasm_inner_mask] = sigma_cytoplasm
    sigma_map[nucleus_mask] = sigma_nucleus
    sigma_map[periphery_mask] = sigma_periphery

    # Normalize to [0, 1] blend factor
    max_sigma = max(sigma_nucleus, sigma_cytoplasm, sigma_periphery)
    blend = sigma_map / max(max_sigma, 1e-6)
    blend = np.clip(blend, 0.0, 1.0)

    # Apply maximum blur to RGB channels
    blurred = np.empty_like(image)
    for ch in range(3):
        blurred[:, :, ch] = gaussian_filter(
            image[:, :, ch].astype(np.float64), sigma=sigma_periphery
        ).astype(np.uint8)
    blurred[:, :, 3] = image[:, :, 3]  # alpha untouched

    # Blend: original (sigma=0) at low blend, max-blurred at high blend
    blend_3 = blend[:, :, np.newaxis]
    result = (
        (1.0 - blend_3) * image.astype(np.float64) + blend_3 * blurred.astype(np.float64)
    ).astype(np.uint8)
    result[:, :, 3] = image[:, :, 3]  # alpha untouched
    return result
