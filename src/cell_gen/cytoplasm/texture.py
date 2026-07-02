from __future__ import annotations

from typing import Final

import numpy as np
import numpy.typing as npt
from perlin_numpy import (  # pyright: ignore[reportMissingImports]
    generate_fractal_noise_2d,  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]
)

from cell_gen.config import (
    PERLIN_OCTAVES,
    PERLIN_PERSISTENCE,
)
from cell_gen.types import WBCType

__all__: list[str] = ["apply_ground_glass_texture"]

# Ground-glass texture parameters — per SPEC §4.2
# Amplitude: 10-15% RGB variation from base colour
_GROUND_GLASS_AMP_MIN: Final[float] = 0.10
_GROUND_GLASS_AMP_MAX: Final[float] = 0.15

# Per-type noise frequency in "periods per image dimension"
_GROUND_GLASS_PARAMS: Final[dict[WBCType, float]] = {
    WBCType.MONOCYTE: 0.25,  # 25% of image width = moderate frequency
    WBCType.LYMPHOCYTE_SMALL: 0.20,
    WBCType.LYMPHOCYTE_LARGE: 0.20,
}


def apply_ground_glass_texture(
    image: npt.NDArray[np.uint8],
    mask: npt.NDArray[np.bool_],
    wbc_type: WBCType,
    rng: np.random.Generator,
) -> npt.NDArray[np.uint8]:
    """Apply ground-glass (hazy) texture to the cytoplasm.

    Creates a subtle frosted appearance using high-frequency Perlin noise
    with 10-15% amplitude variation from the base colour, as specified
    in SPEC §4.2.

    Args:
        image: RGBA image array.
        mask: Boolean mask of the region to apply texture to.
        wbc_type: Type of white blood cell (determines noise params).
        rng: Random number generator.

    Returns:
        Image with ground-glass texture applied (RGBA preserved).
    """
    h, w = image.shape[:2]
    result = image.copy()

    # Get per-type noise frequency (periods per image dimension)
    freq_fraction = _GROUND_GLASS_PARAMS.get(wbc_type, 0.25)

    # Calculate res (periods of noise along each axis).
    # perlin_numpy requires res to divide shape / lacunarity**(octaves-1).
    # With lacunarity=2, octaves=4: shape must be divisible by 2**3=8.
    max_res = max(1, min(w, h) // 8)
    # Target res based on desired frequency fraction
    target_res_x = max(1, int(w * freq_fraction))
    target_res_y = max(1, int(h * freq_fraction))
    # Clamp to max_res and ensure it divides max_res
    res_x = max(1, min(target_res_x, max_res))
    res_y = max(1, min(target_res_y, max_res))
    # Find largest divisor of max_res that is <= target
    for candidate in range(res_x, 0, -1):
        if max_res % candidate == 0:
            res_x = candidate
            break
    for candidate in range(res_y, 0, -1):
        if max_res % candidate == 0:
            res_y = candidate
            break

    # Generate Perlin noise at the specified spatial frequency
    # pyright: ignore[reportUnknownVariableType] — perlin_numpy has no stubs
    perlin_noise: npt.NDArray[np.floating[np.float64]] = (  # type: ignore[assignment]
        generate_fractal_noise_2d(
            shape=(h, w),
            res=(res_x, res_y),
            octaves=PERLIN_OCTAVES,
            persistence=PERLIN_PERSISTENCE,
            rng=rng,
        )
    )

    # Normalise to [0, 1]
    perlin_min = float(np.min(perlin_noise))  # type: ignore[reportUnknownArgumentType]
    perlin_max = float(np.max(perlin_noise))  # type: ignore[reportUnknownArgumentType]
    if perlin_max > perlin_min:
        perlin_noise = (perlin_noise - perlin_min) / (perlin_max - perlin_min)  # type: ignore[reportOperatorCheck]
    else:
        perlin_noise = np.zeros_like(perlin_noise)  # type: ignore[reportUnknownArgumentType]

    # Amplitude: 10-15% variation
    amp = 0.12  # mid-range of 10-15%
    noise_amp = amp * 255.0

    # Vectorized application to masked pixels only (pyright: ignore[reportUnknownArgumentType])
    mask_coords = np.argwhere(mask)
    if len(mask_coords) > 0:
        offsets = perlin_noise[mask_coords[:, 0], mask_coords[:, 1]]  # type: ignore[index]
        for c in range(3):
            channel = result[mask_coords[:, 0], mask_coords[:, 1], c].astype(  # type: ignore[index]
                np.float64
            )
            new_val = channel + offsets * noise_amp  # type: ignore[operator]
            # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
            clipped = np.clip(np.round(new_val.astype(np.float64)), 0, 255)  # type: ignore[reportUnknownArgumentType]
            result[mask_coords[:, 0], mask_coords[:, 1], c] = clipped.astype(  # type: ignore[index]
                np.uint8
            )

    return result
