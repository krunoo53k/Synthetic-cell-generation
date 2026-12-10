from __future__ import annotations

from typing import Any, Final

import numpy as np
import numpy.typing as npt

from cell_gen.config import (
    PERLIN_OCTAVES,
    PERLIN_PERSISTENCE,
)
from cell_gen.noise.fractal import generate_fractal_noise_2d
from cell_gen.types import WBCType

__all__: list[str] = ["apply_ground_glass_texture"]

# Ground-glass texture parameters — per SPEC §4.2
# Amplitude: 10-15% RGB variation from base colour
_GROUND_GLASS_AMP_MIN: Final[float] = 0.10
_GROUND_GLASS_AMP_MAX: Final[float] = 0.15
# The fractal noise is standardised (zero mean, unit sigma) before use.
# Min-max normalisation lets a few extreme samples stretch the range and
# compresses the visible mottling into a few levels; with sigma scaling
# the offset distribution has a well-defined contrast. SIGMA_FRACTION is
# calibrated so the 1-sigma pixel variation lands inside the SPEC §4.2
# band ("10-15% RGB variation from base colour", uniform fine
# granularity): 0.70 x amplitude x 255 = 17.9-26.8 levels, which is
# 9.9-14.8% of the monocyte cytoplasm base (~181). Offsets are zero-mean,
# so the texture adds no brightness shift to the cytoplasm.
_GROUND_GLASS_SIGMA_FRACTION: Final[float] = 0.70
# Clip the standardised noise at +/- this many sigma to bound outliers.
_GROUND_GLASS_CLIP_SIGMAS: Final[float] = 2.5

# Per-type noise frequency in "periods per image dimension"
_GROUND_GLASS_PARAMS: Final[dict[WBCType, float]] = {
    WBCType.MONOCYTE: 0.25,  # 25% of image width = moderate frequency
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
    if wbc_type != WBCType.MONOCYTE:
        return image

    h, w = image.shape[:2]
    result = image.copy()

    # Get per-type noise frequency (periods per image dimension)
    freq_fraction = _GROUND_GLASS_PARAMS[wbc_type]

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
    perlin_noise: npt.NDArray[np.floating[Any]] = (  # pyright: ignore[reportUnknownVariableType]  # perlin_numpy has no stubs
        generate_fractal_noise_2d(
            shape=(h, w),
            res=(res_x, res_y),
            octaves=PERLIN_OCTAVES,
            persistence=PERLIN_PERSISTENCE,
            rng=rng,
        )
    )

    # Standardise the noise (zero mean, unit sigma). Min-max
    # normalisation stretches the range by a few extreme samples and
    # leaves the typical pixel variation far below the SPEC amplitude.
    noise_mean = float(np.mean(perlin_noise))  # pyright: ignore[reportUnknownArgumentType]  # numpy mean on unknown-typed array
    noise_std = float(np.std(perlin_noise))  # pyright: ignore[reportUnknownArgumentType]  # numpy std on unknown-typed array
    if noise_std > 1e-9:
        standardised: npt.NDArray[np.float64] = (  # pyright: ignore[reportOperatorIssue]
            ((perlin_noise - noise_mean) / noise_std).astype(np.float64)  # pyright: ignore[reportUnknownArgumentType]  # numpy arithmetic on unknown-typed array
        )
    else:
        standardised = np.zeros_like(perlin_noise, dtype=np.float64)

    # Amplitude: 10-15% RGB variation from base colour (SPEC §4.2).
    # The standardised noise is scaled so that its 1-sigma variation
    # equals SIGMA_FRACTION of the amplitude, clipped at CLIP_SIGMAS.
    amp = float(rng.uniform(_GROUND_GLASS_AMP_MIN, _GROUND_GLASS_AMP_MAX))
    sigma_levels = amp * 255.0 * _GROUND_GLASS_SIGMA_FRACTION
    standardised = np.clip(  # pyright: ignore[reportUnknownArgumentType]  # numpy clip on unknown-typed array
        standardised,
        -_GROUND_GLASS_CLIP_SIGMAS,
        _GROUND_GLASS_CLIP_SIGMAS,
    )
    offsets = standardised * sigma_levels  # pyright: ignore[reportOperatorIssue]  # numpy arithmetic on unknown-typed array

    # Vectorized application to masked pixels only (pyright: ignore[reportUnknownArgumentType])
    mask_coords = np.argwhere(mask)
    if len(mask_coords) > 0:
        pixel_offsets = offsets[mask_coords[:, 0], mask_coords[:, 1]]  # pyright: ignore[reportUnknownVariableType]  # indexing on unknown-typed array
        for c in range(3):
            channel = result[mask_coords[:, 0], mask_coords[:, 1], c].astype(  # pyright: ignore[reportUnknownMemberType]  # indexing on unknown-typed array
                np.float64
            )
            new_val = channel + pixel_offsets  # pyright: ignore[reportOperatorIssue]  # numpy arithmetic on unknown-typed array
            clipped: npt.NDArray[np.float64] = np.clip(  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]  # numpy clip on unknown-typed array
                np.round(new_val.astype(np.float64)),
                0,
                255,  # pyright: ignore[reportUnknownArgumentType]  # numpy round on unknown-typed array
            )
            result[mask_coords[:, 0], mask_coords[:, 1], c] = clipped.astype(  # pyright: ignore[reportUnknownMemberType]  # indexing on unknown-typed array
                np.uint8
            )

    return result
