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
# Applied amplitude: mid-range of the 10-15% band, applied as symmetric
# variation around the base colour. SPEC §4.2 specifies variation *from* the
# base colour, so the texture must not systematically brighten the cytoplasm
# (a positive-only offset desaturates and washes out the fill — baseline X1).
_GROUND_GLASS_AMP: Final[float] = 0.12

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

    # Normalise to [0, 1]
    perlin_min = float(np.min(perlin_noise))  # pyright: ignore[reportUnknownArgumentType]  # numpy min on unknown-typed array
    perlin_max = float(np.max(perlin_noise))  # pyright: ignore[reportUnknownArgumentType]  # numpy max on unknown-typed array
    if perlin_max > perlin_min:
        perlin_noise = (perlin_noise - perlin_min) / (perlin_max - perlin_min)  # pyright: ignore[reportOperatorIssue]  # numpy arithmetic on unknown-typed array
    else:
        perlin_noise = np.zeros_like(perlin_noise)  # pyright: ignore[reportUnknownArgumentType]  # numpy zeros_like on unknown-typed array

    # Amplitude: symmetric 10-15% variation around the base colour. The
    # noise offsets are centred on their own mean so the texture adds no
    # net brightness shift to the cytoplasm.
    noise_amp = _GROUND_GLASS_AMP * 255.0

    # Vectorized application to masked pixels only (pyright: ignore[reportUnknownArgumentType])
    mask_coords = np.argwhere(mask)
    if len(mask_coords) > 0:
        offsets = perlin_noise[mask_coords[:, 0], mask_coords[:, 1]]  # pyright: ignore[reportUnknownVariableType]  # indexing on unknown-typed array
        centred_offsets = offsets - float(offsets.mean())  # pyright: ignore[reportUnknownArgumentType]  # numpy mean on unknown-typed array
        for c in range(3):
            channel = result[mask_coords[:, 0], mask_coords[:, 1], c].astype(  # pyright: ignore[reportUnknownMemberType]  # indexing on unknown-typed array
                np.float64
            )
            new_val = channel + centred_offsets * noise_amp  # pyright: ignore[reportOperatorIssue]  # numpy arithmetic on unknown-typed array
            clipped: npt.NDArray[np.float64] = np.clip(  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]  # numpy clip on unknown-typed array
                np.round(new_val.astype(np.float64)),
                0,
                255,  # pyright: ignore[reportUnknownArgumentType]  # numpy round on unknown-typed array
            )
            result[mask_coords[:, 0], mask_coords[:, 1], c] = clipped.astype(  # pyright: ignore[reportUnknownMemberType]  # indexing on unknown-typed array
                np.uint8
            )

    return result
