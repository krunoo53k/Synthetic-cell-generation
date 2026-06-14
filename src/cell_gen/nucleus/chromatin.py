from __future__ import annotations

import numpy as np
import numpy.typing as npt

from cell_gen.config import (
    CHROMATIN_LACUNARITY,
    CHROMATIN_OCTAVES,
    CHROMATIN_PERSISTENCE,
    CHROMATIN_THRESHOLD,
)
from cell_gen.types import BoolArray, UInt8Array, WBCType

__all__: list[str] = ["generate_chromatin_texture"]


def generate_chromatin_texture(
    nucleus_mask: BoolArray,
    wbc_type: WBCType,
    rng: np.random.Generator,
) -> UInt8Array:
    """Generate chromatin texture within a nucleus mask.

    Chromatin is rendered as a grayscale texture where denser regions
    are darker. Different cell types have different chromatin patterns.

    Args:
        nucleus_mask: Boolean mask of the nucleus region.
        wbc_type: Type of white blood cell.
        rng: Random number generator.

    Returns:
        Grayscale texture array (same shape as nucleus_mask) with
        values in [0, 255].
    """
    h, w = nucleus_mask.shape
    texture = np.zeros((h, w), dtype=np.float64)

    threshold = CHROMATIN_THRESHOLD.get(wbc_type, 0.5)

    # Generate layered Perlin noise for chromatin pattern
    for octave in range(CHROMATIN_OCTAVES):
        freq = 2 ** (octave + 1)
        seed = int(rng.integers(0, 2**31))  # pyright: ignore[reportUnknownArgumentType]
        noise = _generate_2d_noise(h, w, freq, seed)
        texture = texture + noise * (1 - CHROMATIN_PERSISTENCE) ** octave

    # Apply threshold to create chromatin pattern
    texture = np.clip(texture, 0, 1)
    chromatin = (texture > threshold).astype(np.float64)

    # Apply lacunarity for structural variation
    lacunarity_noise = _generate_2d_noise(h, w, 4, int(rng.integers(0, 2**31)))
    chromatin = chromatin * (1.0 + CHROMATIN_LACUNARITY * (lacunarity_noise - 0.5))

    # Map to grayscale: chromatin = dark (low values), nucleoplasm = light
    result = chromatin * 40 + (1.0 - chromatin) * 180

    # Apply to nucleus mask
    return np.where(nucleus_mask, result.astype(np.uint8), 0)  # pyright: ignore[reportUnknownMemberType]


def _generate_2d_noise(
    height: int,
    width: int,
    frequency: int,
    seed: int,
) -> npt.NDArray[np.float64]:
    """Generate a 2D Perlin noise field.

    Args:
        height: Image height in pixels.
        width: Image width in pixels.
        frequency: Spatial frequency of noise.
        seed: Random seed for noise generation.

    Returns:
        Noise array with values in [0, 1].
    """
    # pyright: ignore[reportMissingTypeStubs]
    from perlin_numpy import generate_fractal_noise_2d  # type: ignore[import-not-found]

    noise = generate_fractal_noise_2d(  # pyright: ignore[reportUnknownVariableType]
        (height, width),
        res=(frequency, frequency),
        octaves=3,
        persistence=0.5,
        lacunarity=2,
        rng=np.random.default_rng(seed),
    )
    return ((noise + 1) / 2).astype(np.float64)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
