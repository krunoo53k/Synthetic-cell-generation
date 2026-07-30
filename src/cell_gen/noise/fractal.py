from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

__all__: list[str] = ["generate_fractal_noise_2d"]


def generate_fractal_noise_2d(
    shape: tuple[int, int],
    res: tuple[int, int] = (1, 1),
    octaves: int = 1,
    persistence: float = 0.5,
    lacunarity: int = 2,
    rng: np.random.Generator | None = None,
) -> npt.NDArray[np.floating[Any]]:
    """Generate 2D fractal Perlin noise via the perlin_numpy adapter.

    This is the single internal adapter for the perlin_numpy dependency.
    All callers in cell_gen should import from this module rather than
    importing perlin_numpy directly.

    Args:
        shape: Output array shape (height, width).
        res: Number of noise periods along each axis.
        octaves: Number of noise octaves to layer.
        persistence: Amplitude decay per octave.
        lacunarity: Frequency multiplier per octave.
        rng: Random number generator. If None, uses seed 0.

    Returns:
        Noise array of shape (height, width) with values in [0, 1].
    """
    # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]
    from perlin_numpy import (
        generate_fractal_noise_2d as _perlin_gen,  # type: ignore[import-not-found]
    )

    if rng is None:
        rng = np.random.default_rng(0)

    noise = _perlin_gen(
        shape=shape,
        res=res,
        octaves=octaves,
        persistence=persistence,
        lacunarity=lacunarity,
        rng=rng,
    )
    return noise  # type: ignore[return-value]
