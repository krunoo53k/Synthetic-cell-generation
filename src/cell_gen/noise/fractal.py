from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

__all__: list[str] = ["generate_fractal_noise_2d"]


def _padded_geometry(
    shape: tuple[int, int],
    res: tuple[int, int],
    octaves: int,
    lacunarity: int,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Compute a padded shape and res satisfying perlin_numpy's divisibility rules.

    ``perlin_numpy.generate_perlin_noise_2d`` derives its gradient grid with
    integer division (``shape // res``), which only produces correctly sized
    arrays when each shape axis is an exact multiple of the per-octave
    resolution. For fractal noise the highest-frequency octave is the
    binding constraint: ``shape[axis]`` must be a multiple of
    ``res[axis] * lacunarity**(octaves - 1)``. When this does not hold the
    library raises a broadcast ``ValueError`` (e.g. shape (360, 363) with
    res (45, 45) — Finding X3 of the baseline report).

    To make ANY image size work, each axis is padded up to the next
    multiple of ``res[axis] * lacunarity**(octaves - 1)`` and ``res`` is
    rescaled to the nearest divisor that preserves the requested spatial
    frequency (periods per pixel). When no padding is needed the original
    ``res`` is returned unchanged, so existing callers observe
    bit-identical noise.

    Args:
        shape: Requested output shape (height, width).
        res: Requested number of noise periods along each axis.
        octaves: Number of fractal octaves.
        lacunarity: Frequency multiplier per octave.

    Returns:
        Tuple of (padded_shape, padded_res).

    Raises:
        ValueError: If octaves < 1 or any shape/res entry is non-positive.
    """
    if octaves < 1:
        raise ValueError(f"octaves must be >= 1, got {octaves}")
    for dim in shape:
        if dim <= 0:
            raise ValueError(f"shape entries must be positive, got {shape}")
    for r in res:
        if r <= 0:
            raise ValueError(f"res entries must be positive, got {res}")

    f_max = lacunarity ** (octaves - 1)
    padded: list[int] = []
    padded_res: list[int] = []
    for dim, r in zip(shape, res, strict=True):
        group = r * f_max
        k = -(-dim // group)  # ceiling division
        padded_dim = k * group
        padded.append(padded_dim)
        # The rescaled resolution must divide k * r (so that
        # res_padded * f_max divides padded_dim) and should sit as close
        # as possible to the frequency-preserving ideal value.
        ideal = r * padded_dim / dim
        limit = k * r
        candidates = [d for d in range(1, limit + 1) if limit % d == 0]
        padded_res.append(min(candidates, key=lambda d: abs(d - ideal)))
    return (padded[0], padded[1]), (padded_res[0], padded_res[1])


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

    Any output shape is supported: internally the shape is padded to the
    next size satisfying perlin_numpy's per-axis divisibility constraint
    (and res rescaled to preserve the requested spatial frequency), the
    noise is generated on the padded array, and the result is cropped
    back to ``shape``. Shapes that already satisfy the constraint are
    passed through unchanged.

    Args:
        shape: Output array shape (height, width).
        res: Number of noise periods along each axis.
        octaves: Number of noise octaves to layer.
        persistence: Amplitude decay per octave.
        lacunarity: Frequency multiplier per octave.
        rng: Random number generator. If None, uses seed 0.

    Returns:
        Noise array of shape (height, width) with values in [0, 1].

    Raises:
        ValueError: If octaves < 1 or any shape/res entry is non-positive.
    """
    from perlin_numpy import (  # pyright: ignore[reportMissingImports]  # perlin_numpy is optional/conditional
        generate_fractal_noise_2d as _perlin_gen,  # pyright: ignore[reportMissingImports, reportUnknownVariableType]  # perlin_numpy has no type stubs
    )

    if rng is None:
        rng = np.random.default_rng(0)

    padded_shape, padded_res = _padded_geometry(shape, res, octaves, lacunarity)

    noise = _perlin_gen(  # pyright: ignore[reportUnknownVariableType]  # perlin_numpy return type is unknown
        shape=padded_shape,
        res=padded_res,
        octaves=octaves,
        persistence=persistence,
        lacunarity=lacunarity,
        rng=rng,
    )

    h, w = shape
    cropped: npt.NDArray[np.floating[Any]] = np.asarray(noise, dtype=np.float64)[:h, :w]  # pyright: ignore[reportUnknownArgumentType]  # perlin_numpy returns an untyped array
    return cropped
