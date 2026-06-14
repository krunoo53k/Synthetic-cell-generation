from __future__ import annotations

import numpy as np
import numpy.typing as npt

# pyright: ignore[reportMissingTypeStubs]
from perlin_numpy import generate_fractal_noise_2d  # type: ignore[import-not-found]

__all__: list[str] = ["generate_perlin_noise"]


def generate_perlin_noise(
    theta: npt.NDArray[np.float64],
    amplitude: float,
    octaves: int,
    persistence: float,
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    """Generate Perlin noise perturbation along a 1D angular domain.

    Args:
        theta: Array of angle values (0 to 2*pi).
        amplitude: Noise amplitude multiplier.
        octaves: Number of noise octaves.
        persistence: Amplitude decay per octave.
        rng: Random number generator.

    Returns:
        Noise values (same shape as theta).
    """
    n_points: int = len(theta)
    noise: npt.NDArray[np.float64] = np.zeros(n_points, dtype=np.float64)

    for octave in range(octaves):
        freq = 2**octave
        octave_noise = generate_fractal_noise_2d(  # pyright: ignore[reportUnknownVariableType]
            (n_points, 1),
            res=(freq, 1),
            octaves=1,
            persistence=persistence,
            lacunarity=2,
            rng=rng,
        )
        noise = noise + octave_noise[:, 0] * amplitude * (1 - persistence) ** octave  # pyright: ignore[reportUnknownVariableType]

    total_amplitude = amplitude * (1 - persistence) ** (octaves - 1)
    if total_amplitude > 0:
        noise = noise / total_amplitude  # pyright: ignore[reportUnknownVariableType]

    return noise  # pyright: ignore[reportUnknownVariableType]
