from __future__ import annotations

import numpy as np
import numpy.typing as npt

from cell_gen.types import BoolArray, UInt8Array

__all__: list[str] = ["apply_ground_glass_texture"]


def apply_ground_glass_texture(
    image: UInt8Array,
    mask: BoolArray,
    rng: np.random.Generator,
) -> UInt8Array:
    """Apply ground-glass (hazy) texture to the cytoplasm.

    Creates a subtle frosted appearance using low-frequency noise
    with partial transparency.

    Args:
        image: RGB image array.
        mask: Boolean mask of the region to apply texture to.
        rng: Random number generator.

    Returns:
        Image with ground-glass texture applied.
    """
    h, w = image.shape[:2]
    result = image.copy()

    # Generate low-frequency noise
    noise = _generate_gradient_noise(h, w, rng)

    # Apply with partial opacity
    opacity = 0.15
    for y in range(h):
        for x in range(w):
            if mask[y, x]:
                n_val = noise[y, x]
                brighten = int(255 * n_val * opacity)
                for c in range(3):
                    result[y, x, c] = min(255, int(result[y, x, c]) + brighten)

    return result


def _generate_gradient_noise(
    height: int,
    width: int,
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    """Generate smooth gradient noise for ground-glass effect.

    Args:
        height: Image height.
        width: Image width.
        rng: Random number generator.

    Returns:
        Noise array with values in [0, 1].
    """
    noise = np.zeros((height, width), dtype=np.float64)

    # Create smooth gradient using sine waves
    freq1 = rng.uniform(0.3, 1.0)
    freq2 = rng.uniform(0.3, 1.0)
    phase1 = rng.uniform(0, 2 * np.pi)
    phase2 = rng.uniform(0, 2 * np.pi)

    y_idx = np.arange(height)[:, np.newaxis]
    x_idx = np.arange(width)[np.newaxis, :]

    noise = 0.5 + 0.5 * np.sin(freq1 * x_idx / width * 2 * np.pi + phase1) * np.sin(
        freq2 * y_idx / height * 2 * np.pi + phase2
    )

    return noise
