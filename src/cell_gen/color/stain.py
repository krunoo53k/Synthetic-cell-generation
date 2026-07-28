from __future__ import annotations

import numpy as np

from cell_gen.types import RGB, RenderScale, UInt8Array

_STAIN_PRECIPITATE_COLOR: RGB = (16, 8, 32)
_GAUSSIAN_NOISE_SIGMA_MIN: float = 5.0
_GAUSSIAN_NOISE_SIGMA_MAX: float = 10.0
_STAIN_PRECIPITATE_COUNT_MIN: int = 5
_STAIN_PRECIPITATE_COUNT_MAX: int = 20
_STAIN_PRECIPITATE_SIZE_UM_MIN: float = 0.5
_STAIN_PRECIPITATE_SIZE_UM_MAX: float = 2.0
_STAIN_PRECIPITATE_OPACITY_MIN: float = 0.3
_STAIN_PRECIPITATE_OPACITY_MAX: float = 0.8
_UNEVEN_STAIN_BRIGHTNESS_VAR: float = 0.05


def apply_gaussian_noise(
    image: UInt8Array,
    rng: np.random.Generator,
    sigma: float | None = None,
) -> UInt8Array:
    """Apply Gaussian colour noise to an image.

    Args:
        image: Input image array (H, W, 3 or H, W, 4) in uint8.
        rng: Random number generator.
        sigma: Noise standard deviation per channel. Defaults to
            uniform random in [_GAUSSIAN_NOISE_SIGMA_MIN, _GAUSSIAN_NOISE_SIGMA_MAX].

    Returns:
        Noised image (uint8, clipped to [0, 255]).
    """
    if sigma is None:
        sigma = float(rng.uniform(_GAUSSIAN_NOISE_SIGMA_MIN, _GAUSSIAN_NOISE_SIGMA_MAX))
    noise = rng.normal(0.0, sigma, (*image.shape[:2], 3)).astype(np.float64)
    result = image.astype(np.float64)
    result[:, :, :3] += noise
    result[:, :, 3] = image[:, :, 3]  # preserve alpha
    return np.clip(result, 0, 255).astype(np.uint8)


def apply_stain_precipitate(
    image: UInt8Array,
    precipitate_color: RGB = _STAIN_PRECIPITATE_COLOR,
    count: int | None = None,
    rng: np.random.Generator | None = None,
    render_scale: RenderScale | None = None,
) -> UInt8Array:
    """Add random dark specks to simulate stain precipitate.

    Args:
        image: Input image array (H, W, 3 or H, W, 4).
        precipitate_color: RGB colour of precipitate specks.
        count: Number of specks. Defaults to uniform random in
            [_STAIN_PRECIPITATE_COUNT_MIN, _STAIN_PRECIPITATE_COUNT_MAX].
        rng: Random number generator.
        render_scale: Render scale for um-to-px conversion. Defaults to
            0.25 um/px if not provided.

    Returns:
        Image with precipitate specks overlaid.
    """
    if rng is None:
        rng = np.random.default_rng()
    if count is None:
        count = int(rng.integers(_STAIN_PRECIPITATE_COUNT_MIN, _STAIN_PRECIPITATE_COUNT_MAX + 1))
    if render_scale is None:
        from cell_gen.config import DEFAULT_RENDER_SCALE

        render_scale = DEFAULT_RENDER_SCALE

    h, w = image.shape[:2]
    result = image.copy()
    for _ in range(count):
        cx = int(rng.integers(0, w))  # pyright: ignore[reportUnknownArgumentType]
        cy = int(rng.integers(0, h))  # pyright: ignore[reportUnknownArgumentType]
        radius_um = float(
            rng.uniform(_STAIN_PRECIPITATE_SIZE_UM_MIN, _STAIN_PRECIPITATE_SIZE_UM_MAX)
        )
        opacity = float(rng.uniform(_STAIN_PRECIPITATE_OPACITY_MIN, _STAIN_PRECIPITATE_OPACITY_MAX))
        r_px = max(1, int(render_scale.to_px(radius_um)))
        y_min = max(0, cy - r_px)
        y_max = min(h, cy + r_px + 1)
        x_min = max(0, cx - r_px)
        x_max = min(w, cx + r_px + 1)
        for y in range(y_min, y_max):
            for x in range(x_min, x_max):
                dist = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5
                if dist <= r_px:
                    # Blend background with precipitate color based on opacity
                    for c in range(3):
                        val = result[y, x, c] * (1.0 - opacity) + precipitate_color[c] * opacity
                        result[y, x, c] = max(0, min(255, int(val)))
    return result


def apply_uneven_staining(
    image: UInt8Array,
    rng: np.random.Generator,
    brightness_variation: float = _UNEVEN_STAIN_BRIGHTNESS_VAR,
) -> UInt8Array:
    """Apply low-frequency brightness gradient to simulate uneven staining.

    Args:
        image: Input image array (H, W, 3 or H, W, 4).
        rng: Random number generator.
        brightness_variation: Maximum brightness variation fraction.

    Returns:
        Image with uneven staining applied.
    """
    h, w = image.shape[:2]
    freq_x = float(rng.uniform(0.5, 2.0))
    freq_y = float(rng.uniform(0.5, 2.0))
    phase_x = float(rng.uniform(0, 2 * np.pi))
    phase_y = float(rng.uniform(0, 2 * np.pi))

    yy, xx = np.ogrid[:h, :w]
    gradient = (
        brightness_variation
        * (
            np.sin(freq_x * xx / w * 2 * np.pi + phase_x)
            + np.sin(freq_y * yy / h * 2 * np.pi + phase_y)
        )
        / 2.0
    )

    result = image.astype(np.float64)
    result[:, :, :3] = result[:, :, :3] * (1.0 + gradient[:, :, np.newaxis])
    result[:, :, 3] = image[:, :, 3]  # preserve alpha
    return np.clip(result, 0, 255).astype(np.uint8)
