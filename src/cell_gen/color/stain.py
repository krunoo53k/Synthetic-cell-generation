from __future__ import annotations

import numpy as np

from cell_gen.config import (
    DEFAULT_RENDER_SCALE,
    STAIN_NOISE_SIGMA_MAX,
    STAIN_NOISE_SIGMA_MIN,
    STAIN_PRECIPITATE_COLOR,
    STAIN_PRECIPITATE_COUNT_MAX,
    STAIN_PRECIPITATE_COUNT_MIN,
    STAIN_PRECIPITATE_OPACITY_MAX,
    STAIN_PRECIPITATE_OPACITY_MIN,
    STAIN_PRECIPITATE_SIZE_PX_MAX,
    STAIN_PRECIPITATE_SIZE_UM_MAX,
    STAIN_PRECIPITATE_SIZE_UM_MIN,
    UNEVEN_STAIN_BRIGHTNESS_VAR,
)
from cell_gen.types import RGB, RenderScale, UInt8Array


def _precipitate_radius_px(radius_um: float, render_scale: RenderScale) -> int:
    """Convert a precipitate radius in um to a pixel-clamped radius.

    Real stain precipitate is sub-micron dust (SPEC §7.4). The um size range
    assumes the nominal microscope resolution of 0.25 um/px (SPEC §8.1); at
    the presentation render scale the same um size converts to 16-66+ px
    opaque discs (baseline finding X2). The converted radius is clamped to
    STAIN_PRECIPITATE_SIZE_PX_MAX (with a 1 px drawing floor) so specks stay
    in the optical dust/scratches size class (§8.4) at every render scale.
    At high um/px (coarse) renders the conversion already falls at or below
    the ceiling, so precipitate keeps its physical um semantics there.

    Args:
        radius_um: Precipitate radius in micrometres.
        render_scale: Render scale used for the um-to-px conversion.

    Returns:
        Precipitate radius in pixels, clamped to the dust ceiling.
    """
    radius_px = render_scale.to_px(radius_um)
    clamped = min(STAIN_PRECIPITATE_SIZE_PX_MAX, radius_px)
    return max(1, int(clamped))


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
            uniform random in [STAIN_NOISE_SIGMA_MIN, STAIN_NOISE_SIGMA_MAX].

    Returns:
        Noised image (uint8, clipped to [0, 255]).
    """
    if sigma is None:
        sigma = float(rng.uniform(STAIN_NOISE_SIGMA_MIN, STAIN_NOISE_SIGMA_MAX))
    noise = rng.normal(0.0, sigma, (*image.shape[:2], 3)).astype(np.float64)
    result = image.astype(np.float64)
    result[:, :, :3] += noise
    result[:, :, 3] = image[:, :, 3]  # preserve alpha
    return np.clip(result, 0, 255).astype(np.uint8)


def apply_stain_precipitate(
    image: UInt8Array,
    precipitate_color: RGB = STAIN_PRECIPITATE_COLOR,
    count: int | None = None,
    rng: np.random.Generator | None = None,
    render_scale: RenderScale | None = None,
) -> UInt8Array:
    """Add random dark specks to simulate stain precipitate.

    Speck sizes are sampled in um (SPEC §7.4) and converted via the render
    scale, but the converted radius is clamped to a pixel-dust ceiling
    (STAIN_PRECIPITATE_SIZE_PX_MAX) so precipitate never renders as the
    large opaque discs the unclamped um sizes would produce at fine
    presentation render scales (baseline finding X2).

    Args:
        image: Input image array (H, W, 3 or H, W, 4).
        precipitate_color: RGB colour of precipitate specks.
        count: Number of specks. Defaults to uniform random in
            [STAIN_PRECIPITATE_COUNT_MIN, STAIN_PRECIPITATE_COUNT_MAX].
        rng: Random number generator.
        render_scale: Render scale for um-to-px conversion. Defaults to
            0.25 um/px if not provided.

    Returns:
        Image with precipitate specks overlaid.
    """
    if rng is None:
        rng = np.random.default_rng()
    if count is None:
        count = int(rng.integers(STAIN_PRECIPITATE_COUNT_MIN, STAIN_PRECIPITATE_COUNT_MAX + 1))
    if render_scale is None:
        render_scale = DEFAULT_RENDER_SCALE

    h, w = image.shape[:2]
    result = image.copy()
    for _ in range(count):
        cx = int(rng.integers(0, w))  # pyright: ignore[reportUnknownArgumentType]
        cy = int(rng.integers(0, h))  # pyright: ignore[reportUnknownArgumentType]
        radius_um = float(rng.uniform(STAIN_PRECIPITATE_SIZE_UM_MIN, STAIN_PRECIPITATE_SIZE_UM_MAX))
        opacity = float(rng.uniform(STAIN_PRECIPITATE_OPACITY_MIN, STAIN_PRECIPITATE_OPACITY_MAX))
        r_px = _precipitate_radius_px(radius_um, render_scale)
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
    brightness_variation: float = UNEVEN_STAIN_BRIGHTNESS_VAR,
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
