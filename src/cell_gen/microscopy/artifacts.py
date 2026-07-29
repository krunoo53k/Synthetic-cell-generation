from __future__ import annotations

from typing import Final

import numpy as np
import numpy.typing as npt
from scipy.ndimage import convolve, gaussian_filter  # type: ignore[import-untyped]
from scipy.ndimage import shift as ndimage_shift

from cell_gen.config import (
    CHROMATIC_ABERRATION_EDGE_THRESHOLD,
    CHROMATIC_ABERRATION_SHIFT,
    CHROMATIC_ABERRATION_SIGMA,
    DUST_SCRATCH_COUNT_MAX,
    DUST_SCRATCH_COUNT_MIN,
    DUST_SCRATCH_OPACITY_MAX,
    DUST_SCRATCH_OPACITY_MIN,
    DUST_SCRATCH_SIZE_MAX_PX,
    DUST_SCRATCH_SIZE_MIN_PX,
    RESOLUTION_LIMIT_SIGMA,
)
from cell_gen.types import UInt8Array

_SPHERICAL_ABERRATION_CENTER_SIGMA: Final[float] = 0.3
_SPHERICAL_ABERRATION_EDGE_SIGMA: Final[float] = 1.2

__all__: list[str] = [
    "apply_artifacts",
    "apply_chromatic_aberration",
    "apply_dust_and_scratches",
    "apply_resolution_limit",
    "apply_spherical_aberration",
]


def apply_resolution_limit(
    image: UInt8Array,
    sigma: float = RESOLUTION_LIMIT_SIGMA,
) -> UInt8Array:
    """Apply a final mild Gaussian blur to simulate optical resolution limit.

    Per SPEC §8.1: features smaller than 0.2 um should not be sharply
    resolved. At 0.25 um/pixel, this corresponds to sigma = 0.4 px.

    Args:
        image: RGBA image array (H, W, 4) uint8.
        sigma: Gaussian blur sigma in pixels.

    Returns:
        Blurred RGBA image (uint8, same shape).
    """
    result = np.empty_like(image)
    for ch in range(3):
        result[:, :, ch] = gaussian_filter(image[:, :, ch].astype(np.float64), sigma=sigma).astype(
            np.uint8
        )
    result[:, :, 3] = image[:, :, 3]  # alpha untouched
    return result


def apply_chromatic_aberration(
    image: UInt8Array,
    shift: float = CHROMATIC_ABERRATION_SHIFT,
    sigma: float = CHROMATIC_ABERRATION_SIGMA,
) -> UInt8Array:
    """Apply chromatic aberration at high-contrast edges.

    Per SPEC §8.4: R channel shifted +0.5 px right, B channel shifted
    -0.5 px left. Applied only at high-contrast edges using a Sobel
    edge mask to avoid colour fringing in flat regions.

    Args:
        image: RGBA image array (H, W, 4) uint8.
        shift: Shift amount in pixels (0.5 per SPEC).
        sigma: Sigma for edge detection smoothing.

    Returns:
        RGBA image with chromatic aberration applied (uint8).
    """
    # Compute luminance for edge detection
    luminance = (
        0.299 * image[:, :, 0].astype(np.float64)
        + 0.587 * image[:, :, 1].astype(np.float64)
        + 0.114 * image[:, :, 2].astype(np.float64)
    )

    # Smooth then compute edge magnitude via Sobel convolution
    smoothed = gaussian_filter(luminance, sigma=sigma)
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
    gx = convolve(smoothed, sobel_x, mode="reflect")
    gy = convolve(smoothed, sobel_y, mode="reflect")
    edge_mag = np.sqrt(gx**2 + gy**2)

    # Threshold: only apply at edges above configured fraction of max edge magnitude
    threshold = edge_mag.max() * CHROMATIC_ABERRATION_EDGE_THRESHOLD
    edge_mask = edge_mag > threshold

    # Shift R channel right, B channel left using interpolation for sub-pixel accuracy
    r = image[:, :, 0].astype(np.float64)
    b = image[:, :, 2].astype(np.float64)

    r_shifted = ndimage_shift(r, shift=shift, order=1, mode="reflect")
    b_shifted = ndimage_shift(b, shift=-shift, order=1, mode="reflect")

    # Blend shifted channels only at edges
    result = image.copy()
    result[:, :, 0] = np.where(edge_mask, r_shifted, r).astype(np.uint8)
    result[:, :, 2] = np.where(edge_mask, b_shifted, b).astype(np.uint8)

    return result


def apply_spherical_aberration(
    image: UInt8Array,
    centre_sigma: float | None = None,
    edge_sigma: float | None = None,
) -> UInt8Array:
    """Apply spherical aberration: increasing blur toward image edges.

    Per SPEC §8.4: quadratic radial model where sigma increases with the
    square of normalised distance from image centre.

    Args:
        image: RGBA image array (H, W, 4) uint8.
        centre_sigma: Base blur sigma at image centre. Defaults to
            _SPHERICAL_ABERRATION_CENTER_SIGMA.
        edge_sigma: Blur sigma at image edges. Defaults to
            _SPHERICAL_ABERRATION_EDGE_SIGMA.

    Returns:
        RGBA image with spherical aberration applied (uint8).
    """
    if centre_sigma is None:
        centre_sigma = _SPHERICAL_ABERRATION_CENTER_SIGMA
    if edge_sigma is None:
        edge_sigma = _SPHERICAL_ABERRATION_EDGE_SIGMA

    if edge_sigma <= centre_sigma:
        return image.copy()

    h, w = image.shape[:2]
    cx, cy = w / 2, h / 2

    y_idx = np.arange(h, dtype=np.float64)[:, np.newaxis]
    x_idx = np.arange(w, dtype=np.float64)[np.newaxis, :]
    dist = np.sqrt((x_idx - cx) ** 2 + (y_idx - cy) ** 2)
    max_dist = np.sqrt(cx**2 + cy**2)
    normalised_dist = dist / max(max_dist, 1.0)

    sigma_map = centre_sigma + (edge_sigma - centre_sigma) * normalised_dist**2

    blend = (sigma_map - centre_sigma) / (edge_sigma - centre_sigma)
    blend = np.clip(blend, 0.0, 1.0)

    blurred = np.empty_like(image)
    for ch in range(3):
        blurred[:, :, ch] = gaussian_filter(
            image[:, :, ch].astype(np.float64),
            sigma=edge_sigma,
        ).astype(np.uint8)
    blurred[:, :, 3] = image[:, :, 3]

    blend_3 = blend[:, :, np.newaxis]
    result = (
        (1.0 - blend_3) * image.astype(np.float64) + blend_3 * blurred.astype(np.float64)
    ).astype(np.uint8)
    result[:, :, 3] = image[:, :, 3]
    return result


def apply_dust_and_scratches(
    image: UInt8Array,
    count: int | None = None,
    rng: np.random.Generator | None = None,
) -> UInt8Array:
    """Add random dark pixels or short lines to simulate dust/scratches.

    Per SPEC §8.4: 5-15 random dark pixels or short lines;
    size 1-3 px; colour (0, 0, 0); opacity 0.5-1.0.

    Args:
        image: RGBA image array (H, W, 4) uint8.
        count: Number of dust/scratch marks. Defaults to random in [5, 15].
        rng: Random number generator.

    Returns:
        RGBA image with dust/scratches overlaid (uint8).
    """
    if rng is None:
        rng = np.random.default_rng(42)
    if count is None:
        count = int(rng.integers(DUST_SCRATCH_COUNT_MIN, DUST_SCRATCH_COUNT_MAX + 1))

    h, w = image.shape[:2]
    result = image.copy()

    for _ in range(count):
        cx = int(rng.integers(0, w))  # pyright: ignore[reportUnknownArgumentType]
        cy = int(rng.integers(0, h))  # pyright: ignore[reportUnknownArgumentType]
        size = int(rng.integers(DUST_SCRATCH_SIZE_MIN_PX, DUST_SCRATCH_SIZE_MAX_PX + 1))
        opacity = float(rng.uniform(DUST_SCRATCH_OPACITY_MIN, DUST_SCRATCH_OPACITY_MAX))

        # Randomly choose: dot or short line
        is_line = rng.random() > 0.5
        if is_line:
            angle = float(rng.integers(0, 4)) * np.pi / 2  # horizontal, vertical, or diagonal
            for d in range(size * 2):
                dx = int(d * np.cos(angle))
                dy = int(d * np.sin(angle))
                px, py = cx + dx, cy + dy
                if 0 <= px < w and 0 <= py < h:
                    result[py, px, 0] = max(0, int(result[py, px, 0] * (1 - opacity)))
                    result[py, px, 1] = max(0, int(result[py, px, 1] * (1 - opacity)))
                    result[py, px, 2] = max(0, int(result[py, px, 2] * (1 - opacity)))
        else:
            for dy in range(-size, size + 1):
                for dx in range(-size, size + 1):
                    if dx**2 + dy**2 <= size**2:
                        px, py = cx + dx, cy + dy
                        if 0 <= px < w and 0 <= py < h:
                            result[py, px, 0] = max(0, int(result[py, px, 0] * (1 - opacity)))
                            result[py, px, 1] = max(0, int(result[py, px, 1] * (1 - opacity)))
                            result[py, px, 2] = max(0, int(result[py, px, 2] * (1 - opacity)))

    return result


def apply_artifacts(
    image: UInt8Array,
    nucleus_mask: npt.NDArray[np.bool_] | None = None,
    cytoplasm_mask: npt.NDArray[np.bool_] | None = None,
    rng: np.random.Generator | None = None,
) -> UInt8Array:
    """Apply all microscopy optical artifacts in order.

    Pipeline: resolution limit → chromatic aberration →
    spherical aberration → dust/scratches.

    Args:
        image: RGBA image array (H, W, 4) uint8.
        nucleus_mask: Optional nucleus mask (used for reference).
        cytoplasm_mask: Optional cytoplasm mask (used for reference).
        rng: Random number generator for dust/scratches.

    Returns:
        RGBA image with all artifacts applied (uint8).
    """
    result = apply_resolution_limit(image)
    result = apply_chromatic_aberration(result)
    result = apply_spherical_aberration(result)
    result = apply_dust_and_scratches(result, rng=rng)
    return result
