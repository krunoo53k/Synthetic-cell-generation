from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.ndimage import (
    zoom,  # pyright: ignore[reportMissingImports, reportUnknownVariableType]  # scipy has no PEP 561 stubs
)

from cell_gen.config import CHROMATIN_PARAMS
from cell_gen.types import BoolArray, UInt8Array, WBCType

__all__: list[str] = ["generate_chromatin_texture"]


def generate_chromatin_texture(
    nucleus_mask: BoolArray,
    wbc_type: WBCType,
    rng: np.random.Generator,
) -> UInt8Array:
    """Generate chromatin texture within a nucleus mask.

    Chromatin is rendered using layered fractal noise at three spatial scales,
    combined and thresholded to produce a two-tone dark/light map.

    Args:
        nucleus_mask: Boolean mask of the nucleus region.
        wbc_type: Type of white blood cell.
        rng: Random number generator.

    Returns:
        (H, W, 4) uint8 RGBA image. Pixels outside the nucleus mask have
        alpha=0; inside the nucleus, alpha=255.
    """
    params = CHROMATIN_PARAMS[wbc_type]
    h, w = nucleus_mask.shape

    # Find nucleus bounding box to generate noise at appropriate scale
    coords = np.argwhere(nucleus_mask)
    if len(coords) == 0:
        return np.zeros((h, w, 4), dtype=np.uint8)

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    nuc_h = y_max - y_min + 1
    nuc_w = x_max - x_min + 1

    # Generate chromatin at nucleus bounding box size
    noise1 = _fractal_noise_layer(nuc_h, nuc_w, params.scale1, params.octaves1, rng)
    noise2 = _fractal_noise_layer(nuc_h, nuc_w, params.scale2, params.octaves2, rng)
    noise3 = _fractal_noise_layer(nuc_h, nuc_w, params.scale3, params.octaves3, rng)

    # Combine with per-type weights
    combined = params.weight1 * noise1 + params.weight2 * noise2 + params.weight3 * noise3

    # Normalise to [0, 1]
    c_min, c_max = combined.min(), combined.max()
    combined = (combined - c_min) / (c_max - c_min) if c_max > c_min else np.zeros_like(combined)

    # Threshold: above → dark (chromatin), below → light (parachromatin)
    dark = np.array(params.color_dark, dtype=np.uint8)
    light = np.array(params.color_light, dtype=np.uint8)

    chromatin = np.zeros((nuc_h, nuc_w, 4), dtype=np.uint8)
    mask_dark = combined > params.threshold
    for ch in range(3):
        chromatin[:, :, ch] = np.where(mask_dark, dark[ch], light[ch])
    chromatin[:, :, 3] = 255  # fully opaque inside nucleus

    # Place chromatin into full-size result
    result = np.zeros((h, w, 4), dtype=np.uint8)
    result[y_min : y_max + 1, x_min : x_max + 1] = chromatin

    # Clear RGB and alpha outside nucleus (chromatin fills bounding box,
    # but C-shape nuclei have empty corners that must not leak color)
    result[~nucleus_mask] = 0

    return result


def _fractal_noise_layer(
    height: int,
    width: int,
    scale: float,
    octaves: int,
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    """Generate a single layer of fractal noise at a given scale.

    Uses random-value interpolation (bilinear via scipy.zoom) at multiple
    octaves to produce a fractal Brownian motion approximation.

    Args:
        height: Image height in pixels.
        width: Image width in pixels.
        scale: Spatial scale (larger = coarser features).
        octaves: Number of fractal octaves.
        rng: Random number generator.

    Returns:
        Noise array with values in [0, 1].
    """
    noise = np.zeros((height, width), dtype=np.float64)
    amplitude = 1.0
    persistence = 0.5

    for octave in range(octaves):
        # Grid resolution decreases by factor of 2 each octave
        grid_dim = max(2, round(min(height, width) * scale / (2**octave)))
        coarse = rng.standard_normal((grid_dim, grid_dim))  # pyright: ignore[reportUnknownArgumentType]

        # Zoom up to full image size using cubic interpolation
        # Use separate zoom factors for each dimension to handle rectangular regions
        zoom_y = height / grid_dim
        zoom_x = width / grid_dim
        zoomed = zoom(coarse, (zoom_y, zoom_x), order=3)  # pyright: ignore[reportUnknownArgumentType,reportUnknownMemberType,reportUnknownVariableType]
        zoomed = np.asarray(zoomed, dtype=np.float64)  # pyright: ignore[reportUnknownArgumentType]

        # Crop to exact size (zoom can overshoot by 1 px)
        zoomed = zoomed[:height, :width]  # pyright: ignore[reportUnknownMemberType]

        noise += amplitude * zoomed  # pyright: ignore[reportOperatorIssue]
        amplitude *= persistence

    # Normalise to [0, 1]
    n_min: float = float(noise.min())  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
    n_max: float = float(noise.max())  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
    noise = (noise - n_min) / (n_max - n_min) if n_max > n_min else np.zeros_like(noise)  # pyright: ignore[reportUnknownMemberType,reportOperatorIssue,reportUnknownArgumentType]

    return noise  # pyright: ignore[reportUnknownVariableType]
