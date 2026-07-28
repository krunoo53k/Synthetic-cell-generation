from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
from skimage import draw  # type: ignore[reportUnknownVariableType]

from cell_gen.color.palette import CELL_PALETTE
from cell_gen.config import DEFAULT_RENDER_SCALE, VACUOLE_COUNT, VACUOLE_RADIUS_UM
from cell_gen.types import RGB, BoolArray, RenderScale, WBCType

__all__: list[str] = ["Vacuole", "generate_vacuoles", "render_vacuoles"]

# Periphery bias: 60% of vacuoles placed in outer third of cytoplasm
_PERIPHERY_BIAS: Final[float] = 0.6


@dataclass
class Vacuole:
    """Specification for a single vacuole.

    Attributes:
        x: X coordinate in pixels (center).
        y: Y coordinate in pixels (center).
        radius: Major axis radius in pixels.
        aspect: Aspect ratio (minor/major), range [0.8, 1.2].
    """

    x: float
    y: float
    radius: float
    aspect: float


def generate_vacuoles(
    cytoplasm_mask: BoolArray,
    nucleus_mask: BoolArray,
    wbc_type: WBCType,
    render_scale: RenderScale | None = None,
    rng: np.random.Generator | None = None,
) -> list[Vacuole]:
    """Generate vacuole specifications within the cytoplasm.

    Vacuoles are placed with a periphery bias: 60% are positioned in the
    outer third of the cytoplasm (far from the nucleus), and 40% are
    uniformly distributed across the full cytoplasm region. This matches
    the biological observation that monocyte vacuoles tend to form near
    the cell periphery.

    Args:
        cytoplasm_mask: Boolean mask of the cytoplasm region.
        nucleus_mask: Boolean mask of the nucleus region (excluded).
        wbc_type: Type of white blood cell.
        rng: Random number generator.

    Returns:
        A list of Vacuole dataclasses with pixel coordinates, radii,
        and aspect ratios.
    """
    if render_scale is None:
        render_scale = DEFAULT_RENDER_SCALE

    if rng is None:
        rng = np.random.default_rng(42)

    vacuole_range = VACUOLE_COUNT.get(wbc_type, (0, 0))
    if vacuole_range[1] == 0:
        return []

    count = int(rng.integers(vacuole_range[0], vacuole_range[1] + 1))
    if count == 0:
        return []

    radius_um_range = VACUOLE_RADIUS_UM.get(wbc_type, (1.0, 3.0))
    radius_px_min = render_scale.to_px(radius_um_range[0])  # config stores RADIUS, not diameter
    radius_px_max = render_scale.to_px(radius_um_range[1])
    radius_px_min = max(2.0, radius_px_min)
    radius_px_max = max(radius_px_min + 2.0, radius_px_max)

    # Get valid cytoplasm pixel coordinates
    valid_pixels: npt.NDArray[np.intp] = np.argwhere(cytoplasm_mask & ~nucleus_mask)
    if len(valid_pixels) == 0:
        return []

    # Compute nucleus centre for periphery bias
    nucleus_centre = _compute_nucleus_centre(nucleus_mask)
    if nucleus_centre is None:
        nucleus_centre = (
            float(cytoplasm_mask.shape[1]) / 2.0,
            float(cytoplasm_mask.shape[0]) / 2.0,
        )

    # Classify pixels by distance from nucleus centre
    distances = np.sqrt(
        (valid_pixels[:, 1] - nucleus_centre[0]) ** 2
        + (valid_pixels[:, 0] - nucleus_centre[1]) ** 2
    )
    max_dist = float(np.max(distances)) if len(distances) > 0 else 1.0
    periphery_threshold = max_dist * 0.667  # outer third
    periphery_mask = distances > periphery_threshold

    periphery_indices: npt.NDArray[np.intp] = np.where(periphery_mask)[0]

    vacuoles: list[Vacuole] = []
    n_periphery = int(count * _PERIPHERY_BIAS)
    n_random = count - n_periphery

    for _ in range(n_periphery):
        if len(periphery_indices) > 0:
            idx: int = int(rng.choice(periphery_indices))
        elif len(valid_pixels) > 0:
            idx = int(rng.integers(len(valid_pixels)))
        else:
            break
        vy, vx = valid_pixels[idx]
        radius = float(radius_px_min + rng.uniform(0, radius_px_max - radius_px_min))
        aspect = float(rng.uniform(0.8, 1.2))
        vacuoles.append(Vacuole(x=float(vx), y=float(vy), radius=radius, aspect=aspect))

    for _ in range(n_random):
        if len(valid_pixels) > 0:
            idx = int(rng.integers(len(valid_pixels)))
        else:
            break
        vy, vx = valid_pixels[idx]
        radius = float(radius_px_min + rng.uniform(0, radius_px_max - radius_px_min))
        aspect = float(rng.uniform(0.8, 1.2))
        vacuoles.append(Vacuole(x=float(vx), y=float(vy), radius=radius, aspect=aspect))

    return vacuoles


def render_vacuoles(
    image: npt.NDArray[np.uint8],
    vacuoles: list[Vacuole],
    wbc_type: WBCType,
) -> npt.NDArray[np.uint8]:
    """Render vacuoles onto an image (RGB or RGBA).

    Each vacuole is rendered as an ellipse filled with the vacuole colour
    from the palette, with a thin outline slightly darker than the
    cytoplasm. Vacuoles are rendered opaque so they appear to clear away
    granule colour beneath them.

    Args:
        image: RGB or RGBA image array to render vacuoles onto.
        vacuoles: List of Vacuole specifications from generate_vacuoles.
        wbc_type: Type of white blood cell (for colour lookup).

    Returns:
        Image with vacuoles rendered (same channel count as input).
    """
    if not vacuoles:
        return image

    result = image.copy()
    h, w = result.shape[:2]

    # Vacuole fill colour from palette — per SPEC §6
    vac_type = wbc_type
    if "vacuoles" in CELL_PALETTE.get(vac_type, {}):
        vacuole_fill: RGB = CELL_PALETTE[vac_type]["vacuoles"]
    else:
        vacuole_fill = (240, 230, 220)  # default background colour

    # Outline colour: cytoplasm colour darkened by ~20%
    cyto_colour: RGB = CELL_PALETTE[vac_type]["cytoplasm"]
    outline_colour: RGB = tuple(int(c * 0.8) for c in cyto_colour)  # type: ignore[assignment]

    for vac in vacuoles:
        cx = round(vac.x)
        cy = round(vac.y)
        rx = vac.radius
        ry = vac.radius * vac.aspect

        # Draw 0.5 px outline slightly darker than cytoplasm — per SPEC §6
        outline_rx = int(np.ceil(rx)) + 1
        outline_ry = int(np.ceil(ry)) + 1
        _draw_filled_ellipse(result, cx, cy, outline_rx, outline_ry, outline_colour, h, w)

        # Fill interior with vacuole colour
        _draw_filled_ellipse(result, cx, cy, int(np.ceil(rx)), int(np.ceil(ry)), vacuole_fill, h, w)

    return result


def _draw_filled_ellipse(
    image: npt.NDArray[np.uint8],
    cx: int,
    cy: int,
    rx: int,
    ry: int,
    colour: RGB,
    h: int,
    w: int,
) -> None:
    """Draw a filled ellipse into an RGBA or RGB image at the given position.

    Args:
        image: RGBA (H, W, 4) or RGB (H, W, 3) image, modified in place.
        cx: X coordinate of ellipse centre.
        cy: Y coordinate of ellipse centre.
        rx: X-axis radius in pixels.
        ry: Y-axis radius in pixels.
        colour: RGB fill colour.
        h: Image height.
        w: Image width.
    """
    if rx <= 0 or ry <= 0:
        return

    # skimage.draw.ellipse draws within the full image, centered at (cy, cx)
    rr, cc = draw.ellipse(  # type: ignore[call-arg]
        cy, cx, ry, rx, shape=(h, w)
    )

    image[rr, cc, 0] = colour[0]
    image[rr, cc, 1] = colour[1]
    image[rr, cc, 2] = colour[2]
    if image.shape[2] >= 4:
        image[rr, cc, 3] = 255  # opaque


def _compute_nucleus_centre(
    nucleus_mask: BoolArray,
) -> tuple[float, float] | None:
    """Compute the centroid of the nucleus mask.

    Args:
        nucleus_mask: Boolean mask of the nucleus region.

    Returns:
        (x, y) centre of the nucleus, or None if mask is empty.
    """
    indices: npt.NDArray[np.intp] = np.argwhere(nucleus_mask)
    if len(indices) == 0:
        return None
    # indices is (row, col) = (y, x)
    cy = float(np.mean(indices[:, 0]))
    cx = float(np.mean(indices[:, 1]))
    return (cx, cy)
