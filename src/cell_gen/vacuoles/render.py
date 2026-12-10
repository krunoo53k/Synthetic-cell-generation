from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
from skimage import (
    draw,  # pyright: ignore[reportMissingImports, reportUnknownVariableType]  # skimage has no type stubs
)

from cell_gen.color.palette import CELL_PALETTE
from cell_gen.config import (
    VACUOLE_COUNT,
    VACUOLE_MEMBRANE_INSET,
    VACUOLE_MEMBRANE_LOBE_COUNT_MAX,
    VACUOLE_MEMBRANE_LOBE_COUNT_MIN,
    VACUOLE_MEMBRANE_WOBBLE_MAX,
    VACUOLE_MEMBRANE_WOBBLE_MIN,
    VACUOLE_RADIUS_UM,
)
from cell_gen.types import RGB, BoolArray, RenderScale, WBCType

__all__: list[str] = ["Vacuole", "generate_vacuoles", "render_vacuoles"]

# Periphery bias: 60% of vacuoles placed in outer third of cytoplasm
_PERIPHERY_BIAS: Final[float] = 0.6
# Membrane outline width in pixels — per SPEC §6 ("0.5 px, slightly
# darker than cytoplasm").
_VACUOLE_OUTLINE_PX: Final[float] = 0.5


@dataclass
class Vacuole:
    """Specification for a single vacuole.

    Attributes:
        x: X coordinate in pixels (center).
        y: Y coordinate in pixels (center).
        radius: Major axis radius in pixels.
        aspect: Aspect ratio (minor/major), range [0.8, 1.2].
        angle: Orientation of the ellipse/wobble frame in radians.
        wobble_amplitude: Radial membrane irregularity as a fraction of
            the local ellipse radius (SPEC §6: vacuoles are irregular,
            membrane-bound vesicles, not perfect circles). 0.0 renders
            the legacy perfect ellipse.
        wobble_frequency: Integer number of wobble lobes around the
            membrane (>= 2).
        wobble_phase: Phase offset of the wobble sine in radians.
    """

    x: float
    y: float
    radius: float
    aspect: float
    angle: float = 0.0
    wobble_amplitude: float = 0.0
    wobble_frequency: int = 3
    wobble_phase: float = 0.0


def generate_vacuoles(
    cytoplasm_mask: BoolArray,
    nucleus_mask: BoolArray,
    wbc_type: WBCType,
    render_scale: RenderScale,
    rng: np.random.Generator,
) -> list[Vacuole]:
    """Generate vacuole specifications within the cytoplasm.

    Vacuoles are placed with a periphery bias: 60% are positioned in the
    outer third of the cytoplasm (far from the nucleus), and 40% are
    uniformly distributed across the full cytoplasm region. This matches
    the biological observation that monocyte vacuoles tend to form near
    the cell periphery.

    Each vacuole is constrained to:
    - Lie fully inside the cytoplasm mask (entire ellipse within cytoplasm).
    - Not overlap the nucleus (entire ellipse outside nucleus).
    - Not overlap other placed vacuoles.

    Args:
        cytoplasm_mask: Boolean mask of the cytoplasm region.
        nucleus_mask: Boolean mask of the nucleus region (excluded).
        wbc_type: Type of white blood cell.
        render_scale: Render scale for pixel-to-micrometer conversion.
        rng: Parent random-number generator. This function never consumes
            the parent's bit stream (see Randomness contract below); it
            only spawns one isolated child generator from it.

    Returns:
        A list of Vacuole dataclasses with pixel coordinates, radii,
        and aspect ratios.

    Randomness contract (stream isolation):
        Every draw in this function — vacuole count, placement
        rejection sampling, and membrane wobble parameters — is taken
        from a spawned child generator (``rng.spawn(1)``), never from
        the caller's stream. ``Generator.spawn`` derives children from
        the parent's seeding entropy and does not advance the parent's
        bit stream, so adding, removing, or changing vacuoles cannot
        shift the realisation of any other pipeline stage that shares
        the parent rng (granule placement and colour jitter, RBC
        placement, global stain/noise/artifact passes). Determinism is
        preserved: the same parent rng (same seed and same call
        history) spawns the same child, yielding identical vacuole
        lists including per-vacuole wobble parameters. The spawn slot
        is consumed unconditionally — before the early returns below —
        so the number of slots depends only on the number of calls,
        never on the vacuole count or configuration.
    """
    # Isolated child stream — see the Randomness contract above.
    vac_rng: np.random.Generator = rng.spawn(1)[0]

    vacuole_range = VACUOLE_COUNT.get(wbc_type, (0, 0))
    if vacuole_range[1] == 0:
        return []

    count = int(vac_rng.integers(vacuole_range[0], vacuole_range[1] + 1))
    if count == 0:
        return []

    radius_um_range = VACUOLE_RADIUS_UM.get(wbc_type, (1.0, 3.0))
    radius_px_min = render_scale.to_px(radius_um_range[0])  # config stores RADIUS, not diameter
    radius_px_max = render_scale.to_px(radius_um_range[1])
    radius_px_min = max(2.0, radius_px_min)
    radius_px_max = max(radius_px_min + 2.0, radius_px_max)

    # Valid region: cytoplasm excluding nucleus
    valid_region = cytoplasm_mask & ~nucleus_mask
    h, w = valid_region.shape

    # Get valid cytoplasm pixel coordinates for sampling
    valid_pixels: npt.NDArray[np.intp] = np.argwhere(valid_region)
    if len(valid_pixels) == 0:
        return []

    # Compute nucleus centre for periphery bias
    nucleus_centre = _compute_nucleus_centre(nucleus_mask)
    if nucleus_centre is None:
        nucleus_centre = (float(w) / 2.0, float(h) / 2.0)

    # Classify pixels by distance from nucleus centre for periphery bias
    distances = np.sqrt(
        (valid_pixels[:, 1] - nucleus_centre[0]) ** 2
        + (valid_pixels[:, 0] - nucleus_centre[1]) ** 2
    )
    max_dist = float(np.max(distances)) if len(distances) > 0 else 1.0
    periphery_threshold = max_dist * 0.667  # outer third
    periphery_mask = distances > periphery_threshold

    periphery_indices: npt.NDArray[np.intp] = np.where(periphery_mask)[0]

    # Track placed vacuoles to prevent overlap
    placed_mask: npt.NDArray[np.bool_] = np.zeros((h, w), dtype=np.bool_)

    vacuoles: list[Vacuole] = []
    n_periphery = int(count * _PERIPHERY_BIAS)
    n_random = count - n_periphery

    def _try_place_vacuole(
        candidate_vx: float,
        candidate_vy: float,
        candidate_radius: float,
        candidate_aspect: float,
    ) -> bool:
        """Check if a vacuole at the given position fits without overlap.

        Args:
            candidate_vx: X coordinate of vacuole center.
            candidate_vy: Y coordinate of vacuole center.
            candidate_radius: Major axis radius.
            candidate_aspect: Aspect ratio (minor/major).

        Returns:
            True if the vacuole fits within valid region and doesn't overlap
            with already placed vacuoles.
        """
        rx = int(np.ceil(candidate_radius))
        ry = int(np.ceil(candidate_radius * candidate_aspect))
        cx = round(candidate_vx)
        cy = round(candidate_vy)

        # Check bounds
        if cx - rx < 0 or cx + rx >= w or cy - ry < 0 or cy + ry >= h:
            return False

        # Get ellipse pixel coordinates
        rr, cc = draw.ellipse(cy, cx, ry, rx, shape=(h, w))  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # skimage.draw.ellipse has no type stubs

        # Check that all ellipse pixels are in valid region
        if not np.all(valid_region[rr, cc]):
            return False

        # Check no overlap with placed vacuoles
        if np.any(placed_mask[rr, cc]):
            return False

        # Mark pixels as placed
        placed_mask[rr, cc] = True
        return True

    def _sample_vacuole(
        use_periphery: bool,
        max_attempts: int = 50,
    ) -> Vacuole | None:
        """Sample a single vacuole position with rejection sampling.

        Args:
            use_periphery: If True, prefer periphery pixels for placement.
            max_attempts: Maximum rejection sampling attempts.

        Returns:
            A Vacuole if placement succeeds, None otherwise.
        """
        for _ in range(max_attempts):
            if use_periphery and len(periphery_indices) > 0:
                idx = int(vac_rng.choice(periphery_indices))
            elif len(valid_pixels) > 0:
                idx = int(vac_rng.integers(len(valid_pixels)))
            else:
                break

            vy, vx = valid_pixels[idx]
            radius = float(radius_px_min + vac_rng.uniform(0, radius_px_max - radius_px_min))
            aspect = float(vac_rng.uniform(0.8, 1.2))

            if _try_place_vacuole(float(vx), float(vy), radius, aspect):
                # Irregular, membrane-bound vesicle (SPEC §6): give the
                # vacuole a sinusoidal radial wobble. INSET * (1 +
                # WOBBLE_MAX) <= 1 keeps the wobbled boundary inside the
                # placement ellipse validated above.
                wobble_amplitude = float(
                    vac_rng.uniform(
                        VACUOLE_MEMBRANE_WOBBLE_MIN,
                        VACUOLE_MEMBRANE_WOBBLE_MAX,
                    )
                )
                wobble_frequency = int(
                    vac_rng.integers(
                        VACUOLE_MEMBRANE_LOBE_COUNT_MIN,
                        VACUOLE_MEMBRANE_LOBE_COUNT_MAX + 1,
                    )
                )
                wobble_phase = float(vac_rng.uniform(0.0, 2.0 * np.pi))
                return Vacuole(
                    x=float(vx),
                    y=float(vy),
                    radius=radius,
                    aspect=aspect,
                    wobble_amplitude=wobble_amplitude,
                    wobble_frequency=wobble_frequency,
                    wobble_phase=wobble_phase,
                )

        return None

    # Place periphery-biased vacuoles
    for _ in range(n_periphery):
        vacuole = _sample_vacuole(use_periphery=True)
        if vacuole is not None:
            vacuoles.append(vacuole)

    # Place remaining vacuoles
    for _ in range(n_random):
        vacuole = _sample_vacuole(use_periphery=False)
        if vacuole is not None:
            vacuoles.append(vacuole)

    return vacuoles


def render_vacuoles(
    image: npt.NDArray[np.uint8],
    vacuoles: list[Vacuole],
    wbc_type: WBCType,
) -> npt.NDArray[np.uint8]:
    """Render vacuoles onto an image (RGB or RGBA).

    Each vacuole is rendered as an ellipse filled with the vacuole colour
    from the palette, with a thin outline slightly darker than the
    cytoplasm. Vacuoles with wobble_amplitude > 0 are rendered as
    irregular, membrane-bound vesicles (SPEC §6): a sinusoidal radial
    wobble breaks the perfect-ellipse silhouette. Vacuoles are rendered
    opaque so they appear to clear away granule colour beneath them.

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
    outline_colour: RGB = (
        int(cyto_colour[0] * 0.8),
        int(cyto_colour[1] * 0.8),
        int(cyto_colour[2] * 0.8),
    )

    for vac in vacuoles:
        if vac.wobble_amplitude > 0.0:
            # Irregular membrane-bound vesicle (SPEC §6).
            _draw_wobbly_vacuole(result, vac, vacuole_fill, outline_colour, h, w)
            continue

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
    rr, cc = draw.ellipse(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # skimage.draw.ellipse has no type stubs
        cy, cx, ry, rx, shape=(h, w)
    )

    image[rr, cc, 0] = colour[0]
    image[rr, cc, 1] = colour[1]
    image[rr, cc, 2] = colour[2]
    if image.shape[2] >= 4:
        image[rr, cc, 3] = 255  # opaque


def _draw_wobbly_vacuole(
    image: npt.NDArray[np.uint8],
    vac: Vacuole,
    fill_colour: RGB,
    outline_colour: RGB,
    h: int,
    w: int,
) -> None:
    """Draw an irregular, membrane-bound vacuole (SPEC §6).

    The membrane radius at angle phi is

        r(phi) = INSET * (1 + amplitude * sin(freq * (phi - angle) + phase))
                 * r_ellipse(phi)

    where r_ellipse(phi) is the radius of the axis-aligned placement
    ellipse in the direction phi. The INSET factor guarantees
    r(phi) <= r_ellipse(phi) (INSET * (1 + WOBBLE_MAX) <= 1), so the
    rendered shape stays inside the ellipse that generate_vacuoles
    validated against the cytoplasm mask.

    The outer _VACUOLE_OUTLINE_PX ring is drawn in the outline colour
    (slightly darker than the cytoplasm), the interior in the fill colour.

    Args:
        image: RGBA (H, W, 4) or RGB (H, W, 3) image, modified in place.
        vac: Vacuole specification with wobble parameters.
        fill_colour: RGB fill colour for the vacuole interior.
        outline_colour: RGB colour for the membrane outline ring.
        h: Image height.
        w: Image width.
    """
    rx = vac.radius
    ry = vac.radius * vac.aspect
    if rx <= 0.0 or ry <= 0.0:
        return

    centre_x = round(vac.x)
    centre_y = round(vac.y)
    bound = int(np.ceil(rx)) + 2
    x0 = max(0, centre_x - bound)
    x1 = min(w, centre_x + bound + 1)
    y0 = max(0, centre_y - bound)
    y1 = min(h, centre_y + bound + 1)
    if x0 >= x1 or y0 >= y1:
        return

    ys, xs = np.mgrid[y0:y1, x0:x1]
    dx = xs.astype(np.float64) - vac.x
    dy = ys.astype(np.float64) - vac.y
    phi = np.arctan2(dy, dx)
    dist = np.sqrt(dx * dx + dy * dy)

    # Radius of the axis-aligned placement ellipse in direction phi.
    r_ellipse: npt.NDArray[np.float64] = 1.0 / np.sqrt(  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]
        (np.cos(phi) / rx) ** 2 + (np.sin(phi) / ry) ** 2  # pyright: ignore[reportOperatorIssue]
    )
    r_bound: npt.NDArray[np.float64] = (  # pyright: ignore[reportUnknownVariableType]
        VACUOLE_MEMBRANE_INSET  # pyright: ignore[reportOperatorIssue]
        * (
            1.0
            + vac.wobble_amplitude
            * np.sin(  # pyright: ignore[reportUnknownArgumentType]
                vac.wobble_frequency * (phi - vac.angle) + vac.wobble_phase
            )
        )
        * r_ellipse
    )

    outline_mask = (dist >= r_bound - _VACUOLE_OUTLINE_PX) & (dist < r_bound)
    fill_mask = dist < r_bound - _VACUOLE_OUTLINE_PX

    for mask, colour in ((outline_mask, outline_colour), (fill_mask, fill_colour)):
        if not np.any(mask):
            continue
        rows = ys[mask]
        cols = xs[mask]
        image[rows, cols, 0] = colour[0]
        image[rows, cols, 1] = colour[1]
        image[rows, cols, 2] = colour[2]
        if image.shape[2] >= 4:
            image[rows, cols, 3] = 255  # opaque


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
