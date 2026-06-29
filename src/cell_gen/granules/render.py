from __future__ import annotations

from typing import Final

import numpy as np
import numpy.typing as npt
from scipy.ndimage import gaussian_filter  # type: ignore[import-untyped]

from cell_gen.granules.placement import GranulePosition, GranuleType
from cell_gen.types import WBCType

__all__: list[str] = ["render_granules"]

# Rendering mode per granule type — per SPEC §5.2
_RENDER_MODES: Final[dict[GranuleType, str]] = {
    GranuleType.SECONDARY: "noise_overlay",  # neutrophil dust
    GranuleType.PRIMARY: "circle",  # azurophilic
    GranuleType.EOSINOPHIL: "circle",  # eosinophil
    GranuleType.BASOPHIL: "circle",  # basophil
    GranuleType.AZUROPHILIC: "circle",  # LGL
}

# Effects per granule type — per SPEC §5.3
# (has_shadow, has_highlight, has_glow)
_EFFECTS: Final[dict[GranuleType, tuple[bool, bool, bool]]] = {
    GranuleType.SECONDARY: (False, False, False),  # no effects
    GranuleType.PRIMARY: (True, False, False),  # shadow only
    GranuleType.EOSINOPHIL: (True, True, True),  # shadow + highlight + glow
    GranuleType.BASOPHIL: (True, True, False),  # shadow + highlight
    GranuleType.AZUROPHILIC: (True, True, False),  # shadow + highlight
}


def render_granules(
    image: npt.NDArray[np.uint8],
    positions: list[GranulePosition],
    wbc_type: WBCType,
    rng: np.random.Generator,
    nucleus_mask: npt.NDArray[np.bool_] | None = None,
) -> npt.NDArray[np.uint8]:
    """Render granules onto an RGBA image at given positions.

    Renders granules using type-appropriate strategies:
    - Neutrophil secondary: noise overlay for dust-like appearance.
    - Eosinophil: circles with shadow, highlight, and glow.
    - Basophil: circles with shadow and highlight (rendered over nucleus).
    - Primary/azurophilic: circles with shadow.

    Args:
        image: RGBA image array to render granules onto.
        positions: List of granule positions and radii.
        wbc_type: Type of white blood cell.
        rng: Random number generator.
        nucleus_mask: Boolean mask of the nucleus region.
            Required for basophil granules that render over the nucleus.

    Returns:
        Image with granules rendered.
    """
    result = image.copy()

    # Group positions by granule type
    by_type: dict[GranuleType, list[GranulePosition]] = {}
    for pos in positions:
        by_type.setdefault(pos.granule_type, []).append(pos)

    for granule_type, granule_positions in by_type.items():
        mode = _RENDER_MODES.get(granule_type, "circle")
        has_shadow, has_highlight, has_glow = _EFFECTS.get(granule_type, (False, False, False))
        base_color = _get_granule_color(granule_type)

        if mode == "noise_overlay":
            _render_noise_overlay(result, granule_positions, base_color, rng)
        else:
            for pos in granule_positions:
                variation = rng.uniform(-0.15, 0.15)
                color = (
                    max(0, min(255, int(base_color[0] * (1 + variation)))),
                    max(0, min(255, int(base_color[1] * (1 + variation)))),
                    max(0, min(255, int(base_color[2] * (1 + variation)))),
                )
                radius = int(max(1, pos.radius))

                if has_shadow:
                    _render_shadow(result, pos, radius)
                if has_highlight:
                    _render_highlight(result, pos, radius)
                if has_glow:
                    _render_glow(result, pos, radius)

                _render_circle(result, pos, radius, color, nucleus_mask)

    return result


def _get_granule_color(granule_type: GranuleType) -> tuple[int, int, int]:
    """Return the base colour for a granule type."""
    from cell_gen.granules.placement import _GRANULE_COLOURS  # type: ignore[reportPrivateUsage]

    return _GRANULE_COLOURS[granule_type]


def _render_circle(
    image: npt.NDArray[np.uint8],
    pos: GranulePosition,
    radius: int,
    color: tuple[int, int, int],
    nucleus_mask: npt.NDArray[np.bool_] | None,
) -> None:
    """Render a filled circle granule with alpha compositing."""
    h, w = image.shape[:2]
    cx, cy = int(pos.x), int(pos.y)

    # Clamp to image bounds
    y_min = max(0, cy - radius)
    y_max = min(h, cy + radius + 1)
    x_min = max(0, cx - radius)
    x_max = min(w, cx + radius + 1)

    for y in range(y_min, y_max):
        for x in range(x_min, x_max):
            if (x - cx) ** 2 + (y - cy) ** 2 <= radius**2:
                # For basophil: render over nucleus; for others: only cytoplasm
                if (
                    nucleus_mask is not None
                    and pos.granule_type != GranuleType.BASOPHIL
                    and nucleus_mask[y, x]
                ):
                    continue
                # Alpha compositing: src over dst
                src_rgb = np.array(color, dtype=np.float64)
                src_a = 255.0
                dst_rgb = image[y, x, :3].astype(np.float64)
                dst_a = image[y, x, 3].astype(np.float64)
                # Over operator: result = src + dst * (1 - src_alpha)
                result_a = src_a + dst_a * (1.0 - src_a / 255.0)
                result_rgb = src_rgb + dst_rgb * (1.0 - src_a / 255.0)
                # Normalize by result alpha
                result_rgb = np.where(result_a > 0, result_rgb / (result_a / 255.0), result_rgb)
                image[y, x, :3] = np.clip(np.round(result_rgb), 0, 255).astype(np.uint8)
                image[y, x, 3] = min(255, int(result_a))


def _render_noise_overlay(
    image: npt.NDArray[np.uint8],
    positions: list[GranulePosition],
    base_color: tuple[int, int, int],
    rng: np.random.Generator,
) -> None:
    """Render neutrophil secondary granules as a noise overlay.

    Creates a fine dust-like appearance by applying small bright
    pixels across the cytoplasm region, rather than individual circles.
    """
    h, w = image.shape[:2]

    # Collect all granule centres for density estimation
    centres = [(int(pos.x), int(pos.y)) for pos in positions]
    if not centres:
        return

    # Create a density map using Gaussian kernels
    density: npt.NDArray[np.float64] = np.zeros((h, w), dtype=np.float64)
    sigma = 2.0

    for cx, cy in centres:  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
        y_range = np.arange(max(0, cy - 8), min(h, cy + 9))
        x_range = np.arange(max(0, cx - 8), min(w, cx + 9))
        yy, xx = np.meshgrid(y_range, x_range, indexing="ij")
        gaussian = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma**2))
        density[np.ix_(y_range, x_range)] += gaussian  # type: ignore[index]

    # Threshold and apply colour
    threshold = 0.3
    mask = density > threshold

    if np.any(mask):
        coords = np.argwhere(mask)
        for c in range(3):
            channel = image[coords[:, 0], coords[:, 1], c].astype(np.float64)
            # Apply base colour with noise-like variation
            noise = rng.uniform(-0.1, 0.1, size=len(coords))
            blended = channel * 0.5 + base_color[c] * 0.5
            blended += noise * 30
            # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
            clipped = np.clip(np.round(blended), 0, 255)  # type: ignore[reportUnknownArgumentType]
            image[coords[:, 0], coords[:, 1], c] = clipped.astype(np.uint8)  # type: ignore[index]
        # Ensure alpha is opaque in overlay region
        image[coords[:, 0], coords[:, 1], 3] = 255


def _render_shadow(
    image: npt.NDArray[np.uint8],
    pos: GranulePosition,
    radius: int,
) -> None:
    """Render a dark offset shadow 0.5 px to the lower-right of a granule.

    Per SPEC §5.3: slightly darker area offset 0.5 px to lower-right.

    Args:
        image: RGBA image array to render onto.
        pos: Granule position.
        radius: Granule radius in pixels.
    """
    h, w = image.shape[:2]
    cx, cy = int(pos.x), int(pos.y)
    shadow_offset_x = 1  # 0.5 px rounded to 1 px for integer coordinates
    shadow_offset_y = 1

    # Shadow region: slightly larger than granule, offset lower-right
    shadow_radius = int(radius * 1.1)
    for dy in range(-shadow_radius, shadow_radius + 1):
        y = cy + shadow_offset_y + dy
        if y < 0 or y >= h:
            continue
        for dx in range(-shadow_radius, shadow_radius + 1):
            x = cx + shadow_offset_x + dx
            if x < 0 or x >= w:
                continue
            dist = (dx**2 + dy**2) ** 0.5
            if dist <= radius * 0.9:
                shadow_a = 0.2
                current = image[y, x, :3].astype(np.float64)
                dark = current * 0.7
                image[y, x, :3] = np.clip(
                    np.round(current * (1 - shadow_a) + dark * shadow_a),
                    0,
                    255,
                ).astype(np.uint8)


def _render_highlight(
    image: npt.NDArray[np.uint8],
    pos: GranulePosition,
    radius: int,
) -> None:
    """Render a bright highlight on the upper-left portion of a granule."""
    h, w = image.shape[:2]
    cx, cy = int(pos.x), int(pos.y)
    hl_r = int(radius * 0.5)

    # Upper-left quadrant only
    for dy in range(-hl_r, 1):
        y = cy + dy
        if y < 0 or y >= h:
            continue
        for dx in range(-hl_r, 1):
            x = cx + dx
            if x < 0 or x >= w:
                continue
            dist = (dx**2 + dy**2) ** 0.5
            if dist <= hl_r:
                # Brighten by 25% with alpha=0.4
                highlight_a = 0.4
                current = image[y, x, :3].astype(np.float64)
                bright = np.clip(current * 1.25, 0, 255)
                image[y, x, :3] = np.clip(
                    np.round(current * (1 - highlight_a) + bright * highlight_a),
                    0,
                    255,
                ).astype(np.uint8)


def _render_glow(
    image: npt.NDArray[np.uint8],
    pos: GranulePosition,
    radius: int,
) -> None:
    """Render a soft Gaussian blur glow around an eosinophil granule.

    Per SPEC §5.3: slight outward Gaussian blur, radius 1 px, opacity 0.3.

    Args:
        image: RGBA image array to render onto.
        pos: Granule position.
        radius: Granule radius in pixels.
    """
    h, w = image.shape[:2]
    cx, cy = int(pos.x), int(pos.y)
    glow_radius = max(2, int(radius * 1.6))

    # Create a circle mask for the glow region
    glow_mask = np.zeros((h, w), dtype=np.float64)
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    glow_mask[dist <= glow_radius] = 1.0

    # Apply Gaussian blur with sigma=1 for the glow effect
    glow_blur = gaussian_filter(glow_mask, sigma=1.0)

    # Normalize to [0, 1] and apply eosinophil colour at 0.3 opacity
    max_val = glow_blur.max() if glow_blur.max() > 0 else 1.0
    glow_blur /= max_val

    eosin_rgb = np.array([224, 64, 32], dtype=np.float64)
    glow_a = glow_blur * 0.3

    for c in range(3):
        current = image[:, :, c].astype(np.float64)
        blended = current * (1.0 - glow_a) + eosin_rgb[c] * glow_a
        clipped: npt.NDArray[np.uint8] = np.clip(np.round(blended), 0, 255).astype(np.uint8)  # pyright: ignore[reportUnknownMemberType]
        image[:, :, c] = clipped
