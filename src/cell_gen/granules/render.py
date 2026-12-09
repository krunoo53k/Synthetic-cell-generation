from __future__ import annotations

from typing import Final

import numpy as np
import numpy.typing as npt
from scipy.ndimage import gaussian_filter  # type: ignore[import-untyped]
from skimage import draw  # type: ignore[import-not-found]

from cell_gen.config import (
    BASOPHIL_GRANULE_NUCLEUS_ATTENUATION,
    BASOPHIL_GRANULE_VEIL_DENSITY,
    BASOPHIL_GRANULE_VEIL_MAX_ALPHA,
)
from cell_gen.granules.placement import GranulePosition, GranuleType
from cell_gen.types import WBCType

__all__: list[str] = ["render_granules"]

# Rendering mode per granule type — per SPEC §5.2
_RENDER_MODES: Final[dict[GranuleType, str]] = {
    GranuleType.SECONDARY: "noise_overlay",  # neutrophil dust
    GranuleType.PRIMARY: "circle",  # azurophilic
    GranuleType.EOSINOPHIL: "circle",  # eosinophil
    # Basophil: fine granules rendered as a soft punctate veil that masks
    # (but does not erase) the nucleus — per SPEC §5.4 as reconciled by
    # the baseline comparison (finding C1).
    GranuleType.BASOPHIL: "soft_veil",
    GranuleType.AZUROPHILIC: "circle",  # LGL
}

# Effects per granule type — per SPEC §5.3
# (has_shadow, has_highlight, has_glow)
# Basophil granules render via the soft-veil path, which ignores per-granule
# shadow/highlight/glow (matte, low-refractility granules — SPEC §5.1); the
# entry is kept for table completeness.
_EFFECTS: Final[dict[GranuleType, tuple[bool, bool, bool]]] = {
    GranuleType.SECONDARY: (False, False, False),  # no effects
    GranuleType.PRIMARY: (True, False, False),  # shadow only
    GranuleType.EOSINOPHIL: (True, True, True),  # shadow + highlight + glow
    GranuleType.BASOPHIL: (True, False, False),  # superseded by soft-veil mode
    GranuleType.AZUROPHILIC: (True, True, False),  # shadow + highlight
}

# Soft-veil kernel internals for basophil granules. Each granule stamps a
# truncated Gaussian density kernel (sigma = radius * sigma fraction, cut off
# at the extent fraction); the accumulated density becomes opacity through a
# saturating curve capped at BASOPHIL_GRANULE_VEIL_MAX_ALPHA. Per-granule
# opacity jitter (uniform in [jitter_min, 1.0]) breaks up uniformity so the
# mass reads as irregular punctate granularity, not stacked discs.
_BASOPHIL_VEIL_SIGMA_FRACTION: Final[float] = 0.65
_BASOPHIL_VEIL_EXTENT_FRACTION: Final[float] = 2.2
_BASOPHIL_VEIL_JITTER_MIN: Final[float] = 0.65
# Alpha values below this contribute a perceptually invisible blend step.
_BASOPHIL_VEIL_ALPHA_EPSILON: Final[float] = 0.004

# Highlight parameters per SPEC section 5.3 — refractile granules have a
# white/light highlight at ~10 o'clock, ~30% of granule diameter,
# opacity 0.3-0.5.
_HIGHLIGHT_DIAMETER_FRACTION: Final[float] = 0.3
_HIGHLIGHT_OFFSET_FRACTION: Final[float] = 0.4
_HIGHLIGHT_OPACITY: Final[float] = 0.45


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
    - Basophil: soft punctate veil that masks (but does not erase) the
      nucleus (SPEC §5.4).
    - Primary/azurophilic: circles with shadow.

    Render order per granule (circle modes): circle (opaque base) →
    shadow → highlight → glow. Shadow and glow never paint over nucleus
    pixels (the nucleus mask is respected by every non-basophil effect),
    so granule overdraw cannot shift nuclear hue.

    Args:
        image: RGBA image array to render granules onto.
        positions: List of granule positions and radii.
        wbc_type: Type of white blood cell.
        rng: Random number generator.
        nucleus_mask: Boolean mask of the nucleus region.
            Basophil granules render over the nucleus (attenuated); all
            other granule bodies and effects skip nucleus pixels.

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
        elif mode == "soft_veil":
            _render_soft_veil(result, granule_positions, base_color, nucleus_mask, rng)
        else:
            for pos in granule_positions:
                variation = rng.uniform(-0.15, 0.15)
                color = (
                    max(0, min(255, int(base_color[0] * (1 + variation)))),
                    max(0, min(255, int(base_color[1] * (1 + variation)))),
                    max(0, min(255, int(base_color[2] * (1 + variation)))),
                )
                radius = int(max(1, pos.radius))

                # Circle first (base), then effects on top
                _render_circle(result, pos, radius, color, nucleus_mask)
                if has_shadow:
                    _render_shadow(result, pos, radius, nucleus_mask=nucleus_mask)
                if has_highlight:
                    _render_highlight(result, pos, radius, nucleus_mask=nucleus_mask)
                if has_glow:
                    _render_glow(result, pos, radius, color, nucleus_mask=nucleus_mask)

    return result


def _get_granule_color(granule_type: GranuleType) -> tuple[int, int, int]:
    """Return the base colour for a granule type."""
    from cell_gen.granules.placement import GRANULE_COLOURS

    return GRANULE_COLOURS[granule_type]


def _render_circle(
    image: npt.NDArray[np.uint8],
    pos: GranulePosition,
    radius: int,
    color: tuple[int, int, int],
    nucleus_mask: npt.NDArray[np.bool_] | None,
) -> None:
    """Render a filled, opaque circle granule.

    Uses skimage.draw.disk for vectorized circle mask generation.
    All circle-mode granule bodies are opaque; basophil translucency is
    handled by the soft-veil path instead.

    Args:
        image: RGBA image array to render onto.
        pos: Granule position.
        radius: Granule radius in pixels.
        color: RGB colour for the granule.
        nucleus_mask: Boolean mask of the nucleus region.
            Granule bodies skip nucleus pixels (only basophil granules
            render over the nucleus, via the soft-veil path).
    """
    rr, cc = draw.disk((int(pos.y), int(pos.x)), radius, shape=image.shape[:2])  # type: ignore[reportUnknownMemberType]

    # Granule bodies render in the cytoplasm only; the nucleus is reserved
    # for basophil granules (soft-veil path).
    if nucleus_mask is not None:
        valid = ~nucleus_mask[rr, cc]
        rr, cc = rr[valid], cc[valid]

    if len(rr) == 0:
        return

    # Opaque fill
    image[rr, cc, :3] = color
    image[rr, cc, 3] = 255


def _render_soft_veil(
    image: npt.NDArray[np.uint8],
    positions: list[GranulePosition],
    colour: tuple[int, int, int],
    nucleus_mask: npt.NDArray[np.bool_] | None,
    rng: np.random.Generator,
) -> None:
    """Render basophil granules as a soft punctate veil (in place).

    Each granule stamps a truncated Gaussian density kernel with a
    per-granule opacity jitter; the accumulated density is mapped to
    opacity through a saturating Beer-Lambert-style curve capped at
    BASOPHIL_GRANULE_VEIL_MAX_ALPHA, so overlapping granules deepen the
    veil smoothly instead of stacking hard-edged discs. Inside the
    nucleus mask the opacity is attenuated by
    BASOPHIL_GRANULE_NUCLEUS_ATTENUATION so the nucleus stays faintly
    discernible beneath the granule curtain (SPEC §5.4) rather than being
    erased by an opaque mass.

    Args:
        image: RGBA image array to render onto (modified in place).
        positions: Basophil granule positions with pixel-space radii.
        colour: RGB base colour of the granules.
        nucleus_mask: Boolean mask of the nucleus region, or None.
        rng: Random number generator (per-granule opacity jitter).
    """
    if not positions:
        return

    h, w = image.shape[:2]
    density = np.zeros((h, w), dtype=np.float32)

    for pos in positions:
        granule_radius = max(0.5, pos.radius)
        sigma = granule_radius * _BASOPHIL_VEIL_SIGMA_FRACTION
        extent = int(np.ceil(granule_radius * _BASOPHIL_VEIL_EXTENT_FRACTION))
        cy, cx = int(pos.y), int(pos.x)

        y0 = max(0, cy - extent)
        y1 = min(h, cy + extent + 1)
        x0 = max(0, cx - extent)
        x1 = min(w, cx + extent + 1)
        if y0 >= y1 or x0 >= x1:
            continue

        yy = np.arange(y0, y1, dtype=np.float32)[:, None] - cy
        xx = np.arange(x0, x1, dtype=np.float32)[None, :] - cx
        kernel = np.exp(-(yy * yy + xx * xx) / (2.0 * sigma * sigma))
        jitter = rng.uniform(_BASOPHIL_VEIL_JITTER_MIN, 1.0)
        density[y0:y1, x0:x1] += kernel * jitter

    alpha = 1.0 - np.exp(-BASOPHIL_GRANULE_VEIL_DENSITY * density.astype(np.float64))
    alpha = np.minimum(alpha, BASOPHIL_GRANULE_VEIL_MAX_ALPHA)
    if nucleus_mask is not None:
        alpha = np.where(nucleus_mask, alpha * BASOPHIL_GRANULE_NUCLEUS_ATTENUATION, alpha)

    rows, cols = np.nonzero(alpha > _BASOPHIL_VEIL_ALPHA_EPSILON)
    if len(rows) == 0:
        return

    alpha_px = alpha[rows, cols, None]
    current = image[rows, cols, :3].astype(np.float64)
    colour_arr = np.array(colour, dtype=np.float64)
    blended = current * (1.0 - alpha_px) + colour_arr[None, :] * alpha_px
    image[rows, cols, :3] = np.clip(np.round(blended), 0, 255).astype(np.uint8)


def _render_noise_overlay(
    image: npt.NDArray[np.uint8],
    positions: list[GranulePosition],
    base_color: tuple[int, int, int],
    rng: np.random.Generator,
) -> None:
    """Render neutrophil secondary granules as a noise overlay.

    Creates a fine dust-like appearance by applying small bright
    pixels across the cytoplasm region, rather than individual circles.

    Uses a localized crop around the granule centres to avoid full-image
    allocation. The crop is sized to include all granule centres plus the
    Gaussian stamp half-size (8 px), ensuring density values match the
    original full-image computation exactly.
    """
    h, w = image.shape[:2]

    # Collect all granule centres for density estimation
    centres = [(int(pos.x), int(pos.y)) for pos in positions]
    if not centres:
        return

    # Compute bounding box around all granule centres with stamp half-size
    # padding. The stamp half-size is 8 px, so this ensures every granule
    # that could influence any pixel in the crop is contained within it.
    stamp_half = 8
    y_min = max(0, min(cy for _, cy in centres) - stamp_half)
    y_max = min(h, max(cy for _, cy in centres) + stamp_half + 1)
    x_min = max(0, min(cx for cx, _ in centres) - stamp_half)
    x_max = min(w, max(cx for cx, _ in centres) + stamp_half + 1)

    local_h = y_max - y_min
    local_w = x_max - x_min

    # Create a local density map using Gaussian kernels
    density: npt.NDArray[np.float64] = np.zeros((local_h, local_w), dtype=np.float64)
    sigma = 2.0

    for cx, cy in centres:  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
        ly0 = max(0, cy - stamp_half - y_min)
        ly1 = min(local_h, cy + stamp_half + 1 - y_min)
        lx0 = max(0, cx - stamp_half - x_min)
        lx1 = min(local_w, cx + stamp_half + 1 - x_min)
        y_range = np.arange(ly0, ly1)
        x_range = np.arange(lx0, lx1)
        yy, xx = np.meshgrid(y_range, x_range, indexing="ij")
        gaussian = np.exp(-((yy - (cy - y_min)) ** 2 + (xx - (cx - x_min)) ** 2) / (2 * sigma**2))
        density[np.ix_(y_range, x_range)] += gaussian  # type: ignore[index]

    # Threshold and apply colour
    threshold = 0.3
    mask = density > threshold

    if np.any(mask):
        coords_local = np.argwhere(mask)
        # Convert to global coordinates, preserving row-major order
        coords = coords_local + np.array([y_min, x_min], dtype=np.intp)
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
    alpha: float = 0.2,
    nucleus_mask: npt.NDArray[np.bool_] | None = None,
) -> None:
    """Render a dark offset shadow 0.5 px to the lower-right of a granule.

    Per SPEC §5.3: slightly darker area offset 0.5 px to lower-right.
    Uses a vectorized disk mask for the shadow region. Shadow pixels over
    the nucleus are skipped so granule effects cannot darken or shift the
    nuclear hue.

    Args:
        image: RGBA image array to render onto.
        pos: Granule position.
        radius: Granule radius in pixels.
        alpha: Shadow blend weight (0-1).
        nucleus_mask: Boolean mask of the nucleus region, or None.
    """
    cx, cy = int(pos.x), int(pos.y)
    shadow_offset_x = 1  # 0.5 px rounded to 1 px for integer coordinates
    shadow_offset_y = 1
    shadow_radius = int(radius * 1.1)

    # Disk mask centered at the offset position
    rr, cc = draw.disk(  # pyright: ignore[reportUnknownMemberType]
        (cy + shadow_offset_y, cx + shadow_offset_x),
        shadow_radius,
        shape=image.shape[:2],
    )

    # Only darken where dist <= radius * 0.9 from granule centre
    dy = rr.astype(np.float64) - cy
    dx = cc.astype(np.float64) - cx
    dist = np.sqrt(dx**2 + dy**2)
    valid = dist <= radius * 0.9
    rr, cc = rr[valid], cc[valid]

    # Skip nucleus pixels — granule shadows must not bleed into the nucleus
    if nucleus_mask is not None and len(rr) > 0:
        valid = ~nucleus_mask[rr, cc]
        rr, cc = rr[valid], cc[valid]

    if len(rr) == 0:
        return

    current = image[rr, cc, :3].astype(np.float64)
    dark = current * 0.7
    image[rr, cc, :3] = np.round(current * (1.0 - alpha) + dark * alpha).astype(np.uint8)


def _render_highlight(
    image: npt.NDArray[np.uint8],
    pos: GranulePosition,
    radius: int,
    nucleus_mask: npt.NDArray[np.bool_] | None = None,
) -> None:
    """Render a bright refractile highlight on the upper-left of a granule.

    Per SPEC section 5.3, refractile granules have a white/light highlight at
    approximately the 10 o'clock position, about 30% of granule diameter,
    with opacity 0.3-0.5. Highlight pixels over the nucleus are skipped so
    the effect cannot brighten the nuclear region.

    Args:
        image: RGBA image array to render onto.
        pos: Granule position.
        radius: Granule radius in pixels.
        nucleus_mask: Boolean mask of the nucleus region, or None.
    """
    cx, cy = int(pos.x), int(pos.y)

    if radius <= 0:
        return

    # Highlight diameter should be about 30% of granule diameter,
    # so highlight radius is about 30% of granule radius.
    hl_radius = max(1, int(radius * _HIGHLIGHT_DIAMETER_FRACTION))

    # Place the highlight toward the upper-left / 10 o'clock position.
    offset = max(1, int(radius * _HIGHLIGHT_OFFSET_FRACTION))
    hx = cx - offset
    hy = cy - offset

    rr, cc = draw.disk(  # pyright: ignore[reportUnknownMemberType]  # skimage.draw has no type stubs
        (hy, hx), hl_radius, shape=image.shape[:2]
    )

    if len(rr) == 0:
        return

    # Keep the highlight on the upper-left portion of the granule.
    dy = rr.astype(np.float64) - cy
    dx = cc.astype(np.float64) - cx
    valid = (dx <= 0) & (dy <= 0) & ((dx * dx + dy * dy) <= (radius * radius))
    rr = rr[valid]
    cc = cc[valid]

    # Skip nucleus pixels — the highlight must not brighten the nucleus.
    if nucleus_mask is not None and len(rr) > 0:
        valid = ~nucleus_mask[rr, cc]
        rr, cc = rr[valid], cc[valid]

    if len(rr) == 0:
        return

    current = image[rr, cc, :3].astype(np.float64)
    white = np.full_like(current, 255.0)
    opacity = _HIGHLIGHT_OPACITY

    blended = current * (1.0 - opacity) + white * opacity
    image[rr, cc, :3] = np.clip(np.round(blended), 0, 255).astype(np.uint8)


def _render_glow(
    image: npt.NDArray[np.uint8],
    pos: GranulePosition,
    radius: int,
    color: tuple[int, int, int],
    nucleus_mask: npt.NDArray[np.bool_] | None = None,
) -> None:
    """Render a soft Gaussian blur glow around a granule.

    Per SPEC §5.3: slight outward Gaussian blur, radius 1 px, opacity 0.3.
    Uses the granule's base colour for the glow tint. Glow pixels over the
    nucleus are restored to their original values after blending so the
    glow cannot shift the nuclear hue (the eosinophil nucleus red-dominance
    found in the 2026-12-06 baseline comparison came from exactly this
    unconditional overdraw).

    Uses a localized crop around the granule to avoid full-image allocation.
    The crop includes glow_radius + 8 px of padding so the Gaussian blur
    at the crop boundaries matches the original full-image computation
    (which uses SciPy's default reflect mode).

    Args:
        image: RGBA image array to render onto.
        pos: Granule position.
        radius: Granule radius in pixels.
        color: RGB colour for the glow tint.
        nucleus_mask: Boolean mask of the nucleus region, or None.
    """
    cx, cy = int(pos.x), int(pos.y)
    glow_radius = max(2, int(radius * 1.6))
    pad = glow_radius + 8

    h, w = image.shape[:2]
    y0 = max(0, cy - pad)
    y1 = min(h, cy + pad + 1)
    x0 = max(0, cx - pad)
    x1 = min(w, cx + pad + 1)

    local_h = y1 - y0
    local_w = x1 - x0

    if local_h == 0 or local_w == 0:
        return

    # Create a local circle mask for the glow region
    glow_mask = np.zeros((local_h, local_w), dtype=np.float64)
    yy, xx = np.ogrid[:local_h, :local_w]
    dist = np.sqrt((xx - (cx - x0)) ** 2 + (yy - (cy - y0)) ** 2)
    glow_mask[dist <= glow_radius] = 1.0

    # Apply Gaussian blur with sigma=1 for the glow effect on the local crop.
    # mode='reflect' matches the default boundary handling of the original
    # full-image gaussian_filter call, avoiding artificial dark edges at the
    # crop boundaries.
    glow_blur = gaussian_filter(glow_mask, sigma=1.0, mode="reflect")

    # Normalize to [0, 1] and apply colour at 0.3 opacity
    max_val = glow_blur.max() if glow_blur.max() > 0 else 1.0
    glow_blur /= max_val

    glow_a = glow_blur * 0.3
    color_arr = np.array(color, dtype=np.float64)

    # Blend only the crop back into the image
    current = image[y0:y1, x0:x1, :3].astype(np.float64)
    blended = (
        current * (1.0 - glow_a[:, :, np.newaxis])
        + color_arr[np.newaxis, np.newaxis, :] * glow_a[:, :, np.newaxis]
    )

    # Restore nucleus pixels — the glow must not tint the nucleus
    if nucleus_mask is not None:
        nucleus_crop = nucleus_mask[y0:y1, x0:x1]
        if np.any(nucleus_crop):
            blended[nucleus_crop] = current[nucleus_crop]

    image[y0:y1, x0:x1, :3] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
