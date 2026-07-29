from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.ndimage import gaussian_filter  # type: ignore[import-not-found]
from skimage import draw  # type: ignore[reportUnknownVariableType]

from cell_gen.color.palette import BACKGROUND, get_membrane_color
from cell_gen.color.stain import (
    apply_gaussian_noise,
    apply_stain_precipitate,
    apply_uneven_staining,
)
from cell_gen.config import (
    BASOPHIL_FILAMENT_WIDTH_UM_MAX,
    BASOPHIL_FILAMENT_WIDTH_UM_MIN,
    CELL_SIZE_CV,
    NEUTROPHIL_FILAMENT_WIDTH_UM_MAX,
    NEUTROPHIL_FILAMENT_WIDTH_UM_MIN,
    TARGET_CELL_CANVAS_FILL,
    single_cell_render_scale,
)
from cell_gen.cytoplasm.fill import render_cytoplasm
from cell_gen.cytoplasm.hof import render_perinuclear_hof
from cell_gen.cytoplasm.texture import apply_ground_glass_texture
from cell_gen.granules.placement import place_granules
from cell_gen.granules.render import render_granules
from cell_gen.microscopy.artifacts import apply_artifacts
from cell_gen.microscopy.depth_of_field import apply_depth_of_field_blur
from cell_gen.microscopy.illumination import apply_illumination
from cell_gen.nucleus.chromatin import generate_chromatin_texture
from cell_gen.nucleus.membrane import render_nuclear_membrane
from cell_gen.nucleus.shapes import (
    _bridge_lobes as _bridge_nucleus_lobes,  # pyright: ignore[reportPrivateUsage]
)
from cell_gen.nucleus.shapes import generate_nucleus_shape
from cell_gen.shapes.parametric import generate_cell_boundary
from cell_gen.types import RenderScale, UInt8Array, WBCType
from cell_gen.vacuoles.render import generate_vacuoles, render_vacuoles

__all__: list[str] = ["generate_single_cell"]


# ---------------------------------------------------------------------------
# Private dataclasses — intermediate pipeline state
# ---------------------------------------------------------------------------


@dataclass
class _CellGeometry:
    center_x: float
    center_y: float
    cell_radius_px: float


@dataclass
class _NucleusBuildResult:
    nucleus_mask: npt.NDArray[np.bool_]
    nucleus_image: npt.NDArray[np.float64]
    nucleus_centre_px: tuple[float, float]


@dataclass
class _BaseCellBuildResult:
    image: npt.NDArray[np.float64]
    cytoplasm_mask: npt.NDArray[np.bool_]


# ---------------------------------------------------------------------------
# Pipeline stage helpers
# ---------------------------------------------------------------------------


def _resolve_render_scale(
    wbc_type: WBCType,
    image_size: tuple[int, int],
    render_scale: RenderScale | None,
) -> RenderScale:
    """Resolve render scale: use effective presentation scale when None.

    Args:
        wbc_type: Type of white blood cell.
        image_size: Output image dimensions (height, width).
        render_scale: Explicit render scale, or None to compute from cell type.

    Returns:
        A RenderScale instance.
    """
    if render_scale is None:
        return single_cell_render_scale(wbc_type=wbc_type, image_size=image_size)
    return render_scale


def _build_geometry(
    image_size: tuple[int, int],
    rng: np.random.Generator,
) -> _CellGeometry:
    """Compute cell center and radius with biological size jitter.

    Args:
        image_size: Output image dimensions (height, width).
        rng: Random number generator.

    Returns:
        CellGeometry with center coordinates and jittered radius.
    """
    h, w = image_size
    center_x = float(w) / 2.0
    center_y = float(h) / 2.0

    # Scale cell radius to fill 30-60% of canvas width per SPEC §8.1
    # Use 40% as target (midpoint of 30-60% range)
    canvas_min = min(w, h)
    target_cell_diameter_px = canvas_min * TARGET_CELL_CANVAS_FILL
    cell_radius_px = target_cell_diameter_px / 2.0

    # Apply 8% coefficient of variation for individual cell size jitter — per SPEC §1
    cell_radius_px *= 1.0 + rng.normal(0, CELL_SIZE_CV)

    return _CellGeometry(center_x=center_x, center_y=center_y, cell_radius_px=cell_radius_px)


def _build_cell_mask(
    geom: _CellGeometry,
    wbc_type: WBCType,
    image_size: tuple[int, int],
    rng: np.random.Generator,
) -> npt.NDArray[np.bool_]:
    """Generate cell boundary and fill it into a boolean mask.

    Args:
        geom: Cell geometry (center, radius).
        wbc_type: Type of white blood cell.
        image_size: Output image dimensions (height, width).
        rng: Random number generator.

    Returns:
        Boolean mask of the filled cell polygon.
    """
    h, w = image_size
    cell_boundary = generate_cell_boundary(
        wbc_type=wbc_type,
        radius_px=geom.cell_radius_px,
        rng=rng,
    )
    cell_boundary[:, 0] += geom.center_x
    cell_boundary[:, 1] += geom.center_y

    cell_mask = np.zeros((h, w), dtype=np.bool_)
    bx = cell_boundary[:, 0]
    by = cell_boundary[:, 1]
    rr, cc = draw.polygon(by, bx, shape=(h, w))  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    cell_mask[rr, cc] = True
    return cell_mask


def _build_nucleus_layer(
    geom: _CellGeometry,
    wbc_type: WBCType,
    render_scale: RenderScale,
    image_size: tuple[int, int],
    rng: np.random.Generator,
) -> _NucleusBuildResult:
    """Generate nucleus shape, mask, chromatin texture, and membrane.

    Args:
        geom: Cell geometry (center, radius).
        wbc_type: Type of white blood cell.
        render_scale: Render scale for pixel conversions.
        image_size: Output image dimensions (height, width).
        rng: Random number generator.

    Returns:
        NucleusBuildResult with mask, composited nucleus image, and centre.
    """
    h, w = image_size
    center_x = geom.center_x
    center_y = geom.center_y

    # Generate nucleus shape
    nucleus_shapes = generate_nucleus_shape(
        wbc_type=wbc_type,
        cell_radius_px=geom.cell_radius_px,
        rng=rng,
    )

    # Build nucleus mask
    nucleus_mask = np.zeros((h, w), dtype=np.bool_)
    if isinstance(nucleus_shapes, list):
        # Multi-lobed nucleus: draw each lobe, then bridge with filaments
        for lobe in nucleus_shapes:
            lx = lobe[:, 0] + center_x
            ly = lobe[:, 1] + center_y
            rr, cc = draw.polygon(ly, lx, shape=(h, w))  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            nucleus_mask[rr, cc] = True

        # Connect lobes with filaments — basophils use thicker bridges than neutrophils
        # since nucleus is often obscured by granules
        if wbc_type == WBCType.BASOPHIL:
            filament_width_um = (
                BASOPHIL_FILAMENT_WIDTH_UM_MIN + BASOPHIL_FILAMENT_WIDTH_UM_MAX
            ) / 2
        else:
            filament_width_um = (
                NEUTROPHIL_FILAMENT_WIDTH_UM_MIN + NEUTROPHIL_FILAMENT_WIDTH_UM_MAX
            ) / 2

        filament_width_px = render_scale.to_px(filament_width_um)
        lobe_centres = [
            (float(lobe[:, 0].mean()) + center_x, float(lobe[:, 1].mean()) + center_y)
            for lobe in nucleus_shapes
        ]
        nucleus_mask = _bridge_nucleus_lobes(  # pyright: ignore[reportUnknownArgumentType]
            canvas_shape=(h, w),
            lobes=nucleus_shapes,
            lobe_centres=lobe_centres,
            filament_width_px=filament_width_px,
        )
    else:
        # Single-lobed nucleus
        lx = nucleus_shapes[:, 0] + center_x
        ly = nucleus_shapes[:, 1] + center_y
        rr, cc = draw.polygon(ly, lx, shape=(h, w))  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        nucleus_mask[rr, cc] = True

    # Compute nucleus centre for cytoplasm radial gradient
    if isinstance(nucleus_shapes, list):
        # Segmented nucleus — centre is mean of lobe centres
        lobe_centres_px = [
            (float(lobe[:, 0].mean()) + center_x, float(lobe[:, 1].mean()) + center_y)
            for lobe in nucleus_shapes
        ]
        nucleus_centre_px = (
            sum(c[0] for c in lobe_centres_px) / len(lobe_centres_px),
            sum(c[1] for c in lobe_centres_px) / len(lobe_centres_px),
        )
    else:
        # Single lobe — preserve original behaviour (first point + offset)
        lx = nucleus_shapes[:, 0] + center_x
        ly = nucleus_shapes[:, 1] + center_y
        nucleus_centre_px = (float(lx[0]), float(ly[0]))

    # Compose nucleus layer: chromatin + membrane
    chromatin = generate_chromatin_texture(
        nucleus_mask=nucleus_mask,
        wbc_type=wbc_type,
        rng=rng,
    )
    membrane = render_nuclear_membrane(
        nucleus_mask=nucleus_mask,
        color=get_membrane_color(wbc_type),
    )
    nucleus_image = _alpha_over(membrane, chromatin)

    return _NucleusBuildResult(
        nucleus_mask=nucleus_mask,
        nucleus_image=nucleus_image,
        nucleus_centre_px=nucleus_centre_px,
    )


def _build_cytoplasm(
    cell_mask: npt.NDArray[np.bool_],
    nucleus_mask: npt.NDArray[np.bool_],
    wbc_type: WBCType,
    rng: np.random.Generator,
    nucleus_centre_px: tuple[float, float],
) -> UInt8Array:
    """Render cytoplasm fill.

    Args:
        cell_mask: Boolean mask of the full cell region.
        nucleus_mask: Boolean mask of the nucleus region.
        wbc_type: Type of white blood cell.
        rng: Random number generator.
        nucleus_centre_px: Centre of the nucleus in pixel coordinates.

    Returns:
        Cytoplasm RGBA image (uint8).
    """
    return render_cytoplasm(
        cell_mask=cell_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=wbc_type,
        rng=rng,
        nucleus_centre_px=nucleus_centre_px,
    )


def _compose_base_cell(
    nucleus_layer: _NucleusBuildResult,
    cytoplasm: UInt8Array,
    cell_mask: npt.NDArray[np.bool_],
) -> _BaseCellBuildResult:
    """Compose nucleus and cytoplasm into the base cell image.

    Args:
        nucleus_layer: Built nucleus layer with mask and composited image.
        cytoplasm: Rendered cytoplasm RGBA image (uint8).
        cell_mask: Boolean mask of the full cell region.

    Returns:
        BaseCellBuildResult with composited image and cytoplasm mask.
    """
    image = np.where(
        nucleus_layer.nucleus_mask[:, :, np.newaxis],
        nucleus_layer.nucleus_image.astype(np.float64),
        0.0,
    )
    image = _alpha_over(cytoplasm.astype(np.float64), image)

    cytoplasm_mask = (cell_mask & ~nucleus_layer.nucleus_mask).astype(np.bool_)

    return _BaseCellBuildResult(image=image, cytoplasm_mask=cytoplasm_mask)


def _apply_inclusions(
    image: npt.NDArray[np.uint8],
    cytoplasm_mask: npt.NDArray[np.bool_],
    nucleus_mask: npt.NDArray[np.bool_],
    wbc_type: WBCType,
    render_scale: RenderScale,
    rng: np.random.Generator,
) -> npt.NDArray[np.uint8]:
    """Apply ground-glass texture, perinuclear Hof, granules, and vacuoles.

    Args:
        image: Base cell image (uint8).
        cytoplasm_mask: Boolean mask of the cytoplasm region.
        nucleus_mask: Boolean mask of the nucleus region.
        wbc_type: Type of white blood cell.
        render_scale: Render scale for pixel conversions.
        rng: Random number generator.

    Returns:
        Image with inclusions applied (uint8).
    """
    # Ground-glass texture (monocytes)
    image = apply_ground_glass_texture(
        image=image.astype(np.uint8),
        mask=cytoplasm_mask,
        wbc_type=wbc_type,
        rng=rng,
    )

    # Perinuclear Hof (lymphocytes)
    image = render_perinuclear_hof(
        image=image,
        cytoplasm_mask=cytoplasm_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=wbc_type,
        render_scale=render_scale,
        rng=rng,
    )

    # Place granules (without nucleus_centre_px — per current contract)
    granule_positions = place_granules(
        cytoplasm_mask=cytoplasm_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=wbc_type,
        render_scale=render_scale,
        rng=rng,
    )

    # Generate vacuoles
    vacuoles = generate_vacuoles(
        cytoplasm_mask=cytoplasm_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=wbc_type,
        render_scale=render_scale,
        rng=rng,
    )

    # Render granules before vacuoles
    image = render_granules(
        image=image,
        positions=granule_positions,
        wbc_type=wbc_type,
        rng=rng,
        nucleus_mask=nucleus_mask,
    )
    image = render_vacuoles(
        image=image,
        vacuoles=vacuoles,
        wbc_type=wbc_type,
    )

    return image


def _apply_microscopy_pipeline(
    image: npt.NDArray[np.uint8],
    cell_mask: npt.NDArray[np.bool_],
    nucleus_mask: npt.NDArray[np.bool_],
    cytoplasm_mask: npt.NDArray[np.bool_],
    center_x: float,
    center_y: float,
    render_scale: RenderScale,
    rng: np.random.Generator,
) -> npt.NDArray[np.uint8]:
    """Apply microscopy effects: background composite, stain, DoF, illumination, artifacts.

    Args:
        image: Cell image (uint8).
        cell_mask: Boolean mask of the full cell region.
        nucleus_mask: Boolean mask of the nucleus region.
        cytoplasm_mask: Boolean mask of the cytoplasm region.
        center_x: X coordinate of image center.
        center_y: Y coordinate of image center.
        render_scale: Render scale for pixel conversions.
        rng: Random number generator.

    Returns:
        Image with microscopy effects applied (uint8, opaque RGBA).
    """
    h, w = image.shape[:2]

    # Composite onto slide background so microscopy effects have something to act on — SPEC §7.1, §8
    bg = np.full((h, w, 4), (*BACKGROUND, 255), dtype=np.uint8)
    composite = _alpha_over(image.astype(np.float64), bg.astype(np.float64))
    image = np.clip(composite, 0, 255).astype(np.uint8)

    # Stain variation (SPEC §7.4) — colour noise, stain gradient, precipitate
    image = apply_gaussian_noise(image=image, rng=rng)
    image = apply_uneven_staining(image=image, rng=rng)
    image = apply_stain_precipitate(image=image, rng=rng, render_scale=render_scale)

    # Depth of field blur — region-based per SPEC §8.2
    image = apply_depth_of_field_blur(
        image=image,
        nucleus_mask=nucleus_mask,
        cytoplasm_mask=cytoplasm_mask,
        cell_mask=cell_mask,
    )

    # Illumination (vignette + directional bias + centre gradient) — SPEC §8.3
    image = apply_illumination(
        image=image,
        center_x=center_x,
        center_y=center_y,
    )

    # Optical artifacts + resolution limit — SPEC §8.1, §8.4
    image = apply_artifacts(image=image, rng=rng)

    return image


def _anti_alias_alpha(image: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """Blur the alpha channel to soften hard polygon edges.

    Modifies the alpha channel in-place and returns the image.

    Args:
        image: RGBA image (uint8).

    Returns:
        Image with anti-aliased alpha channel (uint8).
    """
    alpha = image[:, :, 3].astype(np.float64)
    alpha = gaussian_filter(alpha, sigma=1.0)
    image[:, :, 3] = np.clip(np.round(alpha), 0, 255).astype(np.uint8)
    return image


# ---------------------------------------------------------------------------
# Alpha-over compositing
# ---------------------------------------------------------------------------


def _alpha_over(
    src: npt.NDArray[np.float64] | npt.NDArray[np.uint8],
    dst: npt.NDArray[np.float64] | npt.NDArray[np.uint8],
) -> npt.NDArray[np.float64]:
    """Alpha-over compositing (Porter-Duff "over" operator).

    src and dst are (H, W, 4) RGBA arrays with values in [0, 255].
    Returns (H, W, 4) float64 with values in [0, 255].

    Args:
        src: Source (foreground) RGBA array.
        dst: Destination (background) RGBA array.

    Returns:
        Composited RGBA array (float64).
    """
    src_f = src.astype(np.float64)
    dst_f = dst.astype(np.float64)

    src_rgb = src_f[:, :, :3]
    src_a = src_f[:, :, 3] / 255.0
    dst_rgb = dst_f[:, :, :3]
    dst_a = dst_f[:, :, 3] / 255.0

    # Over operator (broadcast src_a to 3 channels)
    src_a_3 = src_a[:, :, np.newaxis]
    dst_a_3 = dst_a[:, :, np.newaxis]
    result_a = src_a + dst_a * (1.0 - src_a)
    result_rgb = src_rgb * src_a_3 + dst_rgb * dst_a_3 * (1.0 - src_a_3)

    # Un-premultiply: divide by result alpha
    safe_a = np.where(result_a > 0, result_a, 1.0)
    result_rgb = result_rgb / safe_a[:, :, np.newaxis]

    result = np.zeros((*src_f.shape[:2], 4), dtype=np.float64)
    result[:, :, :3] = result_rgb
    result[:, :, 3] = result_a * 255.0

    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_single_cell(
    wbc_type: WBCType,
    image_size: tuple[int, int] = (512, 512),
    render_scale: RenderScale | None = None,
    rng: np.random.Generator | None = None,
    apply_microscopy: bool = True,
    return_masks: bool = False,
) -> UInt8Array | tuple[UInt8Array, npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Generate a synthetic single-cell image.

    Full pipeline: cell boundary -> nucleus -> chromatin -> cytoplasm ->
    granules -> vacuoles -> microscopy effects.

    Output contract:

    When ``apply_microscopy=True``:
        Returns an opaque RGBA image (alpha=255 everywhere). The cell is
        composited onto the slide background colour. Stain variation,
        depth-of-field blur, illumination, and optical artifacts are applied.

    When ``apply_microscopy=False``:
        Returns an RGBA image with a transparent background (alpha=0
        outside the cell boundary). The cell boundary is anti-aliased.
        No microscopy effects are applied. This mode is intended for
        compositing the cell into a blood smear or other multi-cell scene.

    Args:
        wbc_type: Type of white blood cell to generate.
        image_size: Output image dimensions (height, width) in pixels.
        render_scale: Render scale context for physical-to-pixel conversions.
            When None, derived from ``single_cell_render_scale(wbc_type, image_size)``.
        rng: Random number generator. If None, uses seed 42.
        apply_microscopy: If True, apply stain variation, DoF blur,
            illumination, and optical artifacts. Set False when the cell
            will be composited into a blood smear where global effects
            should be applied to the full composite instead.
        return_masks: If True, also return the nucleus and cytoplasm masks
            alongside the image. Useful for downstream compositing where
            per-cell region masks are needed (e.g. blood smear DoF).

    Returns:
        When ``return_masks=False``: RGBA image array (uint8, shape=(height, width, 4)).
        When ``return_masks=True``: Tuple of (image, nucleus_mask, cytoplasm_mask) where
            nucleus_mask and cytoplasm_mask are boolean arrays (same spatial shape as image).

    Raises:
        ValueError: If apply_microscopy=True and return_masks=True (masks are not
            meaningful when microscopy compositing has been applied).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    if apply_microscopy and return_masks:
        raise ValueError(
            "apply_microscopy=True and return_masks=True are mutually exclusive: "
            "microscopy compositing (e.g. background blending) invalidates per-cell masks."
        )

    # Stage 1: Resolve render scale
    resolved_scale = _resolve_render_scale(
        wbc_type=wbc_type,
        image_size=image_size,
        render_scale=render_scale,
    )

    # Stage 2: Build cell geometry (center, jittered radius)
    geom = _build_geometry(
        image_size=image_size,
        rng=rng,
    )

    # Stage 3: Generate cell mask
    cell_mask = _build_cell_mask(
        geom=geom,
        wbc_type=wbc_type,
        image_size=image_size,
        rng=rng,
    )

    # Stage 4: Build nucleus layer (shape, mask, chromatin, membrane)
    nucleus_layer = _build_nucleus_layer(
        geom=geom,
        wbc_type=wbc_type,
        render_scale=resolved_scale,
        image_size=image_size,
        rng=rng,
    )

    # Stage 5: Build cytoplasm
    cytoplasm = _build_cytoplasm(
        cell_mask=cell_mask,
        nucleus_mask=nucleus_layer.nucleus_mask,
        wbc_type=wbc_type,
        rng=rng,
        nucleus_centre_px=nucleus_layer.nucleus_centre_px,
    )

    # Stage 6: Compose base cell (nucleus + cytoplasm)
    base_cell = _compose_base_cell(
        nucleus_layer=nucleus_layer,
        cytoplasm=cytoplasm,
        cell_mask=cell_mask,
    )

    # Stage 7: Apply inclusions (ground-glass, Hof, granules, vacuoles)
    image_uint8 = base_cell.image.astype(np.uint8)
    image_uint8 = _apply_inclusions(
        image=image_uint8,
        cytoplasm_mask=base_cell.cytoplasm_mask,
        nucleus_mask=nucleus_layer.nucleus_mask,
        wbc_type=wbc_type,
        render_scale=resolved_scale,
        rng=rng,
    )

    # Stage 8: Apply microscopy effects (if requested)
    if apply_microscopy:
        image_uint8 = _apply_microscopy_pipeline(
            image=image_uint8,
            cell_mask=cell_mask,
            nucleus_mask=nucleus_layer.nucleus_mask,
            cytoplasm_mask=base_cell.cytoplasm_mask,
            center_x=geom.center_x,
            center_y=geom.center_y,
            render_scale=resolved_scale,
            rng=rng,
        )

    # Stage 9: Anti-alias alpha channel (applied in both modes)
    image_uint8 = _anti_alias_alpha(image_uint8)

    # Stage 10: Return result
    if return_masks:
        return image_uint8, nucleus_layer.nucleus_mask, base_cell.cytoplasm_mask

    return image_uint8
