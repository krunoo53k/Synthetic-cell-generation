from __future__ import annotations

import numpy as np
import numpy.typing as npt
from skimage import draw, transform  # type: ignore[reportUnknownVariableType]

from cell_gen.color.palette import BACKGROUND
from cell_gen.color.stain import (
    apply_gaussian_noise,
    apply_stain_precipitate,
    apply_uneven_staining,
)
from cell_gen.composition.single_cell import generate_single_cell
from cell_gen.config import (
    BLOOD_SMEAR_CANVAS_SIZE,
    BLOOD_SMEAR_RBC_COUNT_MAX,
    BLOOD_SMEAR_RBC_COUNT_MIN,
    BLOOD_SMEAR_WBC_COUNT_MAX,
    BLOOD_SMEAR_WBC_COUNT_MIN,
    CELL_ROTATION_RANGE_DEG,
    DEFAULT_RENDER_SCALE,
    MAX_CELL_OVERLAP_FRACTION,
    RBC_DIAMETER_UM_MAX,
    RBC_DIAMETER_UM_MIN,
    WBC_DIAMETER_UM,
    single_cell_render_scale,
)
from cell_gen.microscopy.artifacts import apply_artifacts
from cell_gen.microscopy.depth_of_field import apply_depth_of_field_blur
from cell_gen.microscopy.illumination import apply_illumination
from cell_gen.shapes.parametric import generate_rbc_boundary, render_rbc_small
from cell_gen.types import RenderScale, UInt8Array, WBCType

__all__: list[str] = ["generate_blood_smear"]


def generate_blood_smear(
    image_size: tuple[int, int] | None = None,
    cell_counts: dict[WBCType, int] | None = None,
    rbc_count: int | None = None,
    rng: np.random.Generator | None = None,
) -> UInt8Array:
    """Generate a multi-cell blood smear image.

    Places RBCs as background layer, then WBCs on top, using rejection
    sampling to prevent heavy overlap. Global microscopy effects
    (DoF blur, illumination/vignette, optical artifacts) are applied
    to the full composite so that vignette and depth-of-field behave
    consistently across all cells on the slide — SPEC §8, §9.

    Args:
        image_size: Output image dimensions (height, width) in pixels.
            Defaults to BLOOD_SMEAR_CANVAS_SIZE from config.
        cell_counts: Mapping of WBC type to count. Defaults to a balanced
            distribution summing to a value in [BLOOD_SMEAR_WBC_COUNT_MIN,
            BLOOD_SMEAR_WBC_COUNT_MAX].
        rbc_count: Number of RBC placement attempts. If None, uses the
            random range [BLOOD_SMEAR_RBC_COUNT_MIN, BLOOD_SMEAR_RBC_COUNT_MAX].
            Negative values are clamped to 0. A value of 0 skips RBC
            placement entirely.
        rng: Random number generator. If None, uses seed 42.

    Returns:
        RGBA image array (uint8, shape=(height, width, 4)).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    # Physical scale for the final blood smear canvas and RBCs
    physical_scale = DEFAULT_RENDER_SCALE

    if image_size is None:
        image_size = BLOOD_SMEAR_CANVAS_SIZE

    h, w = image_size

    # --- Step 1: Generate and place WBCs (foreground layer, transparent bg) ---
    if cell_counts is None:
        total_wbc = int(rng.integers(BLOOD_SMEAR_WBC_COUNT_MIN, BLOOD_SMEAR_WBC_COUNT_MAX + 1))
        cell_counts = {
            WBCType.NEUTROPHIL: max(1, total_wbc // 2),
            WBCType.EOSINOPHIL: max(0, total_wbc // 8),
            WBCType.BASOPHIL: 0,
            WBCType.LYMPHOCYTE_SMALL: max(1, total_wbc // 4),
            WBCType.LYMPHOCYTE_LARGE: max(0, total_wbc // 8),
            WBCType.MONOCYTE: max(0, total_wbc // 8),
        }

    # Start with BACKGROUND colour canvas — WBCs placed first
    image = np.full((h, w, 4), (*BACKGROUND, 255), dtype=np.uint8)
    occupied = np.zeros((h, w), dtype=np.float64)

    # Generate all cells first (they have transparent backgrounds)
    all_cells: list[UInt8Array] = []
    for wbc_type, count in cell_counts.items():
        for _ in range(count):
            # Use effective presentation scale for WBC generation on 256x256 offscreen canvas
            wbc_generation_scale = single_cell_render_scale(
                wbc_type=wbc_type,
                image_size=(256, 256),
            )
            cell = generate_single_cell(
                wbc_type=wbc_type,
                image_size=(256, 256),
                render_scale=wbc_generation_scale,
                rng=rng,
                apply_microscopy=False,
            )
            # Resize to biological pixel diameter using physical scale
            diameter_um = WBC_DIAMETER_UM.get(wbc_type, 12.0)
            diameter_px = int(physical_scale.to_px(diameter_um))
            cell = _resize_cell(cell, diameter_px)
            # Random rotation
            angle = float(rng.uniform(0, CELL_ROTATION_RANGE_DEG)) * np.pi / 180.0
            cell = _rotate_image(cell, angle)
            all_cells.append(cell)

    # --- Step 1: Reserve WBC positions (placement only, no compositing) ---
    placed_wbcs: list[tuple[UInt8Array, int, int, int, int]] = []
    for cell in all_cells:
        placement = _reserve_cell_with_rejection(
            cell=cell,
            occupied=occupied,
            canvas_size=(h, w),
            max_overlap=MAX_CELL_OVERLAP_FRACTION,
            rng=rng,
        )
        if placement is not None:
            placed_wbcs.append(placement)

    # --- Step 2: Generate and place RBCs (background layer, around WBCs) ---
    if rbc_count is None:
        rbc_count = int(rng.integers(BLOOD_SMEAR_RBC_COUNT_MIN, BLOOD_SMEAR_RBC_COUNT_MAX + 1))
    else:
        rbc_count = max(0, rbc_count)

    if rbc_count > 0:
        rbc_diameter_px_min = physical_scale.to_px(RBC_DIAMETER_UM_MIN)
        rbc_diameter_px_max = physical_scale.to_px(RBC_DIAMETER_UM_MAX)

        _place_rbc_layer(
            image=image,
            occupied=occupied,
            count=rbc_count,
            diameter_px_min=rbc_diameter_px_min,
            diameter_px_max=rbc_diameter_px_max,
            max_overlap=MAX_CELL_OVERLAP_FRACTION,
            rotation_range_deg=CELL_ROTATION_RANGE_DEG,
            rng=rng,
        )

    # --- Step 3: Composite reserved WBCs on top of the RBC background ---
    for cell_crop, y_off, y_end, x_off, x_end in placed_wbcs:
        _alpha_over_region(
            src=cell_crop.astype(np.float64),
            dst=image[y_off:y_end, x_off:x_end].astype(np.float64),
            image=image,
            y_off=y_off,
            y_end=y_end,
            x_off=x_off,
            x_end=x_end,
        )

    # --- Step 4: Apply global microscopy effects to the full composite ---

    # Build combined masks for DoF
    combined_nucleus_mask = np.zeros((h, w), dtype=np.bool_)
    combined_cytoplasm_mask = np.zeros((h, w), dtype=np.bool_)

    # Approximate: cells with alpha > 0 are cell regions
    cell_alpha = image[:, :, 3].astype(np.bool_)
    combined_cytoplasm_mask[:] = cell_alpha

    # Approximate nucleus as dark pixels within cell regions
    cell_rgb = image[:, :, :3].astype(np.float64)
    cell_gray = cell_rgb.mean(axis=2)
    combined_nucleus_mask[:] = (cell_gray < 150) & cell_alpha

    cytoplasm_mask = combined_cytoplasm_mask & ~combined_nucleus_mask

    # Stain variation (SPEC §7.4)
    image = _apply_gaussian_noise(image=image, rng=rng)
    image = _apply_uneven_staining(image=image, rng=rng)
    image = _apply_stain_precipitate(image=image, rng=rng, render_scale=physical_scale)

    # Depth of field blur — region-based per SPEC §8.2
    image = apply_depth_of_field_blur(
        image=image,
        nucleus_mask=combined_nucleus_mask,
        cytoplasm_mask=cytoplasm_mask,
    )

    # Illumination (vignette + directional bias + centre gradient) — SPEC §8.3
    image = apply_illumination(
        image=image,
        center_x=float(w) / 2.0,
        center_y=float(h) / 2.0,
    )

    # Optical artifacts + resolution limit — SPEC §8.1, §8.4
    image = apply_artifacts(image=image, rng=rng)

    return image


def _place_rbc_layer(
    image: UInt8Array,
    occupied: npt.NDArray[np.float64],
    count: int,
    diameter_px_min: float,
    diameter_px_max: float,
    max_overlap: float,
    rotation_range_deg: float,
    rng: np.random.Generator,
) -> None:
    """Generate and place RBCs onto the image and occupied mask.

    Uses rejection sampling: for each RBC, try random positions until
    one is found where the overlap with already-occupied pixels is
    below max_overlap fraction of the RBC's area.

    Args:
        image: RGBA canvas to composite RBCs onto.
        occupied: Float mask tracking occupied pixel area (0-1).
        count: Number of RBCs to place.
        diameter_px_min: Minimum RBC diameter in pixels.
        diameter_px_max: Maximum RBC diameter in pixels.
        max_overlap: Maximum allowed overlap fraction.
        rotation_range_deg: Range of rotation angles in degrees.
        rng: Random number generator.
    """
    h, w = image.shape[:2]

    for _ in range(count):
        diameter = float(rng.uniform(diameter_px_min, diameter_px_max))
        radius = diameter / 2.0

        placed = False
        for _attempt in range(20):
            # Random position (centre of RBC)
            cx = float(rng.uniform(radius, w - radius))
            cy = float(rng.uniform(radius, h - radius))

            # Random rotation
            angle = float(rng.uniform(0, rotation_range_deg)) * np.pi / 180.0

            # Generate RBC boundary
            boundary = generate_rbc_boundary(diameter, rng)
            # Apply rotation
            cos_a = np.cos(angle)
            sin_a = np.sin(angle)
            rotated = np.empty_like(boundary)
            rotated[:, 0] = boundary[:, 0] * cos_a - boundary[:, 1] * sin_a
            rotated[:, 1] = boundary[:, 0] * sin_a + boundary[:, 1] * cos_a
            # Offset to position
            rotated[:, 0] += cx
            rotated[:, 1] += cy

            # Fast bounding-box overlap check first
            x_min, x_max = int(rotated[:, 0].min()), int(rotated[:, 0].max())
            y_min, y_max = int(rotated[:, 1].min()), int(rotated[:, 1].max())
            x_min = max(0, x_min)
            x_max = min(w, x_max + 1)
            y_min = max(0, y_min)
            y_max = min(h, y_max + 1)

            bbox_area = (x_max - x_min) * (y_max - y_min)
            if bbox_area == 0:
                continue
            occupied_in_bbox = np.sum(occupied[y_min:y_max, x_min:x_max] > 0)
            # Require at least 30% of bbox to be occupied for rejection
            if occupied_in_bbox / bbox_area > max_overlap * 0.3:
                continue

            # Full polygon overlap check
            rr, cc = draw.polygon(rotated[:, 1], rotated[:, 0], shape=(h, w))  # type: ignore[reportUnknownMemberType]
            rbc_mask_pixels = len(rr)

            if rbc_mask_pixels == 0:
                continue
            overlap_pixels = int(np.sum(occupied[rr, cc] > 0))
            overlap_fraction = overlap_pixels / rbc_mask_pixels

            if overlap_fraction <= max_overlap:
                # Update occupied mask
                occupied[rr, cc] = np.maximum(occupied[rr, cc], 1.0)

                # Render RBC on small canvas (pass unrotated boundary + angle)
                rbc_small, sy_min, sy_max, sx_min, sx_max = render_rbc_small(
                    boundary, rotation_angle=angle, position=(int(cx), int(cy))
                )

                # Skip degenerate tiles
                if rbc_small.shape[0] <= 0 or rbc_small.shape[1] <= 0:
                    continue

                # Alpha-over compositing: small RBC onto main image
                _alpha_over_region(
                    src=rbc_small.astype(np.float64),
                    dst=image[sy_min:sy_max, sx_min:sx_max].astype(np.float64),
                    image=image,
                    y_off=sy_min,
                    y_end=sy_max,
                    x_off=sx_min,
                    x_end=sx_max,
                )
                placed = True
                break

        if not placed:
            continue


def _reserve_cell_with_rejection(
    cell: UInt8Array,
    occupied: npt.NDArray[np.float64],
    canvas_size: tuple[int, int],
    max_overlap: float,
    rng: np.random.Generator,
) -> tuple[UInt8Array, int, int, int, int] | None:
    """Reserve a WBC position using rejection sampling without compositing.

    Finds a valid position where overlap with the occupied mask is below
    the threshold, then returns the cell crop and bounding box for later
    compositing. This separates placement from rendering so WBCs can be
    composited after the RBC background layer.

    Args:
        cell: RGBA cell image (H, W, 4).
        occupied: Float mask tracking occupied pixel area (0-1).
        canvas_size: (height, width) of the canvas.
        max_overlap: Maximum allowed overlap fraction.
        rng: Random number generator.

    Returns:
        Tuple of (cell_crop, y_offset, y_end, x_offset, x_end) if a valid
        position is found, or None if no position is found after 100 attempts.
    """
    h, w = canvas_size
    cell_h, cell_w = cell.shape[:2]
    cell_area = float(np.sum(cell[:, :, 3] > 0))

    for _attempt in range(100):
        max_x = w - cell_w
        max_y = h - cell_h
        if max_x <= 0 or max_y <= 0:
            break

        x_offset = int(rng.integers(0, max_x))
        y_offset = int(rng.integers(0, max_y))

        y_end = min(y_offset + cell_h, h)
        x_end = min(x_offset + cell_w, w)
        cell_h_slice = y_end - y_offset
        cell_w_slice = x_end - x_offset

        # Check overlap with occupied mask using corrected expression
        cell_alpha = cell[:cell_h_slice, :cell_w_slice, 3].astype(np.bool_)
        overlap_pixels = int(np.sum((occupied[y_offset:y_end, x_offset:x_end] > 0) & cell_alpha))
        overlap_fraction = overlap_pixels / cell_area if cell_area > 0 else 1.0

        if overlap_fraction <= max_overlap:
            # Update occupied mask with the WBC alpha region
            occupied[y_offset:y_end, x_offset:x_end] = np.maximum(
                occupied[y_offset:y_end, x_offset:x_end],
                cell_alpha.astype(np.float64),
            )
            return (cell[:cell_h_slice, :cell_w_slice].copy(), y_offset, y_end, x_offset, x_end)

    return None


def _alpha_over_region(
    src: npt.NDArray[np.float64],
    dst: npt.NDArray[np.float64],
    image: UInt8Array,
    y_off: int,
    y_end: int,
    x_off: int,
    x_end: int,
) -> None:
    """Alpha-over compositing into a region of the image.

    Args:
        src: Source RGBA array.
        dst: Destination slice (same shape as src).
        image: Full image array (for writing back).
        y_off, y_end: Y range in the full image.
        x_off, x_end: X range in the full image.
    """
    # Ensure src and dst have matching shapes (clip src if needed)
    dh, dw = dst.shape[:2]
    sh, sw = src.shape[:2]
    if sh != dh or sw != dw:
        # Clip src to match dst dimensions
        src = src[:dh, :dw]

    src_rgb = src[:, :, :3]
    src_a = src[:, :, 3] / 255.0
    dst_rgb = dst[:, :, :3]
    dst_a = dst[:, :, 3] / 255.0

    src_a_3 = src_a[:, :, np.newaxis]
    dst_a_3 = dst_a[:, :, np.newaxis]
    result_a = src_a + dst_a * (1.0 - src_a)
    result_rgb = src_rgb * src_a_3 + dst_rgb * dst_a_3 * (1.0 - src_a_3)

    safe_a = np.where(result_a > 0, result_a, 1.0)
    result_rgb = result_rgb / safe_a[:, :, np.newaxis]

    image[y_off:y_end, x_off:x_end, :3] = np.clip(np.round(result_rgb), 0, 255).astype(np.uint8)
    image[y_off:y_end, x_off:x_end, 3] = np.clip(np.round(result_a * 255), 0, 255).astype(np.uint8)


def _resize_cell(cell: UInt8Array, target_diameter_px: int) -> UInt8Array:
    """Resize a WBC cell image to its biological pixel diameter.

    Cells are generated at 256x256 with the cell filling most of the
    canvas. This resizes them to the correct biological size so that
    WBCs are proportionally sized relative to RBCs (6-8 um).

    Args:
        cell: RGBA cell image (H, W, 4) uint8.
        target_diameter_px: Target diameter in pixels.

    Returns:
        Resized RGBA image centered in a transparent canvas of size
        (target_diameter_px * 2, target_diameter_px * 2, 4).
    """
    h, w = cell.shape[:2]

    # Find the bounding box of non-transparent pixels
    alpha = cell[:, :, 3].astype(np.bool_)
    rows = np.any(alpha, axis=1)
    cols = np.any(alpha, axis=0)
    y_min, y_max = np.argmax(rows), h - np.argmax(rows[::-1])
    x_min, x_max = np.argmax(cols), w - np.argmax(cols[::-1])

    # Crop to cell content
    cell_crop = cell[y_min:y_max, x_min:x_max]

    # Resize to target diameter (square)
    new_size = max(target_diameter_px, 4)
    resized = transform.resize(  # type: ignore[assignment]
        cell_crop.astype(np.float64) / 255.0,
        (new_size, new_size, 4),
        order=1,
        mode="constant",
        cval=0,
        anti_aliasing=True,
    )
    resized = np.clip(np.round(resized * 255), 0, 255).astype(np.uint8)  # type: ignore[assignment]

    # Center in a larger canvas for rotation margin
    canvas_size = new_size * 2
    canvas = np.zeros((canvas_size, canvas_size, 4), dtype=np.uint8)
    offset = (canvas_size - new_size) // 2
    canvas[offset : offset + new_size, offset : offset + new_size] = resized

    return canvas


def _rotate_image(
    image: npt.NDArray[np.uint8],
    angle: float,
) -> npt.NDArray[np.uint8]:
    """Rotate an RGBA image by a given angle in radians.

    Uses scipy.ndimage.rotate for efficient rotation. Alpha channel
    is rotated separately to preserve transparency.

    Args:
        image: RGBA image array (H, W, 4) uint8.
        angle: Rotation angle in radians (counter-clockwise).

    Returns:
        Rotated RGBA image (same shape as input).
    """
    from scipy.ndimage import rotate  # type: ignore[import-not-found]

    angle_deg = np.degrees(angle)

    # Rotate RGB and alpha separately
    rgb = image[:, :, :3].astype(np.float64)
    alpha = image[:, :, 3:4].astype(np.float64)

    rgb_rotated = rotate(rgb, angle_deg, reshape=False, order=1, mode="constant", cval=0)
    alpha_rotated = rotate(alpha, angle_deg, reshape=False, order=1, mode="constant", cval=0)

    result = np.zeros_like(image)
    result[:, :, :3] = np.clip(np.round(rgb_rotated), 0, 255).astype(np.uint8)
    result[:, :, 3] = np.clip(np.round(alpha_rotated).squeeze(axis=2), 0, 255).astype(np.uint8)

    return result


def _apply_gaussian_noise(
    image: UInt8Array,
    rng: np.random.Generator,
) -> UInt8Array:
    """Apply stain colour noise for blood smear compositing."""
    return apply_gaussian_noise(image=image, rng=rng)


def _apply_uneven_staining(
    image: UInt8Array,
    rng: np.random.Generator,
) -> UInt8Array:
    """Apply uneven staining for blood smear compositing."""
    return apply_uneven_staining(image=image, rng=rng)


def _apply_stain_precipitate(
    image: UInt8Array,
    rng: np.random.Generator,
    render_scale: RenderScale,
) -> UInt8Array:
    """Apply stain precipitate for blood smear compositing."""
    return apply_stain_precipitate(image=image, rng=rng, render_scale=render_scale)
