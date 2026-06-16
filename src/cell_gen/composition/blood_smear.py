from __future__ import annotations

import numpy as np

from cell_gen.color.palette import BACKGROUND
from cell_gen.composition.single_cell import generate_single_cell
from cell_gen.microscopy.artifacts import apply_artifacts
from cell_gen.microscopy.depth_of_field import apply_depth_of_field_blur
from cell_gen.microscopy.illumination import apply_illumination
from cell_gen.types import UInt8Array, WBCType

__all__: list[str] = ["generate_blood_smear"]


def generate_blood_smear(
    image_size: tuple[int, int] = (1024, 1024),
    cell_counts: dict[WBCType, int] | None = None,
    rng: np.random.Generator | None = None,
) -> UInt8Array:
    """Generate a multi-cell blood smear image.

    Places multiple cells at random positions on a background,
    simulating a blood smear slide. Uses alpha-over compositing
    for proper blending of overlapping cells.

    Microscopy effects (DoF blur, illumination/vignette, optical
    artifacts) are applied to the full composite image so that
    vignette and depth-of-field behave consistently across all
    cells on the slide — SPEC §8.

    Args:
        image_size: Output image dimensions (height, width) in pixels.
        cell_counts: Mapping of WBC type to count. Defaults to balanced distribution.
        rng: Random number generator. If None, uses seed 42.

    Returns:
        RGBA image array (uint8, shape=(height, width, 4)).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    if cell_counts is None:
        cell_counts = {
            WBCType.NEUTROPHIL: 5,
            WBCType.EOSINOPHIL: 1,
            WBCType.BASOPHIL: 0,
            WBCType.LYMPHOCYTE_SMALL: 3,
            WBCType.LYMPHOCYTE_LARGE: 1,
            WBCType.MONOCYTE: 1,
        }

    h, w = image_size

    # Start with opaque background
    image = np.full((h, w, 4), (*BACKGROUND, 255), dtype=np.uint8)

    # Track combined masks for global DoF blur
    combined_nucleus_mask = np.zeros((h, w), dtype=np.bool_)
    combined_cytoplasm_mask = np.zeros((h, w), dtype=np.bool_)

    # Generate cells and place them
    for wbc_type, count in cell_counts.items():
        for _ in range(count):
            cell = generate_single_cell(
                wbc_type=wbc_type,
                image_size=(256, 256),
                rng=rng,
                apply_microscopy=False,
            )

            # Random position
            max_x = w - cell.shape[1]
            max_y = h - cell.shape[0]
            if max_x <= 0 or max_y <= 0:
                continue

            x_offset = int(rng.integers(0, max_x))  # pyright: ignore[reportUnknownArgumentType]
            y_offset = int(rng.integers(0, max_y))  # pyright: ignore[reportUnknownArgumentType]

            # Composite onto image using alpha-over
            y_end = min(y_offset + cell.shape[0], h)
            x_end = min(x_offset + cell.shape[1], w)
            cell_h = y_end - y_offset
            cell_w = x_end - x_offset

            dst = image[y_offset:y_end, x_offset:x_end].astype(np.float64)
            src = cell[:cell_h, :cell_w].astype(np.float64)

            src_rgb = src[:, :, :3]
            src_a = src[:, :, 3] / 255.0
            dst_rgb = dst[:, :, :3]
            dst_a = dst[:, :, 3] / 255.0

            # Over operator (broadcast src_a to 3 channels)
            src_a_3 = src_a[:, :, np.newaxis]
            result_a = src_a + dst_a * (1.0 - src_a)
            result_rgb = src_rgb + dst_rgb * (1.0 - src_a_3)

            # Un-premultiply
            safe_a = np.where(result_a > 0, result_a, 1.0)
            result_rgb = result_rgb / safe_a[:, :, np.newaxis]

            image[y_offset:y_end, x_offset:x_end, :3] = np.clip(
                np.round(result_rgb), 0, 255
            ).astype(np.uint8)
            image[y_offset:y_end, x_offset:x_end, 3] = np.clip(
                np.round(result_a * 255), 0, 255
            ).astype(np.uint8)

            # Track masks for global DoF
            cell_alpha = cell[:cell_h, :cell_w, 3].astype(np.bool_)
            combined_cytoplasm_mask[y_offset:y_end, x_offset:x_end] |= cell_alpha
            # Nucleus is the darkest part of the cell — approximate by dark pixels
            cell_rgb = cell[:cell_h, :cell_w, :3].astype(np.float64)
            cell_gray = cell_rgb.mean(axis=2)
            cell_nucleus_approx = (cell_gray < 150) & cell_alpha
            combined_nucleus_mask[y_offset:y_end, x_offset:x_end] |= cell_nucleus_approx

    # Cytoplasm = cell region minus nucleus region
    cytoplasm_mask = combined_cytoplasm_mask & ~combined_nucleus_mask

    # --- Apply global microscopy effects to the full composite ---

    # Stain variation (SPEC §7.4) — colour noise, stain gradient, precipitate
    image = _apply_gaussian_noise(image=image, rng=rng)
    image = _apply_uneven_staining(image=image, rng=rng)
    image = _apply_stain_precipitate(image=image, rng=rng)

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


def _apply_gaussian_noise(image: UInt8Array, rng: np.random.Generator) -> UInt8Array:
    """Apply stain colour noise for blood smear compositing."""
    from cell_gen.color.stain import apply_gaussian_noise as _ao

    return _ao(image=image, rng=rng)


def _apply_uneven_staining(image: UInt8Array, rng: np.random.Generator) -> UInt8Array:
    """Apply uneven staining for blood smear compositing."""
    from cell_gen.color.stain import apply_uneven_staining as _ao

    return _ao(image=image, rng=rng)


def _apply_stain_precipitate(image: UInt8Array, rng: np.random.Generator) -> UInt8Array:
    """Apply stain precipitate for blood smear compositing."""
    from cell_gen.color.stain import apply_stain_precipitate as _ao

    return _ao(image=image, rng=rng)
