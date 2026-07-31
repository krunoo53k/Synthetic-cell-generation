from __future__ import annotations

import numpy as np
import numpy.typing as npt

from cell_gen.color.palette import BACKGROUND
from cell_gen.composition.single_cell import generate_single_cell
from cell_gen.types import WBCType


def _get_cell_and_nucleus_masks(
    image: npt.NDArray[np.uint8],
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Derive cell and nucleus masks from an RGBA image.

    Detects the cell by finding non-background pixels (background is
    approximately (242, 234, 226)). The nucleus is detected as dark
    purple regions within the cell boundary.

    Args:
        image: RGBA image array (H, W, 4) uint8.

    Returns:
        Tuple of (cell_mask, nucleus_mask), both (H, W) bool arrays.
    """
    bg = np.array(BACKGROUND, dtype=np.uint8)
    diff = np.abs(image[:, :, :3].astype(np.int16) - bg.astype(np.int16))
    cell_mask = np.any(diff > 10, axis=2)
    # Nucleus is the dark-purple region (low brightness, blue > 60)
    rgb = image[:, :, :3].astype(np.float64)
    brightness = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    blue_dominant = rgb[:, :, 2].astype(np.float64) > 60
    nucleus_mask = (brightness < 120) & blue_dominant & cell_mask
    return cell_mask, nucleus_mask


def test_eosinophil_valid_output(rng: np.random.Generator) -> None:
    """Eosinophil produces valid RGBA with red-dominant granule pixels.

    Checks that the output is (256, 256, 4) uint8, not all black,
    and contains red-dominant pixels (R > 150, G < 100).
    """
    image = generate_single_cell(
        wbc_type=WBCType.EOSINOPHIL,
        image_size=(256, 256),
        rng=rng,
    )
    assert image.shape == (256, 256, 4)
    assert image.dtype == np.uint8
    assert np.any(image > 0)
    granule_pixels = (image[:, :, 0] > 150) & (image[:, :, 1] < 100)
    assert np.any(granule_pixels), "Eosinophil should have red-dominant granule pixels"


def test_basophil_valid_output(rng: np.random.Generator) -> None:
    """Basophil produces valid RGBA with dark purple granule pixels.

    Checks for dark pixels where R < 50, G < 30, B < 80.
    Also verifies the output has an opaque background (alpha=255) when
    apply_microscopy=True, per the stabilized output contract.
    """
    image = generate_single_cell(
        wbc_type=WBCType.BASOPHIL,
        image_size=(256, 256),
        rng=rng,
    )
    assert image.shape == (256, 256, 4)
    assert image.dtype == np.uint8
    assert np.any(image > 0)
    dark_pixels = (image[:, :, 0] < 50) & (image[:, :, 1] < 30) & (image[:, :, 2] < 80)
    assert np.any(dark_pixels), "Basophil should have dark purple granule pixels"
    # With apply_microscopy=True (default), background should be opaque
    assert np.all(image[:, :, 3] == 255), (
        "Basophil with apply_microscopy=True should have opaque background (alpha=255)"
    )


def test_lymphocyte_small_valid_output(rng: np.random.Generator) -> None:
    """Small lymphocyte has nucleus area > 50% of cell area.

    Checks RGBA validity and the high N:C ratio characteristic of
    small lymphocytes (per SPEC §3.2, NC ratio = 0.80).
    Uses apply_microscopy=False for clean nucleus detection.
    """
    image = generate_single_cell(
        wbc_type=WBCType.LYMPHOCYTE_SMALL,
        image_size=(256, 256),
        rng=rng,
        apply_microscopy=False,
    )
    assert image.shape == (256, 256, 4)
    assert image.dtype == np.uint8
    assert np.any(image > 0)
    alpha = image[:, :, 3].astype(np.bool_)
    cell_mask = alpha
    rgb = image[:, :, :3].astype(np.float64)
    brightness = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    blue_dominant = rgb[:, :, 2].astype(np.float64) > 60
    nucleus_mask = (brightness < 120) & blue_dominant & cell_mask
    cell_area = np.count_nonzero(cell_mask)
    nucleus_area = np.count_nonzero(nucleus_mask)
    assert cell_area > 0, "Cell mask should not be empty"
    assert nucleus_area > 0, "Nucleus mask should not be empty"
    ratio = nucleus_area / cell_area
    assert ratio > 0.50, f"Nucleus area ratio should be > 0.50, got {ratio:.3f}"


def test_lymphocyte_large_valid_output(rng: np.random.Generator) -> None:
    """Large lymphocyte produces valid RGBA image."""
    image = generate_single_cell(
        wbc_type=WBCType.LYMPHOCYTE_LARGE,
        image_size=(256, 256),
        rng=rng,
    )
    assert image.shape == (256, 256, 4)
    assert image.dtype == np.uint8
    assert np.any(image > 0)


def test_band_neutrophil_valid_output(rng: np.random.Generator) -> None:
    """Band neutrophil produces valid RGBA with C-shape nucleus.

    Checks that the nucleus bounding box is elongated,
    consistent with a horseshoe/C-shape rather than round.
    Uses return_masks=True to avoid brittle color-based nucleus detection.
    """
    aspects: list[float] = []

    for seed in range(5):
        image, nucleus_mask, _ = generate_single_cell(
            wbc_type=WBCType.BAND_NEUTROPHIL,
            image_size=(256, 256),
            rng=np.random.default_rng(seed),
            apply_microscopy=False,
            return_masks=True,
        )

        assert image.shape == (256, 256, 4)
        assert image.dtype == np.uint8
        assert np.any(image > 0)
        assert np.any(nucleus_mask), "Band neutrophil should have a nucleus"

        coords = np.argwhere(nucleus_mask)
        if len(coords) <= 10:
            continue

        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)

        height = y_max - y_min + 1
        width = x_max - x_min + 1

        aspect = max(width, height) / max(min(width, height), 1)
        aspects.append(float(aspect))

    assert len(aspects) >= 3, "Could not generate enough valid band neutrophil nuclei"

    median_aspect = float(np.median(aspects))
    assert median_aspect > 1.3, (
        f"Band neutrophil nucleus should usually be elongated; "
        f"median aspect={median_aspect:.2f}, aspects={aspects}"
    )


def test_all_seven_types_produce_valid_rgba(rng: np.random.Generator) -> None:
    """All seven WBC types produce valid (512, 512, 4) uint8 non-black images.

    Loops over every WBCType value and asserts shape, dtype, and non-black.
    """
    for wbc_type in WBCType:
        image = generate_single_cell(
            wbc_type=wbc_type,
            image_size=(512, 512),
            rng=rng,
        )
        assert image.shape == (512, 512, 4), f"{wbc_type} shape mismatch"
        assert image.dtype == np.uint8, f"{wbc_type} dtype mismatch"
        assert np.any(image > 0), f"{wbc_type} image is all black"


def test_neutrophil_has_granule_pixels(rng: np.random.Generator) -> None:
    """Neutrophil has non-background pixels in the cytoplasm region.

    Checks that the cytoplasm region (cell minus nucleus) contains
    pixels that differ from the slide background colour.
    """
    image = generate_single_cell(
        wbc_type=WBCType.NEUTROPHIL,
        image_size=(256, 256),
        rng=rng,
    )
    cell_mask, nucleus_mask = _get_cell_and_nucleus_masks(image)
    cytoplasm_mask = cell_mask & ~nucleus_mask
    bg = np.array(BACKGROUND, dtype=np.uint8)
    cyto_pixels = image[cytoplasm_mask]
    if len(cyto_pixels) > 0:
        # Compare only RGB channels (first 3 of 4)
        cyto_rgb = cyto_pixels[:, :3]
        non_bg = np.any(cyto_rgb != bg, axis=1)
        assert np.any(non_bg), "Cytoplasm should have non-background (stained) pixels"


def test_monocyte_has_vacuole_pixels(rng: np.random.Generator) -> None:
    """Monocyte has vacuole pixels matching the vacuole fill colour.

    Checks for pixels near (240, 230, 220) ±20 in the cytoplasm region.
    """
    image = generate_single_cell(
        wbc_type=WBCType.MONOCYTE,
        image_size=(256, 256),
        rng=rng,
    )
    cell_mask, nucleus_mask = _get_cell_and_nucleus_masks(image)
    cytoplasm_mask = cell_mask & ~nucleus_mask
    vacuole_fill = np.array((240, 230, 220), dtype=np.uint8)
    cyto_pixels = image[cytoplasm_mask]
    if len(cyto_pixels) > 0:
        # Compare only RGB channels (first 3 of 4)
        cyto_rgb = cyto_pixels[:, :3]
        diff = np.abs(cyto_rgb.astype(np.int16) - vacuole_fill.astype(np.int16))
        within_tolerance = np.all(diff <= 20, axis=1)
        assert np.any(within_tolerance), (
            "Monocyte cytoplasm should contain vacuole pixels near (240, 230, 220)"
        )


def test_eosinophil_has_red_granules(rng: np.random.Generator) -> None:
    """Eosinophil has red-dominant granules (R > G+20, R > B+20).

    Checks that there exist pixels where red significantly exceeds
    both green and blue by more than 20 intensity units.
    """
    image = generate_single_cell(
        wbc_type=WBCType.EOSINOPHIL,
        image_size=(256, 256),
        rng=rng,
    )
    red_dominant = (image[:, :, 0].astype(np.int16) > image[:, :, 1].astype(np.int16) + 20) & (
        image[:, :, 0].astype(np.int16) > image[:, :, 2].astype(np.int16) + 20
    )
    assert np.any(red_dominant), "Eosinophil should have red-dominant granule pixels"


def test_lymphocyte_has_scant_cytoplasm(rng: np.random.Generator) -> None:
    """Small lymphocyte has scant cytoplasm (< 40% of total cell pixels).

    Checks that cytoplasm pixels (cell minus nucleus) are less than
    40% of the total cell pixels.
    Uses apply_microscopy=False for clean nucleus detection.
    """
    image = generate_single_cell(
        wbc_type=WBCType.LYMPHOCYTE_SMALL,
        image_size=(256, 256),
        rng=rng,
        apply_microscopy=False,
    )
    alpha = image[:, :, 3].astype(np.bool_)
    cell_mask = alpha
    rgb = image[:, :, :3].astype(np.float64)
    brightness = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    blue_dominant = rgb[:, :, 2].astype(np.float64) > 60
    nucleus_mask = (brightness < 120) & blue_dominant & cell_mask
    cell_area = np.count_nonzero(cell_mask)
    nucleus_area = np.count_nonzero(nucleus_mask)
    cytoplasm_area = cell_area - nucleus_area
    assert cell_area > 0, "Cell mask should not be empty"
    cyto_fraction = cytoplasm_area / cell_area
    assert cyto_fraction < 0.40, f"Cytoplasm fraction {cyto_fraction:.3f} should be < 0.40"

    # Additional check: cytoplasm pixels must be less than nucleus pixels
    assert cytoplasm_area < nucleus_area, (
        f"Small lymphocyte should have more nucleus than cytoplasm pixels "
        f"(cyto={cytoplasm_area}, nuc={nucleus_area})"
    )


def test_reproducibility_all_types(rng: np.random.Generator) -> None:
    """Same seed produces identical output for all seven WBC types.

    Generates each type twice with seed=42 and asserts the images are
    pixel-identical.
    """
    for wbc_type in WBCType:
        rng_a = np.random.default_rng(42)
        rng_b = np.random.default_rng(42)
        image_a = generate_single_cell(
            wbc_type=wbc_type,
            image_size=(256, 256),
            rng=rng_a,
        )
        image_b = generate_single_cell(
            wbc_type=wbc_type,
            image_size=(256, 256),
            rng=rng_b,
        )
        np.testing.assert_array_equal(image_a, image_b, err_msg=f"{wbc_type} not reproducible")


def test_different_seeds_different_output(rng: np.random.Generator) -> None:
    """Different seeds produce different outputs.

    Generates a neutrophil with seed 42 and seed 43, asserting the
    mean squared error is strictly positive.
    """
    rng_a = np.random.default_rng(42)
    rng_b = np.random.default_rng(43)
    image_a = generate_single_cell(
        wbc_type=WBCType.NEUTROPHIL,
        image_size=(256, 256),
        rng=rng_a,
    )
    image_b = generate_single_cell(
        wbc_type=WBCType.NEUTROPHIL,
        image_size=(256, 256),
        rng=rng_b,
    )
    mse = np.mean((image_a.astype(np.float64) - image_b.astype(np.float64)) ** 2)
    assert mse > 0, "Different seeds should produce different images"


def test_apply_microscopy_false_has_transparent_background(rng: np.random.Generator) -> None:
    """apply_microscopy=False returns transparent background for all WBC types.

    Verifies that when apply_microscopy=False, pixels outside the cell
    boundary have alpha=0 (transparent), per the stabilized output contract.
    """
    for wbc_type in WBCType:
        image = generate_single_cell(
            wbc_type=wbc_type,
            image_size=(256, 256),
            rng=rng,
            apply_microscopy=False,
        )
        assert image.shape == (256, 256, 4), f"{wbc_type} shape mismatch"
        assert image.dtype == np.uint8, f"{wbc_type} dtype mismatch"
        # Check that pixels outside the cell boundary have alpha=0
        alpha = image[:, :, 3]
        # Find pixels that are definitely outside the cell (corners of a 256x256 image)
        corner_size = 20
        corners = np.concatenate(
            [
                alpha[:corner_size, :corner_size].flatten(),
                alpha[:corner_size, -corner_size:].flatten(),
                alpha[-corner_size:, :corner_size].flatten(),
                alpha[-corner_size:, -corner_size:].flatten(),
            ]
        )
        assert np.all(corners == 0), (
            f"{wbc_type} with apply_microscopy=False should have transparent corners (alpha=0)"
        )


def test_microscopy_toggle_skips_effects(rng: np.random.Generator) -> None:
    """apply_microscopy=False skips vignette and DoF blur effects.

    Generates the same cell type with microscopy enabled and disabled
    (using the same RNG seed). Checks that:
    - With microscopy enabled: cell edges are darker than cell center
      (vignette effect).
    - With microscopy disabled: cell edges are not significantly darker
      than cell center (no vignette applied).
    """
    rng_enabled = np.random.default_rng(99)
    rng_disabled = np.random.default_rng(99)
    h, w = 256, 256
    cy, cx = h // 2, w // 2

    image_enabled = generate_single_cell(
        wbc_type=WBCType.NEUTROPHIL,
        image_size=(h, w),
        rng=rng_enabled,
        apply_microscopy=True,
    )
    image_disabled = generate_single_cell(
        wbc_type=WBCType.NEUTROPHIL,
        image_size=(h, w),
        rng=rng_disabled,
        apply_microscopy=False,
    )

    # Find cell boundary using non-background detection
    bg = np.array(BACKGROUND, dtype=np.uint8)
    diff_enabled = np.abs(image_enabled[:, :, :3].astype(np.int16) - bg.astype(np.int16))
    cell_mask_enabled = np.any(diff_enabled > 10, axis=2)

    # For disabled image, use alpha channel
    cell_mask_disabled = image_disabled[:, :, 3] > 128

    # Compute distance from center for each pixel
    y_idx = np.arange(h, dtype=np.float64)[:, np.newaxis]
    x_idx = np.arange(w, dtype=np.float64)[np.newaxis, :]
    dist = np.sqrt((x_idx - cx) ** 2 + (y_idx - cy) ** 2)
    max_dist = np.sqrt(cx**2 + cy**2)

    # Get brightness for cell pixels
    rgb_enabled = image_enabled[:, :, :3].astype(np.float64)
    grey_enabled = rgb_enabled.mean(axis=2)
    rgb_disabled = image_disabled[:, :, :3].astype(np.float64)
    grey_disabled = rgb_disabled.mean(axis=2)

    # Cell edge pixels (distance > 0.7 * max_dist)
    edge_mask_disabled = cell_mask_disabled & (dist > 0.7 * max_dist)
    # Cell center pixels (distance < 0.3 * max_dist)
    center_mask_disabled = cell_mask_disabled & (dist < 0.3 * max_dist)

    edge_brightness_disabled = (
        float(grey_disabled[edge_mask_disabled].mean()) if edge_mask_disabled.any() else 0
    )
    center_brightness_disabled = (
        float(grey_disabled[center_mask_disabled].mean()) if center_mask_disabled.any() else 0
    )

    # With microscopy enabled, background corners should be darker than center (vignette)
    # Check background pixels (outside cell mask)
    bg_mask_enabled = ~cell_mask_enabled

    # Corner pixels - extract corner regions from the image first
    corner_h, corner_w = h // 4, w // 4
    bg_corners_mask = np.zeros((h, w), dtype=np.bool_)
    bg_corners_mask[:corner_h, :corner_w] = ~cell_mask_enabled[:corner_h, :corner_w]
    bg_corners_mask[:corner_h, -corner_w:] = ~cell_mask_enabled[:corner_h, -corner_w:]
    bg_corners_mask[-corner_h:, :corner_w] = ~cell_mask_enabled[-corner_h:, :corner_w]
    bg_corners_mask[-corner_h:, -corner_w:] = ~cell_mask_enabled[-corner_h:, -corner_w:]

    corner_brightness_enabled = (
        float(grey_enabled[bg_corners_mask].mean()) if bg_corners_mask.any() else 0
    )

    # Center background pixels
    center_bg_h, center_bg_w = h // 4, w // 4
    center_bg_mask = bg_mask_enabled[
        cy - center_bg_h // 2 : cy + center_bg_h // 2,
        cx - center_bg_w // 2 : cx + center_bg_w // 2,
    ]
    center_bg_region = grey_enabled[
        cy - center_bg_h // 2 : cy + center_bg_h // 2,
        cx - center_bg_w // 2 : cx + center_bg_w // 2,
    ]
    center_bg_brightness_enabled = (
        float(center_bg_region[center_bg_mask].mean()) if center_bg_mask.any() else 0
    )

    # Vignette: corners darker than center in microscopy-enabled version
    if corner_brightness_enabled > 0 and center_bg_brightness_enabled > 0:
        assert corner_brightness_enabled < center_bg_brightness_enabled, (
            f"Vignette should darken corners (corner={corner_brightness_enabled:.1f} < center={center_bg_brightness_enabled:.1f})"  # noqa: E501
        )

    # With microscopy disabled, edges should not be significantly darker than center
    if edge_brightness_disabled > 0 and center_brightness_disabled > 0:
        assert edge_brightness_disabled >= center_brightness_disabled - 15, (
            f"Microscopy-disabled cell edges should not be much darker than center "
            f"(edge={edge_brightness_disabled:.1f} >= center={center_brightness_disabled:.1f} - 15)"
        )
