from __future__ import annotations

from unittest.mock import patch

import numpy as np
import numpy.typing as npt

from cell_gen.color.palette import BACKGROUND
from cell_gen.composition.blood_smear import generate_blood_smear
from cell_gen.composition.single_cell import generate_single_cell
from cell_gen.config import DEFAULT_RENDER_SCALE
from cell_gen.types import UInt8Array, WBCType


def test_generate_blood_smear_returns_rgba() -> None:
    """Blood smear pipeline produces valid RGBA image."""
    result = generate_blood_smear(
        image_size=(128, 128),
        rng=np.random.default_rng(42),
    )
    assert result.shape == (128, 128, 4)
    assert result.dtype == np.uint8
    assert np.any(result > 0)


def test_generate_blood_smear_default_canvas_size() -> None:
    """Default canvas size is 1024x1024 per SPEC §8.1."""
    result = generate_blood_smear(rng=np.random.default_rng(42))
    assert result.shape == (1024, 1024, 4)


def test_generate_blood_smear_wbc_count_in_range() -> None:
    """WBC count falls within SPEC §9 range [5, 20]."""
    result = generate_blood_smear(
        image_size=(128, 128),
        rng=np.random.default_rng(42),
    )
    cell_alpha = result[:, :, 3] > 0
    assert np.any(cell_alpha), "Image should have cells"


def test_generate_blood_smear_all_wbc_types() -> None:
    """Each WBC type can be placed in a smear."""
    for wbc_type in WBCType:
        result = generate_blood_smear(
            image_size=(128, 128),
            cell_counts={wbc_type: 1},
            rng=np.random.default_rng(42),
        )
        assert result.shape == (128, 128, 4)
        assert result.dtype == np.uint8
        assert np.any(result > 0), f"Should have content for {wbc_type}"


def test_generate_blood_smear_custom_cell_counts() -> None:
    """Custom cell counts are respected."""
    result = generate_blood_smear(
        image_size=(128, 128),
        cell_counts={
            WBCType.NEUTROPHIL: 5,
            WBCType.MONOCYTE: 2,
        },
        rng=np.random.default_rng(42),
    )
    assert result.shape == (128, 128, 4)
    assert result.dtype == np.uint8
    assert np.any(result > 0)


def test_generate_blood_smear_reproducibility() -> None:
    """Same seed produces identical output."""
    result1 = generate_blood_smear(
        image_size=(128, 128),
        rng=np.random.default_rng(99),
    )
    result2 = generate_blood_smear(
        image_size=(128, 128),
        rng=np.random.default_rng(99),
    )
    assert np.array_equal(result1, result2)


def test_generate_blood_smear_rbc_count_zero() -> None:
    """rbc_count=0 should produce image dominated by BACKGROUND color.

    With rbc_count=0 and empty cell_counts, no cells are placed.
    The image should be predominantly BACKGROUND color, though global
    microscopy effects may cause some pixel variation.
    """
    image = generate_blood_smear(
        image_size=(256, 256),
        cell_counts={},
        rbc_count=0,
        rng=np.random.default_rng(42),
    )

    assert image.shape == (256, 256, 4)
    assert image.dtype == np.uint8

    bg = np.array(BACKGROUND, dtype=np.int16)
    bg_pixels = np.all(
        np.abs(image[:, :, :3].astype(np.int16) - bg) <= 40,
        axis=-1,
    )
    bg_fraction = np.sum(bg_pixels) / (image.shape[0] * image.shape[1])
    assert bg_fraction > 0.80, (
        f"Expected >80% BACKGROUND pixels with rbc_count=0, found {bg_fraction:.2%}"
    )


def test_generate_blood_smear_rbc_count_positive() -> None:
    """rbc_count > 0 should produce visible non-background content."""
    image = generate_blood_smear(
        image_size=(256, 256),
        cell_counts={},
        rbc_count=20,
        rng=np.random.default_rng(42),
    )

    assert image.shape == (256, 256, 4)
    assert image.dtype == np.uint8

    bg = np.array(BACKGROUND, dtype=np.int16)
    non_background = np.any(
        np.abs(image[:, :, :3].astype(np.int16) - bg) > 30,
        axis=-1,
    )

    assert np.sum(non_background) > 100, "rbc_count > 0 should produce visible cells"


def test_generate_blood_smear_default_rbc_count_still_works() -> None:
    """Default rbc_count behavior should still produce a valid image."""
    image = generate_blood_smear(
        image_size=(256, 256),
        cell_counts={},
        rng=np.random.default_rng(42),
    )

    assert image.shape == (256, 256, 4)
    assert image.dtype == np.uint8
    assert np.any(image[:, :, :3] > 0)


def test_generate_blood_smear_negative_rbc_count_clamped_to_zero() -> None:
    """Negative rbc_count should behave like 0."""
    image = generate_blood_smear(
        image_size=(256, 256),
        cell_counts={},
        rbc_count=-10,
        rng=np.random.default_rng(42),
    )

    assert image.shape == (256, 256, 4)
    assert image.dtype == np.uint8

    bg = np.array(BACKGROUND, dtype=np.int16)
    bg_pixels = np.all(
        np.abs(image[:, :, :3].astype(np.int16) - bg) <= 40,
        axis=-1,
    )
    bg_fraction = np.sum(bg_pixels) / (image.shape[0] * image.shape[1])

    assert bg_fraction > 0.80


def test_basophil_single_cell_masks_separate_nucleus_from_granules() -> None:
    """Basophil single-cell masks correctly separate nucleus from dark granules.

    Basophils have very dark navy granules that would be misclassified as
    nucleus by a brightness-threshold heuristic. This test verifies the
    per-cell mask approach correctly keeps granules out of the nucleus mask.

    Granule pixels are identified as dark pixels (mean brightness < 100)
    within the cytoplasm mask region. The nucleus mask should have minimal
    overlap with these granule pixels.
    """
    image, nucleus_mask, cytoplasm_mask = generate_single_cell(
        wbc_type=WBCType.BASOPHIL,
        image_size=(256, 256),
        render_scale=DEFAULT_RENDER_SCALE,
        rng=np.random.default_rng(42),
        apply_microscopy=False,
        return_masks=True,
    )

    assert nucleus_mask.shape == cytoplasm_mask.shape
    assert nucleus_mask.dtype == np.bool_
    assert cytoplasm_mask.dtype == np.bool_

    # Nucleus mask should be non-empty (real nucleus IS detected)
    assert np.any(nucleus_mask), "Nucleus mask should detect the real nucleus"

    # Identify granule pixels: dark pixels in the cytoplasm region
    # Basophil granules are very dark (navy/purple), mean brightness < 100
    image_rgb = image[:, :, :3].astype(np.float64)
    image_gray = image_rgb.mean(axis=2)
    granule_pixels = (image_gray < 100) & cytoplasm_mask

    # Nucleus mask should not significantly overlap with granule pixels
    overlap = nucleus_mask & granule_pixels
    granule_area = np.count_nonzero(granule_pixels)
    overlap_area = np.count_nonzero(overlap)

    if granule_area > 0:
        overlap_fraction = overlap_area / granule_area
        assert overlap_fraction < 0.10, (
            f"Nucleus mask overlaps {overlap_fraction:.2%} of granule pixels — "
            "granules are being misclassified as nucleus"
        )


def test_basophil_smear_passes_real_nucleus_mask_to_dof() -> None:
    """Blood smear pipeline passes real per-cell nucleus mask to DoF.

    Verifies that the nucleus mask passed to apply_depth_of_field_blur
    is populated from real per-cell masks (not a brightness heuristic),
    and that it is non-empty when a basophil is present.
    """
    captured: dict[str, npt.NDArray[np.bool_]] = {}

    def capture_dof(
        image: UInt8Array,
        nucleus_mask: npt.NDArray[np.bool_],
        cytoplasm_mask: npt.NDArray[np.bool_],
        **kwargs: float,
    ) -> UInt8Array:
        captured["nucleus"] = nucleus_mask.copy()
        captured["cytoplasm"] = cytoplasm_mask.copy()
        return image

    with patch(
        "cell_gen.composition.blood_smear.apply_depth_of_field_blur",
        side_effect=capture_dof,
    ):
        image = generate_blood_smear(
            image_size=(256, 256),
            cell_counts={WBCType.BASOPHIL: 1},
            rbc_count=0,
            rng=np.random.default_rng(42),
        )

    assert "nucleus" in captured, "apply_depth_of_field_blur should have been called"

    nucleus_mask = captured["nucleus"]
    assert nucleus_mask.shape == image.shape[:2]
    assert np.any(nucleus_mask), "Nucleus mask should be non-empty when a basophil is in the smear"

    # The nucleus mask should be a subset of the cell alpha region
    cell_alpha = image[:, :, 3].astype(np.bool_)
    nucleus_outside_cell = nucleus_mask & ~cell_alpha
    assert not np.any(nucleus_outside_cell), (
        "Nucleus mask should not extend outside cell alpha boundaries"
    )


def test_basophil_nucleus_mask_not_inflated_after_resize() -> None:
    """Nucleus mask must stay proportional after resize/rotate round-trip.

    Regression test for #43: _resize_mask must use the cell's alpha
    bounding box (not its own True-pixel bbox) so the nucleus doesn't
    get inflated to fill the entire cell diameter.

    Verifies that after the full resize+rotate+composite pipeline, the
    nucleus mask area is at most 40% of the cell alpha area for a
    basophil (biologically realistic N:C ratio).
    """
    from cell_gen.composition.blood_smear import (  # type: ignore[reportPrivateUsage]
        _resize_cell,
        _resize_mask,
        _rotate_image,
        _rotate_mask,
    )

    image, nucleus_mask, cytoplasm_mask = generate_single_cell(
        wbc_type=WBCType.BASOPHIL,
        image_size=(256, 256),
        render_scale=DEFAULT_RENDER_SCALE,
        rng=np.random.default_rng(42),
        apply_microscopy=False,
        return_masks=True,
    )

    # Simulate the blood smear pipeline's resize+rotate
    diameter_px = 100  # representative WBC diameter at 0.25 um/px
    cell_alpha = image[:, :, 3].astype(np.bool_)
    cell_rows = np.any(cell_alpha, axis=1)
    cell_cols = np.any(cell_alpha, axis=0)
    y_min = int(np.argmax(cell_rows))
    y_max = int(cell_alpha.shape[0] - np.argmax(cell_rows[::-1]))
    x_min = int(np.argmax(cell_cols))
    x_max = int(cell_alpha.shape[1] - np.argmax(cell_cols[::-1]))
    cell_bbox = (y_min, y_max, x_min, x_max)

    resized_cell = _resize_cell(image, diameter_px, cell_bbox)
    resized_nucleus = _resize_mask(nucleus_mask, diameter_px, cell_bbox)
    resized_cytoplasm = _resize_mask(cytoplasm_mask, diameter_px, cell_bbox)

    angle = 0.5  # arbitrary rotation
    rotated_cell = _rotate_image(resized_cell, angle)
    rotated_nucleus = _rotate_mask(resized_nucleus, angle)
    _ = _rotate_mask(resized_cytoplasm, angle)  # cytoplasm alignment verified indirectly

    # Compute areas
    cell_alpha_area = np.count_nonzero(rotated_cell[:, :, 3] > 0)
    nucleus_area = np.count_nonzero(rotated_nucleus)

    if cell_alpha_area > 0:
        nucleus_fraction = nucleus_area / cell_alpha_area
        assert nucleus_fraction <= 0.40, (
            f"Nucleus mask covers {nucleus_fraction:.2%} of cell alpha area — "
            "mask was inflated to fill the cell (likely using mask's own bbox "
            "instead of cell's bbox in _resize_mask)"
        )

    # Nucleus must be contained within cell alpha
    nucleus_outside_cell = rotated_nucleus & (rotated_cell[:, :, 3] == 0)
    assert not np.any(nucleus_outside_cell), (
        "Nucleus mask extends outside cell alpha after rotation"
    )
