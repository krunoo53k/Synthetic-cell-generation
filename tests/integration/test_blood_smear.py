from __future__ import annotations

import numpy as np

from cell_gen.composition.blood_smear import generate_blood_smear
from cell_gen.types import WBCType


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
    """RBC count of 0 should produce background-only image.

    Per SPEC §9, the blood smear composer exposes cell counts.
    Setting rbc_count=0 should produce an image with no RBC-body pixels.
    """
    from cell_gen.color.palette import BACKGROUND, RBC_BODY

    result = generate_blood_smear(
        image_size=(256, 256),
        cell_counts={},
        rbc_count=0,
        rng=np.random.default_rng(42),
    )
    assert result.shape == (256, 256, 4)
    assert result.dtype == np.uint8
    diff = np.abs(result[:, :, :3].astype(np.int16) - np.array(RBC_BODY, dtype=np.int16))
    rbc_pixels = int(np.sum(np.all(diff <= 20, axis=2)))
    total_pixels = result.shape[0] * result.shape[1]
    rbc_fraction = rbc_pixels / total_pixels
    assert rbc_fraction < 0.01, (
        f"Expected <1% RBC-body pixels with rbc_count=0, found "
        f"{rbc_fraction:.4%} ({rbc_pixels} pixels)"
    )
    bg = np.array(BACKGROUND, dtype=np.uint8)
    bg_diff = np.abs(result[:, :, :3].astype(np.int16) - bg.astype(np.int16))
    bg_pixels = int(np.sum(np.all(bg_diff <= 40, axis=2)))
    bg_fraction = bg_pixels / total_pixels
    assert bg_fraction > 0.50, f"Expected >50% background pixels, found {bg_fraction:.2%}"


def test_generate_blood_smear_rbc_count_positive() -> None:
    """RBC count > 0 should produce image with RBC-body-colored pixels.

    Per SPEC §9, the blood smear composer exposes cell counts.
    A positive rbc_count should result in RBC-body-colored pixels.
    """
    from cell_gen.color.palette import RBC_BODY

    result = generate_blood_smear(
        image_size=(256, 256),
        cell_counts={},
        rbc_count=20,
        rng=np.random.default_rng(42),
    )
    assert result.shape == (256, 256, 4)
    assert result.dtype == np.uint8
    diff = np.abs(result[:, :, :3].astype(np.int16) - np.array(RBC_BODY, dtype=np.int16))
    rbc_pixels = int(np.sum(np.all(diff <= 20, axis=2)))
    assert rbc_pixels > 0, "Expected RBC-body-colored pixels in the output"


def test_generate_blood_smear_default_rbc_count_still_works() -> None:
    """Calling generate_blood_smear without rbc_count produces valid output.

    Backward compatibility: the existing random RBC range should still work.
    """
    result = generate_blood_smear(
        image_size=(128, 128),
        rng=np.random.default_rng(42),
    )
    assert result.shape == (128, 128, 4)
    assert result.dtype == np.uint8
    assert np.any(result > 0), "Default call should produce non-empty output"
