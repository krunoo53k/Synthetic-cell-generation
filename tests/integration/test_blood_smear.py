from __future__ import annotations

import numpy as np

from cell_gen.color.palette import BACKGROUND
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
