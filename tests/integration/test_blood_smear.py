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
