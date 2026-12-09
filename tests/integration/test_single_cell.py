from __future__ import annotations

import numpy as np
import pytest

from cell_gen.composition.single_cell import generate_single_cell
from cell_gen.types import WBCType


def test_generate_single_cell_neutrophil(rng: np.random.Generator) -> None:
    """Neutrophil pipeline produces valid RGBA image."""
    result = generate_single_cell(
        wbc_type=WBCType.NEUTROPHIL,
        image_size=(256, 256),
        rng=rng,
    )
    assert result.shape == (256, 256, 4)
    assert result.dtype == np.uint8
    assert np.any(result > 0)  # Not all black


def test_generate_single_cell_monocyte(rng: np.random.Generator) -> None:
    """Monocyte pipeline produces valid RGBA image."""
    result = generate_single_cell(
        wbc_type=WBCType.MONOCYTE,
        image_size=(256, 256),
        rng=rng,
    )
    assert result.shape == (256, 256, 4)
    assert result.dtype == np.uint8
    assert np.any(result > 0)


def test_generate_single_cell_reproducible(rng: np.random.Generator) -> None:
    """Same seed produces identical output."""
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)
    result1 = generate_single_cell(
        wbc_type=WBCType.NEUTROPHIL,
        image_size=(256, 256),
        rng=rng1,
    )
    result2 = generate_single_cell(
        wbc_type=WBCType.NEUTROPHIL,
        image_size=(256, 256),
        rng=rng2,
    )
    np.testing.assert_array_equal(result1, result2)


# Non-square sizes matching the real blood-cell dataset dimensions.
# Finding X3 of the baseline report: generate_single_cell with image_size
# (360, 363) crashed inside the perlin fractal-noise adapter (via
# apply_ground_glass_texture). Regression coverage for ALL cell types.
_NON_SQUARE_SIZES: list[tuple[int, int]] = [(360, 363), (363, 360)]


@pytest.mark.parametrize("wbc_type", list(WBCType))
@pytest.mark.parametrize("image_size", _NON_SQUARE_SIZES)
def test_generate_single_cell_non_square_all_types(
    wbc_type: WBCType, image_size: tuple[int, int]
) -> None:
    """Every WBC type generates a valid RGBA image at non-square sizes."""
    h, w = image_size
    result = generate_single_cell(
        wbc_type=wbc_type,
        image_size=image_size,
        rng=np.random.default_rng(11),
    )
    assert result.shape == (h, w, 4)
    assert result.dtype == np.uint8
    assert np.all(np.isfinite(result.astype(np.float64)))
    assert np.any(result > 0)  # Not all black
