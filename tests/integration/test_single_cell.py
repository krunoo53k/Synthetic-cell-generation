from __future__ import annotations

import numpy as np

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
