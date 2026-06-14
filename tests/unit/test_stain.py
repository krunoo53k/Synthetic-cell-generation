from __future__ import annotations

import numpy as np

from cell_gen.color.stain import (
    apply_gaussian_noise,
    apply_stain_precipitate,
    apply_uneven_staining,
)


def test_apply_gaussian_noise_preserves_shape(rng: np.random.Generator) -> None:
    """Gaussian noise preserves image shape."""
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    result = apply_gaussian_noise(image, rng)
    assert result.shape == (64, 64, 3)
    assert result.dtype == np.uint8


def test_apply_stain_precipitate_preserves_shape(rng: np.random.Generator) -> None:
    """Stain precipitate preserves image shape."""
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    result = apply_stain_precipitate(image, rng=rng)
    assert result.shape == (64, 64, 3)


def test_apply_uneven_staining_preserves_shape(rng: np.random.Generator) -> None:
    """Uneven staining preserves image shape."""
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    result = apply_uneven_staining(image, rng)
    assert result.shape == (64, 64, 3)
