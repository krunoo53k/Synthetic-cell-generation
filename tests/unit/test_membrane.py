from __future__ import annotations

import numpy as np

from cell_gen.nucleus.membrane import render_nuclear_membrane


def test_render_nuclear_membrane_returns_rgba(rng: np.random.Generator) -> None:
    """Nuclear membrane returns RGBA array."""
    mask = np.zeros((64, 64), dtype=np.bool_)
    mask[16:48, 16:48] = True
    result = render_nuclear_membrane(
        nucleus_mask=mask,
        color=(60, 20, 80),
    )
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.uint8
    assert result.shape == (64, 64, 4)


def test_render_nuclear_membrane_boundary_only(rng: np.random.Generator) -> None:
    """Nuclear membrane is only at the boundary."""
    mask = np.zeros((64, 64), dtype=np.bool_)
    mask[16:48, 16:48] = True
    result = render_nuclear_membrane(
        nucleus_mask=mask,
        color=(60, 20, 80),
    )
    # Center should be zero (not membrane)
    assert np.all(result[20:44, 20:44, 0] == 0)
    # Boundary should have non-zero values
    assert np.any(result[16:48, 16:48, 0] > 0)
