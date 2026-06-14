from __future__ import annotations

import numpy as np

from cell_gen.nucleus.shapes import generate_nucleus_shape
from cell_gen.types import WBCType


def test_generate_nucleus_shape_neutrophil_returns_list(rng: np.random.Generator) -> None:
    """Neutrophil nucleus returns list of lobe arrays."""
    result = generate_nucleus_shape(
        wbc_type=WBCType.NEUTROPHIL,
        cell_radius_px=50.0,
        rng=rng,
    )
    assert isinstance(result, list)
    assert len(result) >= 2  # Neutrophils have 2-5 lobes


def test_generate_nucleus_shape_monocyte_returns_array(rng: np.random.Generator) -> None:
    """Monocyte nucleus returns single array."""
    result = generate_nucleus_shape(
        wbc_type=WBCType.MONOCYTE,
        cell_radius_px=50.0,
        rng=rng,
    )
    assert isinstance(result, np.ndarray)
    assert result.ndim == 2
    assert result.shape[1] == 2  # (x, y) pairs


def test_generate_nucleus_shape_all_types(rng: np.random.Generator) -> None:
    """All WBC types produce valid nucleus shapes."""
    for wbc_type in WBCType:
        result = generate_nucleus_shape(
            wbc_type=wbc_type,
            cell_radius_px=50.0,
            rng=rng,
        )
        if isinstance(result, list):
            for lobe in result:
                assert isinstance(lobe, np.ndarray)
                assert lobe.ndim == 2
                assert lobe.shape[1] == 2
        else:
            assert isinstance(result, np.ndarray)
            assert result.ndim == 2
            assert result.shape[1] == 2
