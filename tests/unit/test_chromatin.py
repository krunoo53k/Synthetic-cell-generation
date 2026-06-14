from __future__ import annotations

import numpy as np

from cell_gen.nucleus.chromatin import generate_chromatin_texture
from cell_gen.types import WBCType


def test_generate_chromatin_texture_returns_uint8(rng: np.random.Generator) -> None:
    """Chromatin texture returns uint8 array."""
    mask = np.zeros((64, 64), dtype=np.bool_)
    mask[16:48, 16:48] = True
    result = generate_chromatin_texture(
        nucleus_mask=mask,
        wbc_type=WBCType.NEUTROPHIL,
        rng=rng,
    )
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.uint8
    assert result.shape == (64, 64)


def test_generate_chromatin_texture_respects_mask(rng: np.random.Generator) -> None:
    """Chromatin texture is zero outside nucleus mask."""
    mask = np.zeros((64, 64), dtype=np.bool_)
    mask[16:48, 16:48] = True
    result = generate_chromatin_texture(
        nucleus_mask=mask,
        wbc_type=WBCType.NEUTROPHIL,
        rng=rng,
    )
    assert np.all(result[0:16, :] == 0)
    assert np.all(result[48:, :] == 0)
    assert np.all(result[:, 0:16] == 0)
    assert np.all(result[:, 48:] == 0)
