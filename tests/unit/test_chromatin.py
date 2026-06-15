from __future__ import annotations

import numpy as np

from cell_gen.config import CHROMATIN_PARAMS
from cell_gen.nucleus.chromatin import generate_chromatin_texture
from cell_gen.types import WBCType


def test_generate_chromatin_texture_returns_uint8(rng: np.random.Generator) -> None:
    """Chromatin texture returns uint8 RGB array."""
    mask = np.zeros((64, 64), dtype=np.bool_)
    mask[16:48, 16:48] = True
    result = generate_chromatin_texture(
        nucleus_mask=mask,
        wbc_type=WBCType.NEUTROPHIL,
        rng=rng,
    )
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.uint8
    assert result.shape == (64, 64, 3)


def test_generate_chromatin_texture_respects_mask(rng: np.random.Generator) -> None:
    """Chromatin texture is zero outside nucleus mask."""
    mask = np.zeros((64, 64), dtype=np.bool_)
    mask[16:48, 16:48] = True
    result = generate_chromatin_texture(
        nucleus_mask=mask,
        wbc_type=WBCType.NEUTROPHIL,
        rng=rng,
    )
    assert np.all(result[0:16, :, :] == 0)
    assert np.all(result[48:, :, :] == 0)
    assert np.all(result[:, 0:16, :] == 0)
    assert np.all(result[:, 48:, :] == 0)


def test_generate_chromatin_texture_two_tone(rng: np.random.Generator) -> None:
    """Chromatin inside the mask uses exactly two colours."""
    mask = np.zeros((64, 64), dtype=np.bool_)
    mask[16:48, 16:48] = True
    result = generate_chromatin_texture(
        nucleus_mask=mask,
        wbc_type=WBCType.NEUTROPHIL,
        rng=rng,
    )
    interior = result[16:48, 16:48, :]
    unique = np.unique(interior.reshape(-1, 3), axis=0)
    assert len(unique) == 2


def test_generate_chromatin_texture_per_type_colours(rng: np.random.Generator) -> None:
    """Each cell type uses its configured dark/light colours."""
    mask = np.zeros((64, 64), dtype=np.bool_)
    mask[16:48, 16:48] = True
    for wbc_type in WBCType:
        result = generate_chromatin_texture(
            nucleus_mask=mask,
            wbc_type=wbc_type,
            rng=rng,
        )
        params = CHROMATIN_PARAMS[wbc_type]
        dark = np.array(params.color_dark, dtype=np.uint8)
        light = np.array(params.color_light, dtype=np.uint8)
        interior = result[16:48, 16:48, :]
        unique = np.unique(interior.reshape(-1, 3), axis=0)
        assert np.array_equal(unique[0], dark) or np.array_equal(unique[0], light)
        assert np.array_equal(unique[1], dark) or np.array_equal(unique[1], light)
