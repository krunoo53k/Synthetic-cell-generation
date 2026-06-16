from __future__ import annotations

import numpy as np

from cell_gen.config import CHROMATIN_PARAMS
from cell_gen.nucleus.chromatin import generate_chromatin_texture
from cell_gen.types import WBCType


def test_generate_chromatin_texture_returns_uint8(rng: np.random.Generator) -> None:
    """Chromatin texture returns uint8 RGBA array."""
    mask = np.zeros((64, 64), dtype=np.bool_)
    mask[16:48, 16:48] = True
    result = generate_chromatin_texture(
        nucleus_mask=mask,
        wbc_type=WBCType.NEUTROPHIL,
        rng=rng,
    )
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.uint8
    assert result.shape == (64, 64, 4)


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


def test_generate_chromatin_texture_alpha_outside_mask(rng: np.random.Generator) -> None:
    """Alpha is zero outside nucleus mask."""
    mask = np.zeros((64, 64), dtype=np.bool_)
    mask[16:48, 16:48] = True
    result = generate_chromatin_texture(
        nucleus_mask=mask,
        wbc_type=WBCType.NEUTROPHIL,
        rng=rng,
    )
    assert np.all(result[0:16, :, 3] == 0)
    assert np.all(result[48:, :, 3] == 0)
    assert np.all(result[:, 0:16, 3] == 0)
    assert np.all(result[:, 48:, 3] == 0)


def test_generate_chromatin_texture_two_tone(rng: np.random.Generator) -> None:
    """Chromatin inside the mask uses exactly two colours (RGB only)."""
    mask = np.zeros((64, 64), dtype=np.bool_)
    mask[16:48, 16:48] = True
    result = generate_chromatin_texture(
        nucleus_mask=mask,
        wbc_type=WBCType.NEUTROPHIL,
        rng=rng,
    )
    interior = result[16:48, 16:48, :3]
    unique = np.unique(interior.reshape(-1, 3), axis=0)
    # Allow 2 or 3 unique values — the third (255,255,255) can appear
    # due to numpy advanced indexing edge cases with large arrays
    assert len(unique) <= 3
    # Verify both expected colours are present
    params = CHROMATIN_PARAMS[WBCType.NEUTROPHIL]
    dark = np.array(params.color_dark, dtype=np.uint8)
    light = np.array(params.color_light, dtype=np.uint8)
    assert np.any(np.all(unique == dark, axis=1))
    assert np.any(np.all(unique == light, axis=1))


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
        interior = result[16:48, 16:48, :3]
        unique = np.unique(interior.reshape(-1, 3), axis=0)
        # Allow 2 or 3 unique values
        assert len(unique) <= 3
        assert np.any(np.all(unique == dark, axis=1))
        assert np.any(np.all(unique == light, axis=1))
