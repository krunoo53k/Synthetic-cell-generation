from __future__ import annotations

import numpy as np

from cell_gen.cytoplasm.fill import render_cytoplasm
from cell_gen.cytoplasm.texture import apply_ground_glass_texture
from cell_gen.types import WBCType


def test_render_cytoplasm_returns_rgba(rng: np.random.Generator) -> None:
    """Cytoplasm rendering returns RGBA array."""
    cell_mask = np.zeros((64, 64), dtype=np.bool_)
    cell_mask[8:56, 8:56] = True
    nucleus_mask = np.zeros((64, 64), dtype=np.bool_)
    nucleus_mask[20:44, 20:44] = True
    result = render_cytoplasm(
        cell_mask=cell_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=WBCType.NEUTROPHIL,
        rng=rng,
    )
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.uint8
    assert result.shape == (64, 64, 4)


def test_render_cytoplasm_zero_in_nucleus(rng: np.random.Generator) -> None:
    """Cytoplasm is zero in nucleus region."""
    cell_mask = np.zeros((64, 64), dtype=np.bool_)
    cell_mask[8:56, 8:56] = True
    nucleus_mask = np.zeros((64, 64), dtype=np.bool_)
    nucleus_mask[20:44, 20:44] = True
    result = render_cytoplasm(
        cell_mask=cell_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=WBCType.NEUTROPHIL,
        rng=rng,
    )
    assert np.all(result[20:44, 20:44] == 0)


def test_apply_ground_glass_texture_preserves_shape(rng: np.random.Generator) -> None:
    """Ground glass texture preserves image shape."""
    image = np.zeros((64, 64, 4), dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.bool_)
    mask[16:48, 16:48] = True
    result = apply_ground_glass_texture(
        image=image,
        mask=mask,
        wbc_type=WBCType.MONOCYTE,
        rng=rng,
    )
    assert result.shape == (64, 64, 4)


def test_ground_glass_texture_only_applies_to_monocytes(rng: np.random.Generator) -> None:
    """Ground-glass texture must only modify monocyte cytoplasm."""
    image = np.full((64, 64, 4), 128, dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.bool_)
    mask[16:48, 16:48] = True

    non_monocyte_types = [
        WBCType.NEUTROPHIL,
        WBCType.EOSINOPHIL,
        WBCType.BASOPHIL,
        WBCType.LYMPHOCYTE_SMALL,
        WBCType.LYMPHOCYTE_LARGE,
        WBCType.BAND_NEUTROPHIL,
    ]

    for wbc_type in non_monocyte_types:
        result = apply_ground_glass_texture(
            image=image,
            mask=mask,
            wbc_type=wbc_type,
            rng=rng,
        )
        assert np.array_equal(result, image)


def test_ground_glass_texture_modifies_monocyte(rng: np.random.Generator) -> None:
    """Monocyte cytoplasm should be modified by ground-glass texture."""
    image = np.full((64, 64, 4), 128, dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.bool_)
    mask[16:48, 16:48] = True

    result = apply_ground_glass_texture(
        image=image,
        mask=mask,
        wbc_type=WBCType.MONOCYTE,
        rng=rng,
    )

    assert not np.array_equal(result, image)
