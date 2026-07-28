from __future__ import annotations

import numpy as np

from cell_gen.granules.placement import GranulePosition, place_granules
from cell_gen.granules.render import render_granules
from cell_gen.types import WBCType


def test_place_granules_neutrophil(rng: np.random.Generator) -> None:
    """Neutrophil granule placement returns expected count."""
    from cell_gen.config import DEFAULT_RENDER_SCALE

    cytoplasm_mask = np.zeros((128, 128), dtype=np.bool_)
    cytoplasm_mask[16:112, 16:112] = True
    nucleus_mask = np.zeros((128, 128), dtype=np.bool_)
    nucleus_mask[40:88, 40:88] = True
    result = place_granules(
        cytoplasm_mask=cytoplasm_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=WBCType.NEUTROPHIL,
        render_scale=DEFAULT_RENDER_SCALE,
        rng=rng,
    )
    assert isinstance(result, list)
    assert len(result) >= 50  # Neutrophils have 50-100 granules


def test_place_granules_excludes_nucleus(rng: np.random.Generator) -> None:
    """Granule placement excludes nucleus region."""
    from cell_gen.config import DEFAULT_RENDER_SCALE

    cytoplasm_mask = np.zeros((128, 128), dtype=np.bool_)
    cytoplasm_mask[16:112, 16:112] = True
    nucleus_mask = np.zeros((128, 128), dtype=np.bool_)
    nucleus_mask[40:88, 40:88] = True
    result = place_granules(
        cytoplasm_mask=cytoplasm_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=WBCType.NEUTROPHIL,
        render_scale=DEFAULT_RENDER_SCALE,
        rng=rng,
    )
    for pos in result:
        assert not (40 <= pos.x < 88 and 40 <= pos.y < 88)


def test_render_granules_preserves_shape(rng: np.random.Generator) -> None:
    """Granule rendering preserves image shape."""
    image = np.zeros((128, 128, 4), dtype=np.uint8)
    positions = [GranulePosition(x=64, y=64, radius=3)]
    result = render_granules(
        image=image,
        positions=positions,
        wbc_type=WBCType.NEUTROPHIL,
        rng=rng,
    )
    assert result.shape == (128, 128, 4)
