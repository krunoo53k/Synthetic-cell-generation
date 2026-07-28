from __future__ import annotations

import numpy as np

from cell_gen.config import DEFAULT_RENDER_SCALE
from cell_gen.granules.placement import GranulePosition, GranuleType, place_granules
from cell_gen.granules.render import render_granules
from cell_gen.types import WBCType


def test_place_granules_neutrophil(rng: np.random.Generator) -> None:
    """Neutrophil granule placement returns expected count."""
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


def test_place_granules_neutrophil_counts_vary() -> None:
    """Neutrophil granule counts should vary across different seeds.

    Per SPEC §5.1: counts are sampled from ranges (50-100 secondary, 5-15 primary),
    not fixed. This test verifies randomization is working.
    """
    cytoplasm_mask = np.zeros((128, 128), dtype=np.bool_)
    cytoplasm_mask[16:112, 16:112] = True
    nucleus_mask = np.zeros((128, 128), dtype=np.bool_)
    nucleus_mask[40:88, 40:88] = True
    counts: list[int] = []
    for seed in range(10):
        rng = np.random.default_rng(seed)
        result = place_granules(
            cytoplasm_mask=cytoplasm_mask,
            nucleus_mask=nucleus_mask,
            wbc_type=WBCType.NEUTROPHIL,
            render_scale=DEFAULT_RENDER_SCALE,
            rng=rng,
        )
        counts.append(len(result))
    assert len(set(counts)) > 1, f"Neutrophil granule counts did not vary across seeds: {counts}"


def test_place_granules_lymphocyte_large_has_azurophilic() -> None:
    """LGL should receive azurophilic granules in the 5-15 range.

    Per SPEC §5.1: Lymphocyte LGL has 5-15 azurophilic granules.
    """
    cytoplasm_mask = np.zeros((128, 128), dtype=np.bool_)
    cytoplasm_mask[16:112, 16:112] = True
    nucleus_mask = np.zeros((128, 128), dtype=np.bool_)
    nucleus_mask[40:88, 40:88] = True
    for seed in range(5):
        rng = np.random.default_rng(seed)
        result = place_granules(
            cytoplasm_mask=cytoplasm_mask,
            nucleus_mask=nucleus_mask,
            wbc_type=WBCType.LYMPHOCYTE_LARGE,
            render_scale=DEFAULT_RENDER_SCALE,
            rng=rng,
        )
        azuro = [p for p in result if p.granule_type == GranuleType.AZUROPHILIC]
        assert 5 <= len(azuro) <= 15, f"Seed {seed}: {len(azuro)} azurophilic granules"


def test_place_granules_excludes_nucleus(rng: np.random.Generator) -> None:
    """Granule placement excludes nucleus region."""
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
