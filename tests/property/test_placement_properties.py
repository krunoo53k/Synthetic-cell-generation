from __future__ import annotations

"""Property-based tests for granule and vacuole placement invariants.

Tests that:
- Granule centers lie inside cytoplasm and outside nucleus (except basophils).
- Basophil granule centers may lie inside the full cell mask.
- Monocyte vacuole centers lie inside cytoplasm and outside nucleus.
- Vacuole placement is deterministic for the same seed.

Uses simple synthetic masks (256x256 canvas, circular cell radius ~100,
circular nucleus radius ~30).
"""

import numpy as np  # noqa: E402

from cell_gen.config import DEFAULT_RENDER_SCALE  # noqa: E402
from cell_gen.granules.placement import place_granules  # noqa: E402
from cell_gen.types import WBCType  # noqa: E402
from cell_gen.vacuoles.render import generate_vacuoles  # noqa: E402

_CANVAS_SIZE: int = 256
_CELL_RADIUS: int = 100
_NUCLEUS_RADIUS: int = 30
_SEEDS: tuple[int, ...] = (0, 1, 2)


def _make_masks() -> tuple[np.ndarray, np.ndarray]:
    """Create synthetic circular cell and nucleus masks.

    Returns:
        Tuple of (cell_mask, nucleus_mask), each (256, 256) boolean arrays.
    """
    cy, cx = _CANVAS_SIZE // 2, _CANVAS_SIZE // 2
    yy, xx = np.ogrid[:_CANVAS_SIZE, :_CANVAS_SIZE]
    cell_mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= _CELL_RADIUS**2
    nucleus_mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= _NUCLEUS_RADIUS**2
    return cell_mask, nucleus_mask


# Non-basophil cell types that produce granules (have non-zero secondary counts)
_NON_BASOPHIL_GRANULE_TYPES: list[WBCType] = [
    WBCType.NEUTROPHIL,
    WBCType.EOSINOPHIL,
    WBCType.MONOCYTE,
    WBCType.LYMPHOCYTE_SMALL,
    WBCType.LYMPHOCYTE_LARGE,
    WBCType.BAND_NEUTROPHIL,
]


# ---------------------------------------------------------------------------
# Granule placement properties
# ---------------------------------------------------------------------------


def test_non_basophil_granules_inside_cytoplasm_outside_nucleus() -> None:
    """For non-basophil cell types, all granule centers must lie inside
    the cytoplasm mask and outside the nucleus mask.
    """
    cell_mask, nucleus_mask = _make_masks()
    cytoplasm_mask = cell_mask & ~nucleus_mask
    for wbc_type in _NON_BASOPHIL_GRANULE_TYPES:
        for seed in _SEEDS:
            rng = np.random.default_rng(seed=seed)
            positions = place_granules(
                cytoplasm_mask=cytoplasm_mask,
                nucleus_mask=nucleus_mask,
                wbc_type=wbc_type,
                render_scale=DEFAULT_RENDER_SCALE,
                rng=rng,
            )
            for pos in positions:
                ix, iy = int(pos.x), int(pos.y)
                assert 0 <= ix < _CANVAS_SIZE and 0 <= iy < _CANVAS_SIZE, (
                    f"Granule ({ix}, {iy}) out of bounds for {wbc_type} seed {seed}"
                )
                assert cytoplasm_mask[iy, ix], (
                    f"Granule ({ix}, {iy}) outside cytoplasm for {wbc_type} seed {seed}"
                )
                assert not nucleus_mask[iy, ix], (
                    f"Granule ({ix}, {iy}) inside nucleus for {wbc_type} seed {seed}"
                )


def test_basophil_granules_inside_full_cell() -> None:
    """Basophil granule centers may lie inside the full cell mask
    (including over the nucleus), since basophil granules are intentionally
    rendered over the nucleus.
    """
    cell_mask, nucleus_mask = _make_masks()
    cytoplasm_mask = cell_mask & ~nucleus_mask
    full_cell_mask = cell_mask
    for seed in _SEEDS:
        rng = np.random.default_rng(seed=seed)
        positions = place_granules(
            cytoplasm_mask=cytoplasm_mask,
            nucleus_mask=nucleus_mask,
            wbc_type=WBCType.BASOPHIL,
            render_scale=DEFAULT_RENDER_SCALE,
            rng=rng,
        )
        for pos in positions:
            ix, iy = int(pos.x), int(pos.y)
            assert 0 <= ix < _CANVAS_SIZE and 0 <= iy < _CANVAS_SIZE, (
                f"Basophil granule ({ix}, {iy}) out of bounds at seed {seed}"
            )
            assert full_cell_mask[iy, ix], (
                f"Basophil granule ({ix}, {iy}) outside full cell at seed {seed}"
            )


# ---------------------------------------------------------------------------
# Vacuole placement properties
# ---------------------------------------------------------------------------


def test_monocyte_vacuoles_inside_cytoplasm_outside_nucleus() -> None:
    """For monocytes, all vacuole centers must lie inside cytoplasm
    and outside nucleus.
    """
    cell_mask, nucleus_mask = _make_masks()
    cytoplasm_mask = cell_mask & ~nucleus_mask
    for seed in _SEEDS:
        rng = np.random.default_rng(seed=seed)
        vacuoles = generate_vacuoles(
            cytoplasm_mask=cytoplasm_mask,
            nucleus_mask=nucleus_mask,
            wbc_type=WBCType.MONOCYTE,
            render_scale=DEFAULT_RENDER_SCALE,
            rng=rng,
        )
        for vac in vacuoles:
            ix, iy = int(vac.x), int(vac.y)
            assert 0 <= ix < _CANVAS_SIZE and 0 <= iy < _CANVAS_SIZE, (
                f"Vacuole ({ix}, {iy}) out of bounds at seed {seed}"
            )
            assert cytoplasm_mask[iy, ix], f"Vacuole ({ix}, {iy}) outside cytoplasm at seed {seed}"
            assert not nucleus_mask[iy, ix], f"Vacuole ({ix}, {iy}) inside nucleus at seed {seed}"


def test_vacuole_placement_deterministic() -> None:
    """Vacuole placement must be deterministic for the same seed."""
    cell_mask, nucleus_mask = _make_masks()
    rng1 = np.random.default_rng(seed=42)
    rng2 = np.random.default_rng(seed=42)
    v1 = generate_vacuoles(
        cytoplasm_mask=cell_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=WBCType.MONOCYTE,
        render_scale=DEFAULT_RENDER_SCALE,
        rng=rng1,
    )
    v2 = generate_vacuoles(
        cytoplasm_mask=cell_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=WBCType.MONOCYTE,
        render_scale=DEFAULT_RENDER_SCALE,
        rng=rng2,
    )
    assert len(v1) == len(v2), (
        f"Determinism failure: different vacuole counts {len(v1)} vs {len(v2)}"
    )
    for a, b in zip(v1, v2, strict=True):
        assert a.x == b.x, f"X coordinate mismatch: {a.x} vs {b.x}"
        assert a.y == b.y, f"Y coordinate mismatch: {a.y} vs {b.y}"
        assert a.radius == b.radius, f"Radius mismatch: {a.radius} vs {b.radius}"
        assert a.aspect == b.aspect, f"Aspect mismatch: {a.aspect} vs {b.aspect}"
