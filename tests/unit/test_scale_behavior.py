from __future__ import annotations

import numpy as np
import numpy.typing as npt

from cell_gen.granules.placement import place_granules
from cell_gen.types import RenderScale, WBCType
from cell_gen.vacuoles.render import generate_vacuoles


def _make_mask(
    h: int = 256,
    w: int = 256,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Create a simple cell mask and a small nucleus mask."""
    cell_mask = np.zeros((h, w), dtype=np.bool_)
    cy, cx = h // 2, w // 2
    rr, cc = np.ogrid[:h, :w]
    cell_mask[(rr - cy) ** 2 + (cc - cx) ** 2 <= (100) ** 2] = True

    nucleus_mask = np.zeros((h, w), dtype=np.bool_)
    nucleus_mask[(rr - cy) ** 2 + (cc - cx) ** 2 <= (30) ** 2] = True

    return cell_mask, nucleus_mask


def test_vacuole_radius_scales_with_render_scale() -> None:
    """Coarser render scale produces smaller vacuole radii in pixels."""
    cell_mask, nucleus_mask = _make_mask()

    rng_a = np.random.default_rng(42)
    rng_b = np.random.default_rng(42)

    fine = RenderScale(um_per_px=0.25)
    coarse = RenderScale(um_per_px=0.5)

    vacuoles_fine = generate_vacuoles(
        cytoplasm_mask=cell_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=WBCType.MONOCYTE,
        render_scale=fine,
        rng=rng_a,
    )
    vacuoles_coarse = generate_vacuoles(
        cytoplasm_mask=cell_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=WBCType.MONOCYTE,
        render_scale=coarse,
        rng=rng_b,
    )

    assert len(vacuoles_fine) > 0
    assert len(vacuoles_coarse) > 0

    max_fine = max(v.radius for v in vacuoles_fine)
    max_coarse = max(v.radius for v in vacuoles_coarse)

    assert max_fine > max_coarse


def test_granule_radius_scales_with_render_scale() -> None:
    """Coarser render scale produces smaller granule radii in pixels."""
    cell_mask, nucleus_mask = _make_mask()

    rng_a = np.random.default_rng(42)
    rng_b = np.random.default_rng(42)

    fine = RenderScale(um_per_px=0.25)
    coarse = RenderScale(um_per_px=0.5)

    granules_fine = place_granules(
        cytoplasm_mask=cell_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=WBCType.EOSINOPHIL,
        render_scale=fine,
        rng=rng_a,
    )
    granules_coarse = place_granules(
        cytoplasm_mask=cell_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=WBCType.EOSINOPHIL,
        render_scale=coarse,
        rng=rng_b,
    )

    assert len(granules_fine) > 0
    assert len(granules_coarse) > 0

    max_fine = max(g.radius for g in granules_fine)
    max_coarse = max(g.radius for g in granules_coarse)

    assert max_fine > max_coarse


def test_granule_count_independent_of_scale() -> None:
    """Granule count should not depend on render scale."""
    cell_mask, nucleus_mask = _make_mask()

    rng_a = np.random.default_rng(42)
    rng_b = np.random.default_rng(42)

    fine = RenderScale(um_per_px=0.25)
    coarse = RenderScale(um_per_px=0.5)

    granules_fine = place_granules(
        cytoplasm_mask=cell_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=WBCType.EOSINOPHIL,
        render_scale=fine,
        rng=rng_a,
    )
    granules_coarse = place_granules(
        cytoplasm_mask=cell_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=WBCType.EOSINOPHIL,
        render_scale=coarse,
        rng=rng_b,
    )

    assert len(granules_fine) == len(granules_coarse)


def test_stain_precipitate_applied_at_both_scales() -> None:
    """Stain precipitate modifies the image at both fine and coarse scales."""
    from cell_gen.color.stain import apply_stain_precipitate

    image = np.zeros((128, 128, 4), dtype=np.uint8)
    rng_a = np.random.default_rng(42)
    rng_b = np.random.default_rng(42)

    fine = RenderScale(um_per_px=0.25)
    coarse = RenderScale(um_per_px=0.5)

    result_fine = apply_stain_precipitate(
        image=image.copy(), count=50, rng=rng_a, render_scale=fine
    )
    result_coarse = apply_stain_precipitate(
        image=image.copy(), count=50, rng=rng_b, render_scale=coarse
    )

    # Both should modify the image (add dark specks)
    assert np.any(result_fine != image), "Fine-scale precipitate did not modify image"
    assert np.any(result_coarse != image), "Coarse-scale precipitate did not modify image"


def test_default_render_scale_used_when_none() -> None:
    """generate_vacuoles with render_scale=None should use DEFAULT_RENDER_SCALE."""
    cell_mask, nucleus_mask = _make_mask()
    rng = np.random.default_rng(42)

    vacuoles = generate_vacuoles(
        cytoplasm_mask=cell_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=WBCType.MONOCYTE,
        render_scale=None,  # type: ignore[arg-type]
        rng=rng,
    )
    assert len(vacuoles) > 0
    # With default scale (0.25 um/px), monocyte vacuole radius range is 0.5-4.0 um
    # which maps to 2-16 px
    for v in vacuoles:
        assert 2.0 <= v.radius <= 16.0
