from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from cell_gen.composition.single_cell import generate_single_cell
from cell_gen.config import (
    DEFAULT_RENDER_SCALE,
    TARGET_CELL_CANVAS_FILL,
    WBC_DIAMETER_UM,
    single_cell_render_scale,
)
from cell_gen.cytoplasm.hof import render_perinuclear_hof
from cell_gen.types import WBCType


def _make_lymphocyte_masks(
    h: int = 256,
    w: int = 256,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Create a lymphocyte-like cytoplasm mask and nucleus mask."""
    cell_mask = np.zeros((h, w), dtype=np.bool_)
    nucleus_mask = np.zeros((h, w), dtype=np.bool_)
    cy, cx = h // 2, w // 2
    rr, cc = np.ogrid[:h, :w]
    cell_mask[(rr - cy) ** 2 + (cc - cx) ** 2 <= (100) ** 2] = True
    nucleus_mask[(rr - cy) ** 2 + (cc - cx) ** 2 <= (60) ** 2] = True
    return cell_mask, nucleus_mask


def test_single_cell_render_scale_computes_expected_effective_scale() -> None:
    """single_cell_render_scale derives um/px from biological diameter / displayed diameter."""
    expected_um_per_px = WBC_DIAMETER_UM[WBCType.NEUTROPHIL] / (512 * TARGET_CELL_CANVAS_FILL)
    actual = single_cell_render_scale(WBCType.NEUTROPHIL, (512, 512)).um_per_px
    assert actual == pytest.approx(expected_um_per_px)


def test_single_cell_render_scale_smaller_canvas_larger_um_per_px() -> None:
    """Smaller canvases produce larger um_per_px (coarser scale)."""
    scale_512 = single_cell_render_scale(WBCType.NEUTROPHIL, (512, 512))
    scale_256 = single_cell_render_scale(WBCType.NEUTROPHIL, (256, 256))
    assert scale_256.um_per_px > scale_512.um_per_px


def test_single_cell_render_scale_larger_cell_larger_um_per_px() -> None:
    """Larger biological diameters produce larger um_per_px on the same canvas."""
    scale_lymphocyte = single_cell_render_scale(WBCType.LYMPHOCYTE_SMALL, (512, 512))
    scale_monocyte = single_cell_render_scale(WBCType.MONOCYTE, (512, 512))
    assert scale_monocyte.um_per_px > scale_lymphocyte.um_per_px


def test_generate_single_cell_default_differs_from_physical_scale() -> None:
    """Default effective scale produces a different image than DEFAULT_RENDER_SCALE."""
    img_default = generate_single_cell(
        wbc_type=WBCType.NEUTROPHIL,
        image_size=(256, 256),
        rng=np.random.default_rng(42),
        apply_microscopy=False,
    )
    img_physical = generate_single_cell(
        wbc_type=WBCType.NEUTROPHIL,
        image_size=(256, 256),
        render_scale=DEFAULT_RENDER_SCALE,
        rng=np.random.default_rng(42),
        apply_microscopy=False,
    )
    assert img_default.shape == img_physical.shape
    assert np.any(img_default != img_physical)


def test_render_perinuclear_hof_accepts_render_scale() -> None:
    """render_perinuclear_hof accepts render_scale and can modify the image."""
    cell_mask, nucleus_mask = _make_lymphocyte_masks()
    image = np.zeros((256, 256, 4), dtype=np.uint8)

    found_modification = False
    for seed in range(100):
        rng = np.random.default_rng(seed)
        result = render_perinuclear_hof(
            image=image.copy(),
            cytoplasm_mask=cell_mask,
            nucleus_mask=nucleus_mask,
            wbc_type=WBCType.LYMPHOCYTE_SMALL,
            render_scale=DEFAULT_RENDER_SCALE,
            rng=rng,
        )
        if np.any(result != image):
            found_modification = True
            break

    assert found_modification, "No seed produced a Hof after 100 attempts"
