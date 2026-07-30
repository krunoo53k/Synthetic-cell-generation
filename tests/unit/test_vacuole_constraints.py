from __future__ import annotations

import numpy as np
import numpy.typing as npt

from cell_gen.config import DEFAULT_RENDER_SCALE
from cell_gen.types import WBCType
from cell_gen.vacuoles.render import generate_vacuoles


def _make_masks(
    size: int = 128,
    nucleus_radius: int = 20,
    cyto_ring_width: int = 30,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Create simple concentric cytoplasm and nucleus masks for testing.

    Args:
        size: Image size (square).
        nucleus_radius: Radius of the nucleus circle in pixels.
        cyto_ring_width: Width of the cytoplasm ring outside the nucleus.

    Returns:
        Tuple of (cytoplasm_mask, nucleus_mask).
    """
    h = w = size
    cy, cx = h // 2, w // 2

    nucleus_mask = np.zeros((h, w), dtype=bool)
    yy, xx = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    nucleus_mask[dist_from_center <= nucleus_radius] = True

    cytoplasm_mask = np.zeros((h, w), dtype=bool)
    cytoplasm_mask[dist_from_center <= nucleus_radius + cyto_ring_width] = True
    cytoplasm_mask[dist_from_center <= nucleus_radius] = False

    return cytoplasm_mask, nucleus_mask


def test_vacuoles_lie_inside_cytoplasm(rng: np.random.Generator) -> None:
    """Every vacuole must lie fully inside the cytoplasm mask."""
    cytoplasm_mask, nucleus_mask = _make_masks()

    vacuoles = generate_vacuoles(
        cytoplasm_mask=cytoplasm_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=WBCType.MONOCYTE,
        render_scale=DEFAULT_RENDER_SCALE,
        rng=rng,
    )

    if not vacuoles:
        return

    h, w = cytoplasm_mask.shape
    from skimage import draw

    for vac in vacuoles:
        rx = int(np.ceil(vac.radius))
        ry = int(np.ceil(vac.radius * vac.aspect))
        cx = round(vac.x)
        cy = round(vac.y)

        assert cx - rx >= 0 and cx + rx < w and cy - ry >= 0 and cy + ry < h, (
            f"Vacuole at ({vac.x}, {vac.y}) with radius {vac.radius} and aspect {vac.aspect} "
            f"has bounding box outside image: "
            f"cx={cx}, cy={cy}, rx={rx}, ry={ry}, image={w}x{h}"
        )

        rr, cc = draw.ellipse(cy, cx, ry, rx, shape=(h, w))
        assert np.all(cytoplasm_mask[rr, cc]), (
            f"Vacuole at ({vac.x}, {vac.y}) extends outside cytoplasm"
        )


def test_vacuoles_do_not_overlap_nucleus(rng: np.random.Generator) -> None:
    """No vacuole should overlap the nucleus mask."""
    cytoplasm_mask, nucleus_mask = _make_masks()

    vacuoles = generate_vacuoles(
        cytoplasm_mask=cytoplasm_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=WBCType.MONOCYTE,
        render_scale=DEFAULT_RENDER_SCALE,
        rng=rng,
    )

    if not vacuoles:
        return

    h, w = cytoplasm_mask.shape
    from skimage import draw

    for vac in vacuoles:
        rx = int(np.ceil(vac.radius))
        ry = int(np.ceil(vac.radius * vac.aspect))
        cx = round(vac.x)
        cy = round(vac.y)

        assert cx - rx >= 0 and cx + rx < w and cy - ry >= 0 and cy + ry < h, (
            f"Vacuole at ({vac.x}, {vac.y}) with radius {vac.radius} and aspect {vac.aspect} "
            f"has bounding box outside image: "
            f"cx={cx}, cy={cy}, rx={rx}, ry={ry}, image={w}x{h}"
        )

        rr, cc = draw.ellipse(cy, cx, ry, rx, shape=(h, w))
        assert not np.any(nucleus_mask[rr, cc]), f"Vacuole at ({vac.x}, {vac.y}) overlaps nucleus"


def test_vacuoles_do_not_overlap_each_other(rng: np.random.Generator) -> None:
    """No two vacuoles should overlap each other."""
    cytoplasm_mask, nucleus_mask = _make_masks()

    vacuoles = generate_vacuoles(
        cytoplasm_mask=cytoplasm_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=WBCType.MONOCYTE,
        render_scale=DEFAULT_RENDER_SCALE,
        rng=rng,
    )

    if len(vacuoles) < 2:
        return

    from skimage import draw

    h, w = cytoplasm_mask.shape
    for i, vac_a in enumerate(vacuoles):
        for vac_b in vacuoles[i + 1 :]:
            rx_a = int(np.ceil(vac_a.radius))
            ry_a = int(np.ceil(vac_a.radius * vac_a.aspect))
            cx_a = round(vac_a.x)
            cy_a = round(vac_a.y)

            rx_b = int(np.ceil(vac_b.radius))
            ry_b = int(np.ceil(vac_b.radius * vac_b.aspect))
            cx_b = round(vac_b.x)
            cy_b = round(vac_b.y)

            rr_a, cc_a = draw.ellipse(cy_a, cx_a, ry_a, rx_a, shape=(h, w))
            rr_b, cc_b = draw.ellipse(cy_b, cx_b, ry_b, rx_b, shape=(h, w))

            mask_a = np.zeros((h, w), dtype=bool)
            mask_b = np.zeros((h, w), dtype=bool)

            mask_a[rr_a, cc_a] = True
            mask_b[rr_b, cc_b] = True

            assert not np.any(mask_a & mask_b), (
                f"Vacuoles at ({vac_a.x}, {vac_a.y}) and ({vac_b.x}, {vac_b.y}) overlap"
            )


def test_vacuole_periphery_bias_preserved(rng: np.random.Generator) -> None:
    """Periphery bias should place ~60% of vacuoles in the outer third."""
    cytoplasm_mask, nucleus_mask = _make_masks(cyto_ring_width=40)

    # Run multiple times to get a statistically meaningful sample
    all_vacuoles: list[tuple[float, float]] = []
    for _ in range(5):
        vacuoles = generate_vacuoles(
            cytoplasm_mask=cytoplasm_mask,
            nucleus_mask=nucleus_mask,
            wbc_type=WBCType.MONOCYTE,
            render_scale=DEFAULT_RENDER_SCALE,
            rng=rng,
        )
        all_vacuoles.extend([(v.x, v.y) for v in vacuoles])

    if len(all_vacuoles) < 10:
        return

    h, w = cytoplasm_mask.shape
    cy_center = h / 2.0
    cx_center = w / 2.0

    # Compute max distance from center to edge of cytoplasm
    valid_pixels = np.argwhere(cytoplasm_mask & ~nucleus_mask)
    if len(valid_pixels) == 0:
        return

    distances = np.sqrt(
        (valid_pixels[:, 1] - cx_center) ** 2 + (valid_pixels[:, 0] - cy_center) ** 2
    )
    max_dist = float(np.max(distances))
    periphery_threshold = max_dist * 0.667

    periphery_count = 0
    for vx, vy in all_vacuoles:
        dist = np.sqrt((vx - cx_center) ** 2 + (vy - cy_center) ** 2)
        if dist > periphery_threshold:
            periphery_count += 1

    periphery_fraction = periphery_count / len(all_vacuoles)
    assert periphery_fraction > 0.3, (
        f"Periphery fraction {periphery_fraction:.2f} is too low; "
        "expected at least 30% in outer third"
    )


def test_vacuole_placement_deterministic(rng: np.random.Generator) -> None:
    """Same seed should produce identical vacuole placements."""
    cytoplasm_mask, nucleus_mask = _make_masks()

    vacuoles_a = generate_vacuoles(
        cytoplasm_mask=cytoplasm_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=WBCType.MONOCYTE,
        render_scale=DEFAULT_RENDER_SCALE,
        rng=np.random.default_rng(123),
    )
    vacuoles_b = generate_vacuoles(
        cytoplasm_mask=cytoplasm_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=WBCType.MONOCYTE,
        render_scale=DEFAULT_RENDER_SCALE,
        rng=np.random.default_rng(123),
    )

    assert len(vacuoles_a) == len(vacuoles_b)
    for va, vb in zip(vacuoles_a, vacuoles_b, strict=True):
        assert va.x == vb.x
        assert va.y == vb.y
        assert va.radius == vb.radius
        assert va.aspect == vb.aspect


def test_no_vacuoles_for_type_with_zero_count(rng: np.random.Generator) -> None:
    """Cell types with zero vacuole count should return empty list."""
    cytoplasm_mask, nucleus_mask = _make_masks()

    vacuoles = generate_vacuoles(
        cytoplasm_mask=cytoplasm_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=WBCType.BASOPHIL,
        render_scale=DEFAULT_RENDER_SCALE,
        rng=rng,
    )

    assert vacuoles == []


def test_vacuoles_respect_small_cytoplasm(rng: np.random.Generator) -> None:
    """With limited cytoplasm area, vacuoles should still respect constraints."""
    cytoplasm_mask, nucleus_mask = _make_masks(size=64, nucleus_radius=15, cyto_ring_width=8)

    vacuoles = generate_vacuoles(
        cytoplasm_mask=cytoplasm_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=WBCType.MONOCYTE,
        render_scale=DEFAULT_RENDER_SCALE,
        rng=rng,
    )

    from skimage import draw

    h, w = cytoplasm_mask.shape
    for vac in vacuoles:
        rx = int(np.ceil(vac.radius))
        ry = int(np.ceil(vac.radius * vac.aspect))
        cx = round(vac.x)
        cy = round(vac.y)

        assert cx - rx >= 0 and cx + rx < w and cy - ry >= 0 and cy + ry < h, (
            f"Vacuole at ({vac.x}, {vac.y}) with radius {vac.radius} and aspect {vac.aspect} "
            f"has bounding box outside image: "
            f"cx={cx}, cy={cy}, rx={rx}, ry={ry}, image={w}x{h}"
        )

        rr, cc = draw.ellipse(cy, cx, ry, rx, shape=(h, w))
        assert np.all(cytoplasm_mask[rr, cc])
        assert not np.any(nucleus_mask[rr, cc])
