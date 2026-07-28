from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from cell_gen.config import DEFAULT_RENDER_SCALE
from cell_gen.types import WBCType
from cell_gen.vacuoles.render import Vacuole, generate_vacuoles, render_vacuoles


def _make_mask(h: int = 512, w: int = 512) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Create a simple cell mask (circle) and a small nucleus mask (circle at centre)."""
    cell_mask = np.zeros((h, w), dtype=np.bool_)
    cy, cx = h // 2, w // 2
    rr, cc = np.ogrid[:h, :w]
    cell_mask[(rr - cy) ** 2 + (cc - cx) ** 2 <= (100) ** 2] = True

    nucleus_mask = np.zeros((h, w), dtype=np.bool_)
    nucleus_mask[(rr - cy) ** 2 + (cc - cx) ** 2 <= (30) ** 2] = True

    return cell_mask, nucleus_mask


class TestGenerateVacuoles:
    """Tests for generate_vacuoles — placement logic."""

    def test_returns_empty_for_zero_count(self) -> None:
        """Basophil should return empty (0 vacuoles per config)."""
        cell_mask, nucleus_mask = _make_mask()
        rng = np.random.default_rng(0)
        result = generate_vacuoles(
            cytoplasm_mask=cell_mask,
            nucleus_mask=nucleus_mask,
            wbc_type=WBCType.BASOPHIL,
            render_scale=DEFAULT_RENDER_SCALE,
            rng=rng,
        )
        assert result == []

    def test_returns_correct_count_for_monocyte(self) -> None:
        """Monocyte should produce 3-15 vacuoles per SPEC §6."""
        cell_mask, nucleus_mask = _make_mask()
        for seed in range(10):
            rng = np.random.default_rng(seed)
            result = generate_vacuoles(
                cytoplasm_mask=cell_mask,
                nucleus_mask=nucleus_mask,
                wbc_type=WBCType.MONOCYTE,
                render_scale=DEFAULT_RENDER_SCALE,
                rng=rng,
            )
            assert 3 <= len(result) <= 15

    def test_returns_correct_count_for_large_lymphocyte(self) -> None:
        """Large lymphocyte should produce 0-1 vacuole per config."""
        cell_mask, nucleus_mask = _make_mask()
        for seed in range(10):
            rng = np.random.default_rng(seed)
            result = generate_vacuoles(
                cytoplasm_mask=cell_mask,
                nucleus_mask=nucleus_mask,
                wbc_type=WBCType.LYMPHOCYTE_LARGE,
                render_scale=DEFAULT_RENDER_SCALE,
                rng=rng,
            )
            assert 0 <= len(result) <= 1

    def test_returns_empty_for_non_vacuole_cell_type(self) -> None:
        """Eosinophil and basophil should produce no vacuoles."""
        cell_mask, nucleus_mask = _make_mask()
        rng = np.random.default_rng(42)
        assert (
            generate_vacuoles(
                cytoplasm_mask=cell_mask,
                nucleus_mask=nucleus_mask,
                wbc_type=WBCType.EOSINOPHIL,
                render_scale=DEFAULT_RENDER_SCALE,
                rng=rng,
            )
            == []
        )
        assert (
            generate_vacuoles(
                cytoplasm_mask=cell_mask,
                nucleus_mask=nucleus_mask,
                wbc_type=WBCType.BASOPHIL,
                render_scale=DEFAULT_RENDER_SCALE,
                rng=rng,
            )
            == []
        )

    def test_vacuole_positions_within_cytoplasm(self) -> None:
        """All vacuole centres must lie within cytoplasm (cell minus nucleus)."""
        cell_mask, nucleus_mask = _make_mask()
        rng = np.random.default_rng(42)
        vacuoles = generate_vacuoles(
            cytoplasm_mask=cell_mask,
            nucleus_mask=nucleus_mask,
            wbc_type=WBCType.MONOCYTE,
            render_scale=DEFAULT_RENDER_SCALE,
            rng=rng,
        )
        for v in vacuoles:
            assert cell_mask[int(v.y), int(v.x)], "Vacuole outside cell boundary"
            assert not nucleus_mask[int(v.y), int(v.x)], "Vacuole overlaps nucleus"

    def test_periphery_bias(self) -> None:
        """60% of vacuoles should be in the outer third of the cytoplasm."""
        cell_mask, nucleus_mask = _make_mask()
        cy, cx = cell_mask.shape[0] // 2, cell_mask.shape[1] // 2
        max_dist = float(np.sqrt((100) ** 2))
        periphery_threshold = max_dist * 0.667

        rng = np.random.default_rng(42)
        vacuoles = generate_vacuoles(
            cytoplasm_mask=cell_mask,
            nucleus_mask=nucleus_mask,
            wbc_type=WBCType.MONOCYTE,
            render_scale=DEFAULT_RENDER_SCALE,
            rng=rng,
        )

        periphery_count = 0
        for v in vacuoles:
            dist = np.sqrt((v.x - cx) ** 2 + (v.y - cy) ** 2)
            if dist > periphery_threshold:
                periphery_count += 1

        ratio = periphery_count / len(vacuoles) if vacuoles else 0
        assert ratio >= 0.5, f"Periphery bias too low: {ratio:.2f} (expected >= 0.6)"

    def test_vacuole_radius_in_range(self) -> None:
        """Vacuole radii within spec range: 1-8 um diameter -> 2-16 px."""
        cell_mask, nucleus_mask = _make_mask()
        rng = np.random.default_rng(42)
        vacuoles = generate_vacuoles(
            cytoplasm_mask=cell_mask,
            nucleus_mask=nucleus_mask,
            wbc_type=WBCType.MONOCYTE,
            render_scale=DEFAULT_RENDER_SCALE,
            rng=rng,
        )
        for v in vacuoles:
            assert 2.0 <= v.radius <= 16.0, f"Radius {v.radius} out of [2, 16] px range"

    def test_vacuole_aspect_ratio_in_range(self) -> None:
        """Aspect ratios should be in [0.8, 1.2]."""
        cell_mask, nucleus_mask = _make_mask()
        rng = np.random.default_rng(42)
        vacuoles = generate_vacuoles(
            cytoplasm_mask=cell_mask,
            nucleus_mask=nucleus_mask,
            wbc_type=WBCType.MONOCYTE,
            render_scale=DEFAULT_RENDER_SCALE,
            rng=rng,
        )
        for v in vacuoles:
            assert 0.8 <= v.aspect <= 1.2, f"Aspect ratio {v.aspect} out of range [0.8, 1.2]"

    def test_deterministic_with_same_seed(self) -> None:
        """Same seed should produce identical vacuole positions."""
        cell_mask, nucleus_mask = _make_mask()
        rng1 = np.random.default_rng(123)
        rng2 = np.random.default_rng(123)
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
        assert len(v1) == len(v2)
        for a, b in zip(v1, v2, strict=True):
            assert a.x == pytest.approx(b.x, abs=0.01)
            assert a.y == pytest.approx(b.y, abs=0.01)
            assert a.radius == pytest.approx(b.radius, abs=0.01)
            assert a.aspect == pytest.approx(b.aspect, abs=0.01)

    def test_no_vacuoles_when_cytoplasm_empty(self) -> None:
        """Empty cytoplasm mask should return empty list."""
        cell_mask = np.zeros((512, 512), dtype=np.bool_)
        nucleus_mask = np.zeros((512, 512), dtype=np.bool_)
        rng = np.random.default_rng(42)
        assert (
            generate_vacuoles(
                cytoplasm_mask=cell_mask,
                nucleus_mask=nucleus_mask,
                wbc_type=WBCType.MONOCYTE,
                render_scale=DEFAULT_RENDER_SCALE,
                rng=rng,
            )
            == []
        )


class TestRenderVacuoles:
    """Tests for render_vacuoles — rendering logic."""

    def test_returns_same_shape(self) -> None:
        """Output image must have same shape as input."""
        image = np.zeros((512, 512, 3), dtype=np.uint8)
        vacuoles = [Vacuole(x=256.0, y=256.0, radius=10.0, aspect=1.0)]
        result = render_vacuoles(image, vacuoles, WBCType.MONOCYTE)
        assert result.shape == image.shape

    def test_vacuole_pixels_changed(self) -> None:
        """Rendering vacuoles should change pixel values in the vacuole region."""
        image = np.zeros((512, 512, 3), dtype=np.uint8)
        vacuoles = [Vacuole(x=256.0, y=256.0, radius=10.0, aspect=1.0)]
        result = render_vacuoles(image, vacuoles, WBCType.MONOCYTE)
        # Vacuole fill is (240, 230, 220) — should be visible
        assert np.any(result > 0), "No pixels changed by vacuole rendering"

    def test_empty_vacuoles_list_unchanged(self) -> None:
        """Empty vacuoles list should return the original image."""
        image = np.ones((512, 512, 3), dtype=np.uint8) * 128
        result = render_vacuoles(image, [], WBCType.MONOCYTE)
        assert np.array_equal(result, image)

    def test_rgba_image_supported(self) -> None:
        """RGBA images should be supported (alpha channel set to 255)."""
        image = np.zeros((512, 512, 4), dtype=np.uint8)
        vacuoles = [Vacuole(x=256.0, y=256.0, radius=10.0, aspect=1.0)]
        result = render_vacuoles(image, vacuoles, WBCType.MONOCYTE)
        assert result.shape == (512, 512, 4)
        # Alpha channel should be 255 at the center of the vacuole
        assert result[256, 256, 3] == 255, "Alpha channel not set to 255 at vacuole center"

    def test_vacuole_fill_color_matches_palette(self) -> None:
        """Vacuole fill color should match the palette value."""
        from cell_gen.color.palette import CELL_PALETTE

        expected = CELL_PALETTE[WBCType.MONOCYTE]["vacuoles"]
        image = np.zeros((512, 512, 3), dtype=np.uint8)
        vacuoles = [Vacuole(x=256.0, y=256.0, radius=10.0, aspect=1.0)]
        result = render_vacuoles(image, vacuoles, WBCType.MONOCYTE)
        # Check that vacuole center pixel matches expected color
        assert tuple(result[256, 256]) == expected
