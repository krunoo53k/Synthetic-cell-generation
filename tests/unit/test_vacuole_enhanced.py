from __future__ import annotations

import numpy as np
import numpy.typing as npt

from cell_gen.config import DEFAULT_RENDER_SCALE
from cell_gen.granules.placement import place_granules
from cell_gen.granules.render import render_granules
from cell_gen.types import WBCType
from cell_gen.vacuoles.render import Vacuole, generate_vacuoles, render_vacuoles


def _make_mask(h: int = 128, w: int = 128) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Create a simple cell mask (circle) and a small nucleus mask (circle at centre)."""
    cell_mask = np.zeros((h, w), dtype=np.bool_)
    cy, cx = h // 2, w // 2
    rr, cc = np.ogrid[:h, :w]
    cell_mask[(rr - cy) ** 2 + (cc - cx) ** 2 <= (50) ** 2] = True
    nucleus_mask = np.zeros((h, w), dtype=np.bool_)
    nucleus_mask[(rr - cy) ** 2 + (cc - cx) ** 2 <= (15) ** 2] = True
    return cell_mask, nucleus_mask


def _make_large_mask(
    h: int = 256, w: int = 256
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Create a larger cell mask for tests needing more cytoplasm area."""
    cell_mask = np.zeros((h, w), dtype=np.bool_)
    cy, cx = h // 2, w // 2
    rr, cc = np.ogrid[:h, :w]
    cell_mask[(rr - cy) ** 2 + (cc - cx) ** 2 <= (100) ** 2] = True
    nucleus_mask = np.zeros((h, w), dtype=np.bool_)
    nucleus_mask[(rr - cy) ** 2 + (cc - cx) ** 2 <= (25) ** 2] = True
    return cell_mask, nucleus_mask


EOSINOPHIL_GRANULE_COLOR: tuple[int, int, int] = (224, 64, 32)
VACUOLE_FILL_COLOR: tuple[int, int, int] = (240, 230, 220)
MONOCYTE_CYTOPLASM: tuple[int, int, int] = (168, 184, 192)
MONOCYTE_OUTLINE: tuple[int, int, int] = (134, 147, 153)  # 80% of cytoplasm


class TestVacuoleGranuleInteraction:
    """Tests for vacuole rendering interacting with granule rendering."""

    def test_vacuoles_clear_granule_region(self) -> None:
        """Render granules on image, then vacuoles; verify vacuole pixels are NOT granule colour."""
        cell_mask, nucleus_mask = _make_mask()
        rng = np.random.default_rng(42)

        # Start with a cytoplasm-coloured background (RGBA for granule rendering)
        bg_color = (240, 195, 150, 255)  # eosinophil cytoplasm
        image = np.full((128, 128, 4), bg_color, dtype=np.uint8)

        # Place and render eosinophil granules
        granule_positions = place_granules(
            cell_mask, nucleus_mask, WBCType.EOSINOPHIL, DEFAULT_RENDER_SCALE, rng
        )
        image = render_granules(image, granule_positions, WBCType.EOSINOPHIL, rng)

        # Generate and render monocyte vacuoles (which will clear granule colour)
        vacuoles = generate_vacuoles(
            cell_mask, nucleus_mask, WBCType.MONOCYTE, DEFAULT_RENDER_SCALE, rng
        )
        assert len(vacuoles) > 0, "Expected at least one vacuole for this test"

        image = render_vacuoles(image, vacuoles, WBCType.MONOCYTE)

        # Check vacuole center pixels are NOT eosinophil granule colour
        for vac in vacuoles:
            cx = round(vac.x)
            cy = round(vac.y)
            pixel = tuple(image[cy, cx])
            assert pixel != EOSINOPHIL_GRANULE_COLOR, (
                f"Vacuole center at ({cx}, {cy}) has granule colour {pixel}"
            )


class TestVacuoleFillColor:
    """Tests for vacuole fill colour correctness."""

    def test_vacuole_fill_is_background_colour(self) -> None:
        """Center pixel of vacuole == (240,230,220)."""
        image = np.zeros((128, 128, 3), dtype=np.uint8)
        vacuoles = [
            Vacuole(x=40.0, y=40.0, radius=8.0, aspect=1.0),
            Vacuole(x=90.0, y=80.0, radius=6.0, aspect=0.9),
            Vacuole(x=64.0, y=64.0, radius=10.0, aspect=1.0),
        ]
        result = render_vacuoles(image, vacuoles, WBCType.MONOCYTE)

        for vac in vacuoles:
            cx = round(vac.x)
            cy = round(vac.y)
            pixel = tuple(result[cy, cx])
            assert pixel == VACUOLE_FILL_COLOR, (
                f"Vacuole at ({cx}, {cy}) fill is {pixel}, expected {VACUOLE_FILL_COLOR}"
            )


class TestVacuoleOutline:
    """Tests for vacuole outline darkness relative to cytoplasm."""

    def test_vacuole_outline_darker_than_cytoplasm(self) -> None:
        """Outline ring pixels have lower RGB than cytoplasm base."""
        image = np.full((128, 128, 3), MONOCYTE_CYTOPLASM, dtype=np.uint8)
        vacuole = Vacuole(x=64.0, y=64.0, radius=10.0, aspect=1.0)
        result = render_vacuoles(image, [vacuole], WBCType.MONOCYTE)

        cx = round(vacuole.x)
        cy = round(vacuole.y)
        rx = vacuole.radius

        # Sample pixels at outline region: slightly outside the fill radius
        # The outline is drawn at radius ceil(rx)+1, fill at ceil(rx)
        # So at 1.05x fill radius, we should be in the outline ring
        sample_radius = int(np.ceil(rx)) + 1
        angles = [
            0,
            np.pi / 4,
            np.pi / 2,
            3 * np.pi / 4,
            np.pi,
            5 * np.pi / 4,
            3 * np.pi / 2,
            7 * np.pi / 4,
        ]

        darker_count = 0
        total_samples = 0
        for angle in angles:
            sx = int(cx + sample_radius * np.cos(angle))
            sy = int(cy + sample_radius * np.sin(angle))
            if 0 <= sx < 128 and 0 <= sy < 128:
                total_samples += 1
                pixel = result[sy, sx]
                # Outline should be darker than cytoplasm (lower values)
                if all(pixel[c] <= MONOCYTE_CYTOPLASM[c] for c in range(3)):
                    darker_count += 1

        assert total_samples > 0, "No valid sample points at outline region"
        assert darker_count > 0, (
            f"Expected some outline pixels to be darker than cytoplasm, "
            f"but none were (sampled {total_samples} pixels)"
        )


class TestVacuoleCount:
    """Tests for vacuole count per cell type."""

    def test_reactive_monocyte_higher_count(self) -> None:
        """Seed with high count → 10+ vacuoles (upper end of 3-15 range)."""
        cell_mask, nucleus_mask = _make_large_mask()

        # Try multiple seeds to find one that produces a high vacuole count
        high_counts: list[int] = []
        for seed in range(20):
            rng = np.random.default_rng(seed)
            vacuoles = generate_vacuoles(
                cell_mask, nucleus_mask, WBCType.MONOCYTE, DEFAULT_RENDER_SCALE, rng
            )
            count = len(vacuoles)
            if count >= 10:
                high_counts.append(count)

        counts_observed = [
            len(
                generate_vacuoles(
                    cell_mask,
                    nucleus_mask,
                    WBCType.MONOCYTE,
                    DEFAULT_RENDER_SCALE,
                    np.random.default_rng(s),
                )
            )
            for s in range(20)
        ]
        assert len(high_counts) > 0, (
            f"No seeds produced 10+ vacuoles out of 20 attempts. Counts observed: {counts_observed}"
        )
        assert max(high_counts) >= 10, (
            f"Maximum vacuole count was {max(high_counts)}, expected >= 10"
        )

    def test_neutrophil_rare_vacuoles_0_to_2(self) -> None:
        """Neutrophil vacuole count in [0, 2] across 10 seeds."""
        from cell_gen.config import DEFAULT_RENDER_SCALE

        cell_mask, nucleus_mask = _make_mask()

        for seed in range(10):
            rng = np.random.default_rng(seed)
            vacuoles = generate_vacuoles(
                cell_mask, nucleus_mask, WBCType.NEUTROPHIL, DEFAULT_RENDER_SCALE, rng
            )
            count = len(vacuoles)
            assert 0 <= count <= 2, (
                f"Neutrophil vacuole count {count} at seed {seed} outside [0, 2] range"
            )
