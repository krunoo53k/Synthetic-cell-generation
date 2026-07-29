from __future__ import annotations

from typing import Final

import numpy as np
import pytest
from skimage import draw  # type: ignore[reportUnknownVariableType]

from cell_gen.color.palette import (
    BACKGROUND,
    CELL_PALETTE,
    CYTOPLASM_BASE,
    RBC_BODY,
    RBC_CENTRAL_PALLOR,
    RBC_RIM,
    get_membrane_color,
)
from cell_gen.granules.placement import GranuleType
from cell_gen.types import WBCType

# Expected cytoplasm colours from SPEC §4.1
_EXPECTED_CYTOPLASM: Final[dict[WBCType, tuple[int, int, int]]] = {
    WBCType.NEUTROPHIL: (245, 208, 160),
    WBCType.EOSINOPHIL: (240, 195, 150),
    WBCType.BASOPHIL: (245, 235, 230),
    WBCType.MONOCYTE: (168, 184, 192),
    WBCType.LYMPHOCYTE_SMALL: (200, 216, 232),
    WBCType.LYMPHOCYTE_LARGE: (180, 200, 228),
    WBCType.BAND_NEUTROPHIL: (245, 208, 160),
}

# Expected chromatin colour pairs (dark, light) from SPEC §3.3, §7.2
_EXPECTED_CHROMATIN: Final[dict[WBCType, tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    WBCType.NEUTROPHIL: ((74, 32, 96), (160, 128, 176)),
    WBCType.EOSINOPHIL: ((74, 32, 96), (160, 128, 176)),
    WBCType.BASOPHIL: ((74, 32, 96), (160, 128, 176)),
    WBCType.MONOCYTE: ((96, 48, 128), (180, 160, 200)),
    WBCType.LYMPHOCYTE_SMALL: ((48, 16, 64), (80, 48, 96)),
    WBCType.LYMPHOCYTE_LARGE: ((48, 16, 64), (80, 48, 96)),
    WBCType.BAND_NEUTROPHIL: ((74, 32, 96), (160, 128, 176)),
}


class TestBackgroundAndRbcConstants:
    """Tests for background and RBC colour constants — per SPEC §7.1."""

    def test_background_colour_constant(self) -> None:
        """BACKGROUND must match (242, 234, 226) per SPEC §7.1."""
        assert BACKGROUND == (242, 234, 226)

    def test_rbc_body_colour(self) -> None:
        """RBC_BODY must be (205, 155, 125) per SPEC §7.1."""
        assert RBC_BODY == (205, 155, 125)

    def test_rbc_central_pallor_colour(self) -> None:
        """RBC_CENTRAL_PALLOR must be (220, 200, 185) per SPEC §7.1."""
        assert RBC_CENTRAL_PALLOR == (220, 200, 185)

    def test_rbc_rim_colour(self) -> None:
        """RBC_RIM must be (180, 130, 100) per SPEC §7.1."""
        assert RBC_RIM == (180, 130, 100)

    def test_rbc_colours_match_spec(self) -> None:
        """All three RBC colour constants must be present and valid."""
        # Body should be overall darker than pallor (lower average)
        assert sum(RBC_BODY) < sum(RBC_CENTRAL_PALLOR)
        # Rim should be darker than body
        assert sum(RBC_RIM) < sum(RBC_BODY)

    def test_cytoplasm_base_colour(self) -> None:
        """CYTOPLASM_BASE must be (242, 234, 226) per SPEC §6."""
        assert CYTOPLASM_BASE == (242, 234, 226)


class TestCytoplasmColours:
    """Tests for per-cell-type cytoplasm base colours — per SPEC §4.1."""

    def _sample_cytoplasm_mean(
        self,
        wbc_type: WBCType,
        rng: np.random.Generator,
    ) -> tuple[int, int, int]:
        """Render a 256x256 cell cytoplasm and return mean RGB of non-zero pixels."""
        from cell_gen.cytoplasm.fill import render_cytoplasm
        from cell_gen.shapes.parametric import generate_cell_boundary

        h, w = 256, 256
        cell_radius_px = 80.0

        cell_boundary = generate_cell_boundary(wbc_type, cell_radius_px, rng)
        cell_boundary[:, 0] += w / 2
        cell_boundary[:, 1] += h / 2

        cell_mask = np.zeros((h, w), dtype=np.bool_)
        rr, cc = draw.polygon(cell_boundary[:, 1], cell_boundary[:, 0], shape=(h, w))
        cell_mask[rr, cc] = True

        nucleus_mask = np.zeros((h, w), dtype=np.bool_)
        nuc_r = int(cell_radius_px * 0.4)
        yy, xx = np.ogrid[:h, :w]
        nucleus_mask[(yy - h // 2) ** 2 + (xx - w // 2) ** 2 <= nuc_r**2] = True

        image = render_cytoplasm(cell_mask, nucleus_mask, wbc_type, rng)
        cyto_mask = cell_mask & ~nucleus_mask
        if not np.any(cyto_mask):
            return (0, 0, 0)
        mean_rgb = image[cyto_mask, :3].mean(axis=0)
        return (int(mean_rgb[0]), int(mean_rgb[1]), int(mean_rgb[2]))

    @pytest.mark.parametrize("wbc_type", list(_EXPECTED_CYTOPLASM.keys()))
    def test_cytoplasm_colour_within_tolerance(
        self,
        wbc_type: WBCType,
    ) -> None:
        """Cytoplasm mean RGB must be within ±25 of the spec value for each cell type."""
        expected = _EXPECTED_CYTOPLASM[wbc_type]
        rng = np.random.default_rng(42)
        mean_rgb = self._sample_cytoplasm_mean(wbc_type, rng)

        for ch in range(3):
            diff = abs(mean_rgb[ch] - expected[ch])
            assert diff <= 25, (
                f"{wbc_type.value} cytoplasm channel {ch}: "
                f"mean={mean_rgb[ch]}, expected={expected[ch]}, diff={diff}"
            )


class TestNucleusChromatinColours:
    """Tests for chromatin dark/light colour pairs — per SPEC §3.3, §7.2."""

    def test_neutrophil_nucleus_chromatin_colours(self) -> None:
        """Neutrophil chromatin must contain dark=(74,32,96) and light=(160,128,176)."""
        self._verify_chromatin_colours(WBCType.NEUTROPHIL)

    def test_monocyte_nucleus_chromatin_colours(self) -> None:
        """Monocyte chromatin must contain dark=(96,48,128) and light=(180,160,200)."""
        self._verify_chromatin_colours(WBCType.MONOCYTE)

    def test_lymphocyte_nucleus_chromatin_colours(self) -> None:
        """Lymphocyte chromatin must contain dark=(48,16,64) and light=(80,48,96)."""
        self._verify_chromatin_colours(WBCType.LYMPHOCYTE_SMALL)

    def _verify_chromatin_colours(self, wbc_type: WBCType) -> None:
        """Render chromatin and verify both dark and light colours appear."""
        from cell_gen.nucleus.chromatin import generate_chromatin_texture

        h, w = 256, 256
        nucleus_mask = np.zeros((h, w), dtype=np.bool_)
        yy, xx = np.ogrid[:h, :w]
        rr, cc = np.where((yy - h // 2) ** 2 + (xx - w // 2) ** 2 <= 60**2)
        nucleus_mask[rr, cc] = True

        rng = np.random.default_rng(42)
        chromatin = generate_chromatin_texture(nucleus_mask, wbc_type, rng)

        dark_rgb, light_rgb = _EXPECTED_CHROMATIN[wbc_type]
        chromatin_pixels = chromatin[nucleus_mask, :3]

        dark_match = bool(
            np.any(
                np.all(
                    np.abs(chromatin_pixels.astype(np.int16) - np.array(dark_rgb, dtype=np.int16))
                    <= 10,
                    axis=1,
                )
            )
        )
        light_match = bool(
            np.any(
                np.all(
                    np.abs(chromatin_pixels.astype(np.int16) - np.array(light_rgb, dtype=np.int16))
                    <= 10,
                    axis=1,
                )
            )
        )
        assert dark_match, f"{wbc_type.value}: dark colour {dark_rgb} not found in chromatin"
        assert light_match, f"{wbc_type.value}: light colour {light_rgb} not found in chromatin"


class TestGranuleColours:
    """Tests for granule colour constants — per SPEC §5.1."""

    def test_eosinophil_granule_colour(self) -> None:
        """Eosinophil granule colour must be (224, 64, 32) per SPEC §5.1."""
        from cell_gen.granules.placement import _GRANULE_COLOURS

        assert _GRANULE_COLOURS[GranuleType.EOSINOPHIL] == (224, 64, 32)

    def test_basophil_granule_colour(self) -> None:
        """Basophil granule colour must be (20, 25, 80) dark navy blue per SPEC §5.1."""
        from cell_gen.granules.placement import _GRANULE_COLOURS

        assert _GRANULE_COLOURS[GranuleType.BASOPHIL] == (20, 25, 80)

    def test_neutrophil_primary_granule_colour(self) -> None:
        """Primary (azurophilic) granule colour must be (96, 32, 80)."""
        from cell_gen.granules.placement import _GRANULE_COLOURS

        assert _GRANULE_COLOURS[GranuleType.PRIMARY] == (96, 32, 80)

    def test_neutrophil_secondary_granule_colour(self) -> None:
        """Secondary granule colour must be (240, 220, 210)."""
        from cell_gen.granules.placement import _GRANULE_COLOURS

        assert _GRANULE_COLOURS[GranuleType.SECONDARY] == (240, 220, 210)


class TestCellPaletteCompleteness:
    """Tests that CELL_PALETTE has entries for all WBC types."""

    def test_all_wbc_types_in_palette(self) -> None:
        """Every WBCType must have an entry in CELL_PALETTE."""
        for wbc_type in WBCType:
            assert wbc_type in CELL_PALETTE, f"{wbc_type.value} missing from CELL_PALETTE"

    def test_all_palettes_have_cytoplasm(self) -> None:
        """Every WBCType palette must include a cytoplasm colour."""
        for wbc_type in WBCType:
            assert "cytoplasm" in CELL_PALETTE[wbc_type], (
                f"{wbc_type.value} missing 'cytoplasm' key"
            )

    def test_all_palettes_have_nucleus(self) -> None:
        """Every WBCType palette must include a nucleus colour."""
        for wbc_type in WBCType:
            assert "nucleus" in CELL_PALETTE[wbc_type], f"{wbc_type.value} missing 'nucleus' key"


class TestMembraneColor:
    """Tests for get_membrane_color — derived from nucleus colours in CELL_PALETTE."""

    def test_membrane_color_returns_valid_rgb(self) -> None:
        """get_membrane_color returns an RGB tuple with all channels in [0, 255]
        for every WBCType."""
        for wbc_type in WBCType:
            color = get_membrane_color(wbc_type)
            assert len(color) == 3, f"{wbc_type.value}: expected 3 channels, got {len(color)}"
            for ch in color:
                assert 0 <= ch <= 255, f"{wbc_type.value}: channel {ch} out of [0, 255]"

    def test_membrane_color_is_80pct_of_nucleus(self) -> None:
        """Each membrane channel must be approximately 80% of the corresponding nucleus channel."""
        for wbc_type in WBCType:
            membrane = get_membrane_color(wbc_type)
            nucleus = CELL_PALETTE[wbc_type]["nucleus"]
            for i in range(3):
                expected = int(nucleus[i] * 0.8)
                assert membrane[i] == expected, (
                    f"{wbc_type.value} channel {i}: expected {expected}, got {membrane[i]}"
                )

    def test_membrane_colors_differ_between_cell_types(self) -> None:
        """Membrane colors must differ between cell types with different nucleus colors."""
        neutrophil_membrane = get_membrane_color(WBCType.NEUTROPHIL)
        monocyte_membrane = get_membrane_color(WBCType.MONOCYTE)
        lymphocyte_membrane = get_membrane_color(WBCType.LYMPHOCYTE_SMALL)
        assert neutrophil_membrane != monocyte_membrane
        assert neutrophil_membrane != lymphocyte_membrane
        assert monocyte_membrane != lymphocyte_membrane

    def test_membrane_channels_clamped_to_255(self) -> None:
        """Channels must never exceed 255 even with high nucleus values."""
        membrane = get_membrane_color(WBCType.MONOCYTE)
        assert all(ch <= 255 for ch in membrane)

    def test_membrane_channels_clamped_to_0(self) -> None:
        """Channels must never go below 0 even with zero nucleus values."""
        membrane = get_membrane_color(WBCType.BASOPHIL)
        assert all(ch >= 0 for ch in membrane)
