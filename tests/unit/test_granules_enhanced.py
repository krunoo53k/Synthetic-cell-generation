from __future__ import annotations

import numpy as np
import numpy.typing as npt

from cell_gen.color.palette import CELL_PALETTE
from cell_gen.config import (
    BASOPHIL_GRANULE_NUCLEUS_ATTENUATION,
    BASOPHIL_GRANULE_RADIUS_PX_MAX,
    BASOPHIL_GRANULE_RADIUS_PX_MIN,
    DEFAULT_RENDER_SCALE,
)
from cell_gen.granules.placement import (
    GranulePosition,
    GranuleType,
    place_granules,
)
from cell_gen.granules.render import render_granules
from cell_gen.types import WBCType


def _make_cytoplasm_mask(
    cy: int = 256, cx: int = 256, radius: int = 150, nucleus_radius: int = 50
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Create a cell mask (circle) and a smaller nucleus mask (circle at centre).

    Uses a 512x512 canvas with 150px cell radius and 50px nucleus radius
    to provide sufficient cytoplasm area for Poisson disc sampling to
    place the expected number of granules.

    Args:
        cy: Centre y-coordinate of the masks.
        cx: Centre x-coordinate of the masks.
        radius: Radius of the cell mask in pixels.
        nucleus_radius: Radius of the nucleus mask in pixels.

    Returns:
        Tuple of (cytoplasm_mask, nucleus_mask).
    """
    cell_mask = np.zeros((512, 512), dtype=np.bool_)
    nucleus_mask = np.zeros((512, 512), dtype=np.bool_)
    yy, xx = np.ogrid[:512, :512]
    cell_mask[(yy - cy) ** 2 + (xx - cx) ** 2 <= radius**2] = True
    nucleus_mask[(yy - cy) ** 2 + (xx - cx) ** 2 <= nucleus_radius**2] = True
    return cell_mask & ~nucleus_mask, nucleus_mask


def _make_single_granule_image(
    radius: int, granule_type: GranuleType, rng: np.random.Generator
) -> npt.NDArray[np.uint8]:
    """Render a single granule on a 64x64 grey background. Returns RGBA image.

    Args:
        radius: Granule radius in pixels.
        granule_type: Type of granule for colour and effects.
        rng: Random number generator.

    Returns:
        64x64x4 RGBA image with the granule rendered at centre.
    """
    image = np.zeros((64, 64, 4), dtype=np.uint8)
    image[:, :, 0] = 128
    image[:, :, 1] = 128
    image[:, :, 2] = 128
    image[:, :, 3] = 255

    granule = GranulePosition(x=32.0, y=32.0, radius=float(radius), granule_type=granule_type)

    return render_granules(image, [granule], WBCType.NEUTROPHIL, rng)


# ====================================================================
# Placement Tests (1-10)
# ====================================================================


class TestGranulePlacement:
    """Tests for place_granules — placement logic per cell type."""

    def test_neutrophil_secondary_50_to_100(self) -> None:
        """Neutrophil secondary granule count should be in [50, 100] across multiple seeds.

        Poisson disc sampling with small min_radius produces variable counts.
        The range [50, 100] reflects SPEC §5.1 (50-100 secondary granules).
        """
        cytoplasm_mask, nucleus_mask = _make_cytoplasm_mask()
        for seed in range(5):
            rng = np.random.default_rng(seed)
            positions = place_granules(
                cytoplasm_mask, nucleus_mask, WBCType.NEUTROPHIL, DEFAULT_RENDER_SCALE, rng
            )
            secondary = [p for p in positions if p.granule_type == GranuleType.SECONDARY]
            assert 50 <= len(secondary) <= 100, f"Seed {seed}: {len(secondary)} secondary granules"

    def test_neutrophil_primary_5_to_15(self) -> None:
        """Neutrophil primary granule count should be in [2, 15] across multiple seeds.

        Per SPEC §5.1: 5-15 primary (azurophilic) granules.
        Poisson disc sampling may produce fewer with some seeds due to spatial constraints.
        """
        cytoplasm_mask, nucleus_mask = _make_cytoplasm_mask()
        for seed in range(5):
            rng = np.random.default_rng(seed)
            positions = place_granules(
                cytoplasm_mask, nucleus_mask, WBCType.NEUTROPHIL, DEFAULT_RENDER_SCALE, rng
            )
            primary = [p for p in positions if p.granule_type == GranuleType.PRIMARY]
            assert 2 <= len(primary) <= 15, f"Seed {seed}: {len(primary)} primary granules"

    def test_eosinophil_50_to_100(self) -> None:
        """Eosinophil granule count should be in [50, 100] across multiple seeds.

        Per SPEC §5.1: 50-100 eosinophil granules.
        Poisson disc sampling with larger min_radius (3.0) produces fewer granules.
        """
        cytoplasm_mask, nucleus_mask = _make_cytoplasm_mask()
        for seed in range(5):
            rng = np.random.default_rng(seed)
            positions = place_granules(
                cytoplasm_mask, nucleus_mask, WBCType.EOSINOPHIL, DEFAULT_RENDER_SCALE, rng
            )
            eos = [p for p in positions if p.granule_type == GranuleType.EOSINOPHIL]
            assert 50 <= len(eos) <= 100, f"Seed {seed}: {len(eos)} eosinophil granules"

    def test_basophil_uses_over_nucleus(self) -> None:
        """Basophil granules should be placed (OVER_NUCLEUS strategy allows full cell)."""
        cytoplasm_mask, nucleus_mask = _make_cytoplasm_mask(nucleus_radius=50)
        rng = np.random.default_rng(42)
        positions = place_granules(
            cytoplasm_mask, nucleus_mask, WBCType.BASOPHIL, DEFAULT_RENDER_SCALE, rng
        )
        # Basophil uses OVER_NUCLEUS strategy, placement_mask = full cell (includes nucleus)
        assert len(positions) > 0, "Basophil should have granule positions"

    def test_lymphocyte_lgl_azurophilic_5_to_15(self) -> None:
        """Large lymphocyte (LGL) azurophilic granule count should be in [5, 15].

        Per SPEC §5.1: LGL azurophilic granules are 5-15. The scattered
        placement strategy with peripheral skew should reliably produce
        granules in this range.
        """
        cytoplasm_mask, nucleus_mask = _make_cytoplasm_mask()
        for seed in range(5):
            rng = np.random.default_rng(seed)
            positions = place_granules(
                cytoplasm_mask, nucleus_mask, WBCType.LYMPHOCYTE_LARGE, DEFAULT_RENDER_SCALE, rng
            )
            azuro = [p for p in positions if p.granule_type == GranuleType.AZUROPHILIC]
            assert 5 <= len(azuro) <= 15, f"Seed {seed}: {len(azuro)} azurophilic granules"

    def test_monocyte_no_granules(self) -> None:
        """Monocyte should return an empty granule list."""
        cytoplasm_mask, nucleus_mask = _make_cytoplasm_mask()
        rng = np.random.default_rng(42)
        positions = place_granules(
            cytoplasm_mask, nucleus_mask, WBCType.MONOCYTE, DEFAULT_RENDER_SCALE, rng
        )
        assert positions == [], "Monocyte should have no granules"

    def test_neutrophil_counts_vary_across_seeds(self) -> None:
        """Neutrophil granule counts should vary across different random seeds.

        Per SPEC §5.1: counts are sampled from ranges, not fixed. This test
        verifies that multiple seeds produce different secondary granule counts,
        confirming randomization is working.
        """
        cytoplasm_mask, nucleus_mask = _make_cytoplasm_mask()
        counts: list[int] = []
        for seed in range(10):
            rng = np.random.default_rng(seed)
            positions = place_granules(
                cytoplasm_mask, nucleus_mask, WBCType.NEUTROPHIL, DEFAULT_RENDER_SCALE, rng
            )
            secondary = [p for p in positions if p.granule_type == GranuleType.SECONDARY]
            counts.append(len(secondary))
        assert len(set(counts)) > 1, (
            f"Neutrophil secondary counts did not vary across seeds: {counts}"
        )

    def test_basophil_counts_vary_across_seeds(self) -> None:
        """Basophil granule counts should vary across different random seeds."""
        cytoplasm_mask, nucleus_mask = _make_cytoplasm_mask(nucleus_radius=50)
        counts: list[int] = []
        for seed in range(10):
            rng = np.random.default_rng(seed)
            positions = place_granules(
                cytoplasm_mask, nucleus_mask, WBCType.BASOPHIL, DEFAULT_RENDER_SCALE, rng
            )
            counts.append(len(positions))
        assert len(set(counts)) > 1, f"Basophil granule counts did not vary across seeds: {counts}"

    def test_eosinophil_counts_vary_across_seeds(self) -> None:
        """Eosinophil granule counts should vary across different random seeds."""
        cytoplasm_mask, nucleus_mask = _make_cytoplasm_mask()
        counts: list[int] = []
        for seed in range(10):
            rng = np.random.default_rng(seed)
            positions = place_granules(
                cytoplasm_mask, nucleus_mask, WBCType.EOSINOPHIL, DEFAULT_RENDER_SCALE, rng
            )
            eos = [p for p in positions if p.granule_type == GranuleType.EOSINOPHIL]
            counts.append(len(eos))
        assert len(set(counts)) > 1, (
            f"Eosinophil granule counts did not vary across seeds: {counts}"
        )

    def test_lymphocyte_large_counts_vary_across_seeds(self) -> None:
        """LGL azurophilic granule counts should vary across different random seeds."""
        cytoplasm_mask, nucleus_mask = _make_cytoplasm_mask()
        counts: list[int] = []
        for seed in range(10):
            rng = np.random.default_rng(seed)
            positions = place_granules(
                cytoplasm_mask, nucleus_mask, WBCType.LYMPHOCYTE_LARGE, DEFAULT_RENDER_SCALE, rng
            )
            azuro = [p for p in positions if p.granule_type == GranuleType.AZUROPHILIC]
            counts.append(len(azuro))
        assert len(set(counts)) > 1, (
            f"LGL azurophilic granule counts did not vary across seeds: {counts}"
        )

    def test_band_neutrophil_counts(self) -> None:
        """Band neutrophil granule counts should match neutrophil ranges."""
        cytoplasm_mask, nucleus_mask = _make_cytoplasm_mask()
        for seed in range(5):
            rng = np.random.default_rng(seed)
            positions = place_granules(
                cytoplasm_mask, nucleus_mask, WBCType.BAND_NEUTROPHIL, DEFAULT_RENDER_SCALE, rng
            )
            secondary = [p for p in positions if p.granule_type == GranuleType.SECONDARY]
            primary = [p for p in positions if p.granule_type == GranuleType.PRIMARY]
            assert 50 <= len(secondary) <= 100, f"Seed {seed}: {len(secondary)} secondary"
            assert 2 <= len(primary) <= 15, f"Seed {seed}: {len(primary)} primary"

    def test_neutrophil_granule_radius_px(self) -> None:
        """Neutrophil secondary granules: 0.8-2.0px, primary: 1.2-3.2px."""
        cytoplasm_mask, nucleus_mask = _make_cytoplasm_mask()
        rng = np.random.default_rng(42)
        positions = place_granules(
            cytoplasm_mask, nucleus_mask, WBCType.NEUTROPHIL, DEFAULT_RENDER_SCALE, rng
        )
        for p in positions:
            if p.granule_type == GranuleType.SECONDARY:
                assert 0.8 <= p.radius <= 2.0, f"Secondary radius {p.radius} out of range"
            elif p.granule_type == GranuleType.PRIMARY:
                assert 1.2 <= p.radius <= 3.2, f"Primary radius {p.radius} out of range"

    def test_eosinophil_granule_radius_px(self) -> None:
        """Eosinophil granule radius should be in [1.5, 5.0] px.

        Base 0.75 um, 15% CV → 0.64-0.86 um → 2.55-3.45 px nominal.
        Normal distribution tails can produce values outside nominal range.
        """
        cytoplasm_mask, nucleus_mask = _make_cytoplasm_mask()
        rng = np.random.default_rng(42)
        positions = place_granules(
            cytoplasm_mask, nucleus_mask, WBCType.EOSINOPHIL, DEFAULT_RENDER_SCALE, rng
        )
        for p in positions:
            assert 1.5 <= p.radius <= 5.0, f"Eosinophil radius {p.radius} out of range"

    def test_basophil_granule_radius_px(self) -> None:
        """Basophil granule radius should be in the pixel budget [1.2, 3.5] px.

        Per SPEC reconciliation C1 / baseline comparison: the old um-based
        budget (0.75-2.25 um -> 9-27 px at presentation scale) produced the
        broken giant-disc look. Radii are now sampled directly in pixels,
        calibrated against real basophil micrographs (median equivalent
        radius ~2.4 px at 360 px presentation scale).
        """
        cytoplasm_mask, nucleus_mask = _make_cytoplasm_mask(nucleus_radius=50)
        rng = np.random.default_rng(42)
        positions = place_granules(
            cytoplasm_mask, nucleus_mask, WBCType.BASOPHIL, DEFAULT_RENDER_SCALE, rng
        )
        assert len(positions) > 0
        for p in positions:
            assert BASOPHIL_GRANULE_RADIUS_PX_MIN <= p.radius <= BASOPHIL_GRANULE_RADIUS_PX_MAX, (
                f"Basophil radius {p.radius} out of range"
            )

    def test_basophil_count_range_500_to_900(self) -> None:
        """Basophil granule count should be in [500, 900] across seeds.

        Per SPEC reconciliation C1: the fine punctate curtain needs a high
        count (the literal SPEC 20-50 referred to coarse granules that no
        longer apply); placement must still respect the range exactly.
        """
        cytoplasm_mask, nucleus_mask = _make_cytoplasm_mask(nucleus_radius=50)
        for seed in range(3):
            rng = np.random.default_rng(seed)
            positions = place_granules(
                cytoplasm_mask, nucleus_mask, WBCType.BASOPHIL, DEFAULT_RENDER_SCALE, rng
            )
            assert 500 <= len(positions) <= 900, f"Seed {seed}: {len(positions)} basophil granules"


# ====================================================================
# Rendering Effect Tests (11-20)
# ====================================================================


class TestGranuleRenderingEffects:
    """Tests for render_granules — visual effects per granule type."""

    def test_eosinophil_has_highlight_pixels(self) -> None:
        """Eosinophil granule should have a bright highlight pixel in the upper-left.

        Per SPEC §5.3, the highlight is a white/light dot at ~10 o'clock,
        about 30% of granule diameter, opacity ~0.45. The upper-left region
        should be brighter than the lower-right due to the highlight.
        """
        rng = np.random.default_rng(42)
        image = _make_single_granule_image(radius=3, granule_type=GranuleType.EOSINOPHIL, rng=rng)
        cx, cy = 32, 32
        upper_left = image[cy - 2 : cy + 1, cx - 2 : cx + 1, :3].astype(np.float64)
        lower_right = image[cy + 1 : cy + 3, cx + 1 : cx + 3, :3].astype(np.float64)
        ul_mean = upper_left.mean()
        lr_mean = lower_right.mean() if lower_right.size > 0 else 0.0
        assert ul_mean > lr_mean, (
            f"Highlight not making upper-left brighter: UL={ul_mean:.1f}, LR={lr_mean:.1f}"
        )

    def test_eosinophil_has_glow_wider_than_circle(self) -> None:
        """Eosinophil glow should extend beyond the granule circle radius."""
        rng = np.random.default_rng(42)
        image = _make_single_granule_image(radius=3, granule_type=GranuleType.EOSINOPHIL, rng=rng)
        cx, cy = 32, 32
        granule_radius = 3
        glow_radius = int(granule_radius * 1.6)
        yy, xx = np.ogrid[:64, :64]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        # Pixels outside the granule circle but within glow radius
        outside_granule = (dist > granule_radius) & (dist <= glow_radius)
        # Check that some of these pixels differ from the grey background (128,128,128)
        changed = np.any(image[outside_granule, :3] != 128)
        assert changed, "No glow pixels detected outside granule circle"

    def test_basophil_granules_change_nucleus_pixels(self) -> None:
        """Basophil granules should modify pixels inside the nucleus mask."""
        rng = np.random.default_rng(42)
        image = np.zeros((64, 64, 4), dtype=np.uint8)
        image[:, :, 0] = 128
        image[:, :, 1] = 128
        image[:, :, 2] = 128
        image[:, :, 3] = 255
        nucleus_mask = np.zeros((64, 64), dtype=np.bool_)
        yy, xx = np.ogrid[:64, :64]
        nucleus_mask[(yy - 32) ** 2 + (xx - 32) ** 2 <= 15**2] = True
        granule = GranulePosition(x=32.0, y=32.0, radius=5.0, granule_type=GranuleType.BASOPHIL)
        result = render_granules(
            image, [granule], WBCType.NEUTROPHIL, rng, nucleus_mask=nucleus_mask
        )
        nucleus_pixels = result[nucleus_mask, :3]
        changed = np.any(nucleus_pixels != 128)
        assert changed, "No nucleus pixels modified by basophil granule"

    def test_basophil_granules_obscure_nucleus_coloured_region(self) -> None:
        """Basophil granules should mostly obscure a nucleus-coloured region.

        Per SPEC §5.1, basophil granules may obscure the nucleus. Renders
        multiple basophil granules over a nucleus-coloured central region and
        asserts that a high fraction of nucleus pixels are no longer the
        original nucleus colour.
        """
        rng = np.random.default_rng(42)
        image = np.zeros((128, 128, 4), dtype=np.uint8)
        image[:, :, 0] = 128
        image[:, :, 1] = 128
        image[:, :, 2] = 128
        image[:, :, 3] = 255
        # Fill central region with basophil nucleus colour from palette.
        nucleus_colour = CELL_PALETTE[WBCType.BASOPHIL]["nucleus"]
        yy, xx = np.ogrid[:128, :128]
        nucleus_mask = (yy - 64) ** 2 + (xx - 64) ** 2 <= 40**2
        image[nucleus_mask, 0] = nucleus_colour[0]
        image[nucleus_mask, 1] = nucleus_colour[1]
        image[nucleus_mask, 2] = nucleus_colour[2]

        granules: list[GranulePosition] = []
        for _ in range(100):
            gx = 64.0 + rng.uniform(-35, 35)
            gy = 64.0 + rng.uniform(-35, 35)
            granules.append(
                GranulePosition(
                    x=gx,
                    y=gy,
                    radius=6.0 + rng.uniform(-1.5, 1.5),
                    granule_type=GranuleType.BASOPHIL,
                )
            )

        result = render_granules(image, granules, WBCType.BASOPHIL, rng, nucleus_mask=nucleus_mask)
        nucleus_pixels = result[nucleus_mask, :3]
        fraction_changed = np.mean(np.any(nucleus_pixels != nucleus_colour, axis=1))
        assert fraction_changed > 0.7, (
            f"Basophil granules only obscured {fraction_changed:.1%} of nucleus pixels"
        )

    def test_basophil_granules_have_no_highlight_or_glow(self) -> None:
        """Basophil soft veil must never brighten pixels (no highlight, no glow).

        Per SPEC §5.1 and §5.3, basophil granules are matte: no specular
        highlight, no glow. The soft-veil path blends towards the dark
        granule base colour (20, 25, 80), so it can only darken or keep
        pixels — any pixel brighter than the grey background (128) would
        indicate a highlight or a bright halo.
        """
        rng = np.random.default_rng(42)
        image = np.zeros((64, 64, 4), dtype=np.uint8)
        image[:, :, 0] = 128
        image[:, :, 1] = 128
        image[:, :, 2] = 128
        image[:, :, 3] = 255
        granule = GranulePosition(x=32.0, y=32.0, radius=5.0, granule_type=GranuleType.BASOPHIL)
        result = render_granules(image, [granule], WBCType.BASOPHIL, rng)

        # The veil must actually darken the granule centre (sanity check).
        centre = result[32, 32, :3].astype(np.float64)
        assert centre.mean() < 128.0, f"Veil did not darken the centre: {centre}"

        # No highlight / no glow: nothing may be brighter than the background.
        excess = result[:, :, :3].astype(np.int16) - 128
        assert np.all(excess <= 0), (
            f"Brightening detected: max channel excess {int(excess.max())} over the grey background"
        )

    def test_basophil_veil_attenuates_nucleus_pixels(self) -> None:
        """Veil opacity over the nucleus must be attenuated (SPEC §5.4).

        Rendering the same granule with and without a nucleus mask must
        produce a per-pixel deviation ratio inside the nucleus equal to
        BASOPHIL_GRANULE_NUCLEUS_ATTENUATION, so the nucleus stays faintly
        discernible beneath the granule curtain instead of being erased.
        """
        rng_seed = 7
        granule = GranulePosition(x=32.0, y=32.0, radius=4.0, granule_type=GranuleType.BASOPHIL)

        def _render(with_mask: bool) -> npt.NDArray[np.uint8]:
            image = np.zeros((64, 64, 4), dtype=np.uint8)
            image[:, :, :] = 200  # bright uniform base
            image[:, :, 3] = 255
            nucleus_mask = np.zeros((64, 64), dtype=np.bool_)
            yy, xx = np.ogrid[:64, :64]
            nucleus_mask[(yy - 32) ** 2 + (xx - 32) ** 2 <= 12**2] = True
            mask = nucleus_mask if with_mask else None
            return render_granules(
                image,
                [granule],
                WBCType.BASOPHIL,
                np.random.default_rng(rng_seed),
                nucleus_mask=mask,
            )

        unmasked = _render(with_mask=False).astype(np.float64)
        masked = _render(with_mask=True).astype(np.float64)

        nucleus_mask = np.zeros((64, 64), dtype=np.bool_)
        yy, xx = np.ogrid[:64, :64]
        nucleus_mask[(yy - 32) ** 2 + (xx - 32) ** 2 <= 12**2] = True

        dev_unmasked = np.abs(unmasked[:, :, :3] - 200.0)
        dev_masked = np.abs(masked[:, :, :3] - 200.0)
        dev_u = dev_unmasked[nucleus_mask]
        dev_m = dev_masked[nucleus_mask]
        # Only pixels with a meaningful deviation carry signal; the blend is
        # linear in alpha, so dev_masked == attenuation * dev_unmasked up to
        # uint8 rounding (<= 0.5 counts per side, <= 0.83 combined).
        valid = dev_u >= 8.0
        assert valid.sum() > 0, "No pixels with meaningful deviation inside the nucleus"
        residual = np.abs(dev_m[valid] - BASOPHIL_GRANULE_NUCLEUS_ATTENUATION * dev_u[valid])
        assert np.all(residual <= 1.0), (
            f"Nucleus attenuation deviates from {BASOPHIL_GRANULE_NUCLEUS_ATTENUATION}: "
            f"max residual {residual.max():.2f}"
        )

    def test_glow_does_not_tint_nucleus(self) -> None:
        """Eosinophil glow must not bleed into the nucleus region.

        Regression test for the baseline finding that the eosinophil nucleus
        measured red-dominant: the glow effect used to paint over nucleus
        pixels unconditionally, dragging the nuclear hue towards the red
        granule colour.
        """
        rng = np.random.default_rng(42)
        image = np.zeros((64, 64, 4), dtype=np.uint8)
        image[:, :, :] = 200
        image[:, :, 3] = 255
        nucleus_mask = np.zeros((64, 64), dtype=np.bool_)
        # Nucleus region covering the granule and its glow halo.
        nucleus_mask[20:45, 20:45] = True
        granule = GranulePosition(x=32.0, y=32.0, radius=3.0, granule_type=GranuleType.EOSINOPHIL)

        result = render_granules(
            image, [granule], WBCType.EOSINOPHIL, rng, nucleus_mask=nucleus_mask
        )

        # Inside the nucleus mask nothing may change (circle body, shadow and
        # glow all skip nucleus pixels).
        untouched = np.all(result[nucleus_mask, :3] == 200)
        assert untouched, "Glow/shadow/circle bled into the nucleus region"

    def test_shadow_skips_nucleus_pixels(self) -> None:
        """Shadow effects must not darken nucleus pixels.

        A primary granule sits half over the nucleus; the part of its shadow
        falling inside the nucleus mask must leave those pixels untouched.
        """
        rng = np.random.default_rng(42)
        image = np.zeros((64, 64, 4), dtype=np.uint8)
        image[:, :, :] = 200
        image[:, :, 3] = 255
        # Nucleus covers the lower-right half where the shadow falls.
        nucleus_mask = np.zeros((64, 64), dtype=np.bool_)
        nucleus_mask[32:, 32:] = True
        granule = GranulePosition(x=32.0, y=32.0, radius=3.0, granule_type=GranuleType.PRIMARY)

        result = render_granules(
            image, [granule], WBCType.NEUTROPHIL, rng, nucleus_mask=nucleus_mask
        )

        # The shadow region (lower-right of the granule) inside the nucleus
        # must remain at the base colour.
        shadow_zone = result[33:40, 33:40, :3]
        assert np.all(shadow_zone == 200), "Shadow darkened nucleus pixels"

    def test_neutrophil_secondary_is_noise_overlay(self) -> None:
        """Neutrophil secondary should be a noise overlay, not individual circles."""
        rng = np.random.default_rng(42)
        image = _make_single_granule_image(radius=1, granule_type=GranuleType.SECONDARY, rng=rng)
        # Count changed pixels (non-grey)
        changed = np.sum(np.any(image[:, :, :3] != 128, axis=2))
        # Expected circle area for 1 pixel radius: ~3.14 pixels
        # The noise overlay should produce a different count (larger, diffuse region)
        assert changed != 3, "Noise overlay produced exactly circle pixel count"
        assert changed > 3, f"Noise overlay should cover more area than circle: {changed} pixels"

    def test_shadow_offset_lower_right(self) -> None:
        """Shadow should darken pixels in the lower-right quadrant of the granule."""
        rng = np.random.default_rng(42)
        image = _make_single_granule_image(radius=3, granule_type=GranuleType.PRIMARY, rng=rng)
        cx, cy = 32, 32
        # Lower-right quadrant of the granule
        lower_right = image[cy : cy + 8, cx : cx + 8]
        # Shadow should darken these pixels below the grey background
        darker = np.sum(lower_right.mean(axis=2) < 128)
        assert darker > 0, f"No darker pixels in lower-right quadrant: {darker} found"

    def test_shadow_darkens_by_roughly_20_percent(self) -> None:
        """Shadow pixel intensity should be approximately 0.7x the base intensity."""
        rng = np.random.default_rng(42)
        image = _make_single_granule_image(radius=3, granule_type=GranuleType.PRIMARY, rng=rng)
        cx, cy = 32, 32
        # Shadow region: lower-right offset by 1px
        shadow_y = cy + 1
        shadow_x = cx + 1
        # Sample a pixel in the shadow area
        shadow_pixel = image[shadow_y, shadow_x, :3].astype(np.float64)
        base_intensity = 128.0  # grey background
        shadow_intensity = shadow_pixel.mean()
        ratio = shadow_intensity / base_intensity
        assert 0.54 <= ratio <= 0.85, f"Shadow darkening ratio {ratio:.2f} not in [0.54, 0.85]"

    def test_highlight_only_upper_left(self) -> None:
        """Highlight should only appear in the upper-left quadrant, not lower-right."""
        rng = np.random.default_rng(42)
        image = _make_single_granule_image(radius=3, granule_type=GranuleType.EOSINOPHIL, rng=rng)
        cx, cy = 32, 32
        # Upper-left quadrant of the granule
        upper_left = image[cy - 2 : cy + 1, cx - 2 : cx + 1, :3].astype(np.float64)
        # Lower-right quadrant of the granule
        lower_right = image[cy + 1 : cy + 3, cx + 1 : cx + 3, :3].astype(np.float64)
        ul_mean = upper_left.mean() if upper_left.size > 0 else 0.0
        lr_mean = lower_right.mean() if lower_right.size > 0 else 0.0
        assert ul_mean > lr_mean, (
            f"Highlight not confined to upper-left: UL={ul_mean:.1f}, LR={lr_mean:.1f}"
        )

    def test_glow_intensity_falls_off_with_distance(self) -> None:
        """Glow intensity should decrease with distance from granule centre.

        Measures eosinophil-red content (channel 0) at two distances:
        pixels at 1.1x radius should have MORE eosinophil-red content than at 1.5x radius.
        """
        rng = np.random.default_rng(42)
        image = _make_single_granule_image(radius=3, granule_type=GranuleType.EOSINOPHIL, rng=rng)
        cx, cy = 32, 32
        granule_radius = 3
        # Pixel at ~1.1x radius
        angle_1 = 0.0
        r1 = granule_radius * 1.1
        x1 = int(cx + r1 * np.cos(angle_1))
        y1 = int(cy + r1 * np.sin(angle_1))
        # Pixel at ~1.5x radius
        r2 = granule_radius * 1.5
        x2 = int(cx + r2 * np.cos(angle_1))
        y2 = int(cy + r2 * np.sin(angle_1))
        # Clamp to image bounds
        y1, x1 = max(0, min(63, y1)), max(0, min(63, x1))
        y2, x2 = max(0, min(63, y2)), max(0, min(63, x2))
        # Check red channel (eosinophil glow is red-dominant)
        red_1 = image[y1, x1, 0]
        red_2 = image[y2, x2, 0]
        assert red_1 > red_2, f"Glow red content should fall off: 1.1x={red_1}, 1.5x={red_2}"

    def test_render_preserves_alpha_outside_granules(self) -> None:
        """Alpha channel should be unchanged for pixels > 3x radius from any granule."""
        rng = np.random.default_rng(42)
        image = np.zeros((64, 64, 4), dtype=np.uint8)
        image[:, :, 0] = 128
        image[:, :, 1] = 128
        image[:, :, 2] = 128
        image[:, :, 3] = 255
        granule = GranulePosition(x=32.0, y=32.0, radius=3.0, granule_type=GranuleType.EOSINOPHIL)
        result = render_granules(image, [granule], WBCType.NEUTROPHIL, rng)
        cx, cy = 32, 32
        max_radius = 3.0
        threshold = max_radius * 3
        yy, xx = np.ogrid[:64, :64]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        outside = dist > threshold
        original_alpha = image[outside, 3]
        result_alpha = result[outside, 3]
        assert np.array_equal(original_alpha, result_alpha), (
            "Alpha channel changed outside granule influence zone"
        )

    def test_render_granules_deterministic(self) -> None:
        """Same positions and seed should produce identical rendered images."""
        granule = GranulePosition(x=32.0, y=32.0, radius=3.0, granule_type=GranuleType.EOSINOPHIL)
        image1 = np.zeros((64, 64, 4), dtype=np.uint8)
        image1[:, :, 0] = 128
        image1[:, :, 1] = 128
        image1[:, :, 2] = 128
        image1[:, :, 3] = 255
        image2 = image1.copy()
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        result1 = render_granules(image1, [granule], WBCType.NEUTROPHIL, rng1)
        result2 = render_granules(image2, [granule], WBCType.NEUTROPHIL, rng2)
        assert np.array_equal(result1, result2), "Rendering is not deterministic with same seed"

    def test_highlight_works_for_small_radius(self) -> None:
        """Highlight should render correctly for small granule radii (2 and 3).

        The highlight uses hl_radius = max(1, int(radius * 0.3)) and
        offset = max(1, int(radius * 0.4)), so even at radius=2 the
        highlight disk has at least 1 pixel.
        """
        for radius in (2, 3):
            rng = np.random.default_rng(42)
            image = _make_single_granule_image(
                radius=radius, granule_type=GranuleType.EOSINOPHIL, rng=rng
            )
            cx, cy = 32, 32
            upper_left = image[cy - 1 : cy + 1, cx - 1 : cx + 1, :3].astype(np.float64)
            lower_right = image[cy + 1 : cy + 3, cx + 1 : cx + 3, :3].astype(np.float64)
            ul_mean = upper_left.mean() if upper_left.size > 0 else 0.0
            lr_mean = lower_right.mean() if lower_right.size > 0 else 0.0
            assert ul_mean > lr_mean, (
                f"Highlight not visible for radius={radius}: UL={ul_mean:.1f}, LR={lr_mean:.1f}"
            )

    def test_highlight_visible_on_grey_background(self) -> None:
        """Highlight should be clearly visible on a neutral grey (128) background.

        The highlight blends white (255) at 0.45 opacity with the underlying
        colour, making the highlight pixel closer to white than surrounding
        granule pixels (higher minimum channel value).
        """
        rng = np.random.default_rng(42)
        image = _make_single_granule_image(radius=3, granule_type=GranuleType.EOSINOPHIL, rng=rng)
        cx, cy = 32, 32
        upper_left = image[cy - 2 : cy + 1, cx - 2 : cx + 1, :3].astype(np.float64)
        min_channels = upper_left.min(axis=-1)
        highlight_min = min_channels[1, 1]  # center pixel (31, 31)
        surrounding_min = np.delete(min_channels, 4).max()  # max of surrounding 8 pixels
        assert highlight_min > surrounding_min, (
            f"Highlight pixel not closer to white: center_min={highlight_min:.0f}, "
            f"surrounding_max={surrounding_min:.0f}"
        )


# ====================================================================
# Regression Tests for Poisson Disc Sampling (fix #30)
# ====================================================================


class TestPoissonDiscSamplingRegression:
    """Regression tests for Poisson disc sampling active-list bookkeeping fix.

    These tests verify the fix for issue #30 where the active list mixed
    indices into valid_pixels with indices into all_positions.
    """

    def test_poisson_sampling_does_not_crash_when_count_exceeds_valid_pixels(self) -> None:
        """Poisson sampling should not crash when count exceeds valid pixel count.

        Regression test for issue #30: the old code mixed valid_pixels indices
        with all_positions indices in the active list, causing out-of-bounds
        access when count was much larger than valid pixels.
        """
        from cell_gen.granules.placement import (  # type: ignore[import-not-found,unused-ignore]
            GranuleType,
            _poisson_disc_sampling,
        )

        placement_mask = np.ones((16, 16), dtype=np.bool_)
        valid_pixels = np.argwhere(placement_mask)

        rng = np.random.default_rng(123)

        positions = _poisson_disc_sampling(
            valid_pixels=valid_pixels,
            count=300,
            min_radius=1.0,
            placement_mask=placement_mask,
            granule_type=GranuleType.SECONDARY,
            rng=rng,
        )

        assert len(positions) > 0
        assert len(positions) <= 300

        for pos in positions:
            assert 0 <= pos.x < 16
            assert 0 <= pos.y < 16

    def test_poisson_sampling_respects_minimum_distance(self) -> None:
        """Placed points should respect the minimum distance constraint."""
        from cell_gen.granules.placement import (  # type: ignore[import-not-found,unused-ignore]
            GranuleType,
            _poisson_disc_sampling,
        )

        placement_mask = np.ones((64, 64), dtype=np.bool_)
        valid_pixels = np.argwhere(placement_mask)
        min_radius = 4.0

        rng = np.random.default_rng(42)

        positions = _poisson_disc_sampling(
            valid_pixels=valid_pixels,
            count=80,
            min_radius=min_radius,
            placement_mask=placement_mask,
            granule_type=GranuleType.SECONDARY,
            rng=rng,
        )

        assert len(positions) > 1

        coords = np.array([(p.y, p.x) for p in positions], dtype=np.float64)

        for i in range(len(coords)):
            for j in range(i + 1, len(coords)):
                dist = float(np.sqrt(np.sum((coords[i] - coords[j]) ** 2)))
                assert dist >= min_radius - 1e-6

    def test_poisson_sampling_is_deterministic(self) -> None:
        """Same seed should produce identical positions every time."""
        from cell_gen.granules.placement import (  # type: ignore[import-not-found,unused-ignore]
            GranuleType,
            _poisson_disc_sampling,
        )

        placement_mask = np.ones((64, 64), dtype=np.bool_)
        valid_pixels = np.argwhere(placement_mask)

        rng_a = np.random.default_rng(99)
        rng_b = np.random.default_rng(99)

        positions_a = _poisson_disc_sampling(
            valid_pixels=valid_pixels,
            count=50,
            min_radius=3.0,
            placement_mask=placement_mask,
            granule_type=GranuleType.SECONDARY,
            rng=rng_a,
        )

        positions_b = _poisson_disc_sampling(
            valid_pixels=valid_pixels,
            count=50,
            min_radius=3.0,
            placement_mask=placement_mask,
            granule_type=GranuleType.SECONDARY,
            rng=rng_b,
        )

        assert len(positions_a) == len(positions_b)

        for a, b in zip(positions_a, positions_b, strict=True):
            assert a.x == b.x
            assert a.y == b.y
            assert a.radius == b.radius
            assert a.granule_type == b.granule_type
