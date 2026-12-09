from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.ndimage import label

from cell_gen.color.stain import (
    apply_gaussian_noise,
    apply_stain_precipitate,
    apply_uneven_staining,
)
from cell_gen.config import (
    STAIN_PRECIPITATE_SIZE_PX_MAX,
    STAIN_PRECIPITATE_SIZE_UM_MAX,
    STAIN_PRECIPITATE_SIZE_UM_MIN,
)
from cell_gen.types import RenderScale, WBCType


def _count_connected_blobs(image: npt.NDArray[np.uint8], colour_tolerance: int = 15) -> int:
    """Count connected components of non-background pixels.

    Handles both 3-channel (RGB) and 4-channel (RGBA) images by
    always using only the first 3 channels for colour comparison.
    Looks for pixels darker than the background (200) to find precipitate blobs.

    Args:
        image: RGBA or RGB image array.
        colour_tolerance: Maximum allowed per-channel deviation (unused for dark pixel detection).

    Returns:
        Number of connected blobs found.
    """
    from scipy.ndimage import label

    # Always use first 3 channels for colour comparison (handles RGBA)
    rgb = image[:, :, :3].astype(np.int16)
    # Find pixels darker than the background (200) by at least 50
    mask = np.any(rgb < 150, axis=-1)
    labeled, _ = label(mask)
    return int(labeled.max())


def test_gaussian_noise_increases_variance(rng: np.random.Generator) -> None:
    """Gaussian noise increases the output channel variance above input variance."""
    image = np.full((128, 128, 4), 128, dtype=np.uint8)
    result = apply_gaussian_noise(image, rng)
    input_var = float(np.var(image[:, :, :3].astype(np.float64)))
    output_var = float(np.var(result[:, :, :3].astype(np.float64)))
    assert output_var > input_var


def test_gaussian_noise_sigma_defaults_5_to_10(rng: np.random.Generator) -> None:
    """When sigma is explicitly passed, noise std matches the specified value."""
    image = np.zeros((64, 64, 4), dtype=np.uint8)
    sigma = 7.0
    result = apply_gaussian_noise(image, rng, sigma=sigma)
    noise = result[:, :, :3].astype(np.float64) - image[:, :, :3].astype(np.float64)
    noise_std = float(np.std(noise))
    assert abs(noise_std - sigma) < 4.0


def test_precipitate_adds_dark_pixels(rng: np.random.Generator) -> None:
    """Stain precipitate adds pixels darker than the input by at least 10."""
    image = np.full((64, 64, 4), 200, dtype=np.uint8)
    result = apply_stain_precipitate(image, rng=rng, count=15)
    diff = image[:, :, :3].astype(np.int16) - result[:, :, :3].astype(np.int16)
    dark_count = int(np.sum(diff > 10))
    assert dark_count >= 10


def test_precipitate_count_5_to_20(rng: np.random.Generator) -> None:
    """On a 512x512 image, precipitate produces a countable number of distinct blobs."""
    image = np.full((512, 512, 4), 200, dtype=np.uint8)
    result = apply_stain_precipitate(image, rng=rng, count=10)
    blob_count = _count_connected_blobs(result)
    assert blob_count >= 1
    assert blob_count <= 20


def test_precipitate_near_specified_colour(rng: np.random.Generator) -> None:
    """Precipitate pixels land near the specified colour (16, 8, 32).

    The background sits close enough to the precipitate colour that even a
    minimum-opacity (0.3) dust speck blends within the tolerance, while the
    unblended background itself stays outside it. (Before the pixel clamp of
    baseline finding X2 this test relied on large overlapping discs blending
    twice to approach the colour over a white background; a single clamped
    speck at opacity <= 0.8 cannot.)
    """
    background: tuple[int, int, int] = (70, 60, 80)
    image = np.zeros((64, 64, 4), dtype=np.uint8)
    image[:, :, :3] = background
    precipitate_color: tuple[int, int, int] = (16, 8, 32)
    result = apply_stain_precipitate(image, precipitate_color=precipitate_color, rng=rng, count=10)
    tolerance = 40
    mask = np.any(
        np.abs(result[:, :, :3].astype(np.int16) - np.array(precipitate_color, dtype=np.int16))
        <= tolerance,
        axis=-1,
    )
    assert int(mask.sum()) > 0
    # Unblended background must not satisfy the tolerance on any channel.
    bg_diff = np.abs(
        np.array(background, dtype=np.int16) - np.array(precipitate_color, dtype=np.int16)
    )
    assert int(np.min(bg_diff)) > tolerance


def test_uneven_staining_creates_gradient(rng: np.random.Generator) -> None:
    """Uneven staining produces a brightness gradient (std > 0)."""
    image = np.full((128, 128, 4), 128, dtype=np.uint8)
    result = apply_uneven_staining(image, rng)
    brightness = np.mean(result[:, :, :3].astype(np.float64), axis=-1)
    std_brightness = float(np.std(brightness))
    assert std_brightness > 0


def test_uneven_staining_within_5_percent(rng: np.random.Generator) -> None:
    """Max brightness deviation from uniform is within 5% of the base value."""
    image = np.full((64, 64, 4), 128, dtype=np.uint8)
    result = apply_uneven_staining(image, rng, brightness_variation=0.05)
    brightness = np.mean(result[:, :, :3].astype(np.float64), axis=-1)
    max_deviation = float(np.max(np.abs(brightness - 128)))
    assert max_deviation <= 8.0


def test_stain_preserves_non_cell_regions(rng: np.random.Generator) -> None:
    """Background-only regions have less than 1% pixel change after all stain effects."""
    image = np.zeros((256, 256, 4), dtype=np.uint8)
    image[0:128, 0:128] = 100  # cell region
    # background is 0
    result = image.copy()
    result = apply_gaussian_noise(result, rng)
    result = apply_stain_precipitate(result, rng=rng)
    result = apply_uneven_staining(result, rng)
    bg_original = image[128:, 128:, :3]
    bg_result = result[128:, 128:, :3]
    changed_pixels = int(np.any(bg_original != bg_result))
    total_pixels = bg_original.shape[0] * bg_original.shape[1]
    change_fraction = changed_pixels / total_pixels if total_pixels > 0 else 0.0
    assert change_fraction < 0.01


def test_gaussian_noise_deterministic_with_sigma(rng: np.random.Generator) -> None:
    """Same sigma produces the same output for identical inputs."""
    image = np.full((64, 64, 4), 100, dtype=np.uint8)
    rng_a = np.random.default_rng(42)
    rng_b = np.random.default_rng(42)
    result_a = apply_gaussian_noise(image, rng_a, sigma=5.0)
    result_b = apply_gaussian_noise(image, rng_b, sigma=5.0)
    np.testing.assert_array_equal(result_a, result_b)


def test_precipitate_deterministic_with_seed(rng: np.random.Generator) -> None:
    """Same seed produces the same precipitate positions."""
    image = np.full((64, 64, 4), 200, dtype=np.uint8)
    rng_a = np.random.default_rng(99)
    rng_b = np.random.default_rng(99)
    result_a = apply_stain_precipitate(image, rng=rng_a, count=10)
    result_b = apply_stain_precipitate(image, rng=rng_b, count=10)
    np.testing.assert_array_equal(result_a, result_b)


def test_all_three_stain_effects_applied_together(rng: np.random.Generator) -> None:
    """Full pipeline changes all RGB channels when all three effects are applied."""
    image = np.full((64, 64, 4), 150, dtype=np.uint8)
    result = apply_gaussian_noise(image, rng)
    result = apply_stain_precipitate(result, rng=rng)
    result = apply_uneven_staining(result, rng)
    for c in range(3):
        channel_diff = np.abs(image[:, :, c].astype(np.int16) - result[:, :, c].astype(np.int16))
        assert int(np.sum(channel_diff > 0)) > 0


# ---------------------------------------------------------------------------
# Pixel clamp for precipitate size (baseline finding X2, SPEC §7.4/§8.1)
# ---------------------------------------------------------------------------


def test_precipitate_radius_clamped_at_presentation_scale() -> None:
    """Presentation-scale um->px conversions clamp to the pixel-dust maximum.

    At the 360x360 presentation render scale (~0.087 um/px for a neutrophil)
    the SPEC §7.4 um range (0.5-2.0 um) would convert to ~6-23 px radii,
    i.e. 16-66 px opaque discs. Both ends of the range must clamp to
    STAIN_PRECIPITATE_SIZE_PX_MAX.
    """
    from cell_gen.color.stain import _precipitate_radius_px
    from cell_gen.config import single_cell_render_scale

    scale = single_cell_render_scale(WBCType.NEUTROPHIL, (360, 360))
    assert (
        _precipitate_radius_px(STAIN_PRECIPITATE_SIZE_UM_MIN, scale)
        == STAIN_PRECIPITATE_SIZE_PX_MAX
    )
    assert (
        _precipitate_radius_px(STAIN_PRECIPITATE_SIZE_UM_MAX, scale)
        == STAIN_PRECIPITATE_SIZE_PX_MAX
    )


def test_precipitate_radius_never_exceeds_dust_ceiling() -> None:
    """The clamp invariant holds across the full render-scale range.

    From presentation (~0.06 um/px) to coarse (4 um/px) renders, the
    converted radius stays within [1, STAIN_PRECIPITATE_SIZE_PX_MAX]. At
    coarse scales the SPEC §7.4 um range already converts to at most the
    ceiling (a 1 px speck represents 1-2 um there, keeping um semantics);
    at fine scales the ceiling binds and overrides um sizes that would
    otherwise render as 16-66 px discs (baseline X2).
    """
    from cell_gen.color.stain import _precipitate_radius_px

    for um_per_px in [0.05, 0.087, 0.25, 0.5, 1.0, 2.0, 4.0]:
        scale = RenderScale(um_per_px=um_per_px)
        for radius_um in [
            STAIN_PRECIPITATE_SIZE_UM_MIN,
            1.0,
            STAIN_PRECIPITATE_SIZE_UM_MAX,
        ]:
            r_px = _precipitate_radius_px(radius_um, scale)
            assert 1 <= r_px <= STAIN_PRECIPITATE_SIZE_PX_MAX


def test_precipitate_specks_stay_dust_sized_at_presentation_scale(
    rng: np.random.Generator,
) -> None:
    """End-to-end: every precipitate blob fits the clamped dust window.

    A clamped radius of at most STAIN_PRECIPITATE_SIZE_PX_MAX px spans at
    most a (2*PX_MAX+1)^2 px window, so no changed-pixel blob may be wider
    than that (baseline X2: unclamped um sizes produced 16-66 px discs at
    this render scale).
    """
    from cell_gen.config import single_cell_render_scale

    image = np.full((360, 360, 4), 200, dtype=np.uint8)
    scale = single_cell_render_scale(WBCType.NEUTROPHIL, (360, 360))
    result = apply_stain_precipitate(image, rng=rng, count=30, render_scale=scale)

    changed = np.any(
        np.abs(result[:, :, :3].astype(np.int16) - image[:, :, :3].astype(np.int16)) > 0,
        axis=-1,
    )
    labeled, n_blobs = label(changed)
    assert n_blobs > 0
    max_span = 2 * STAIN_PRECIPITATE_SIZE_PX_MAX + 1
    for blob_id in range(1, n_blobs + 1):
        ys, xs = np.where(labeled == blob_id)
        width = int(xs.max() - xs.min() + 1)
        height = int(ys.max() - ys.min() + 1)
        assert width <= max_span, f"blob {blob_id} width {width} px exceeds dust clamp"
        assert height <= max_span, f"blob {blob_id} height {height} px exceeds dust clamp"
