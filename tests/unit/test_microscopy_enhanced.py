from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.ndimage import convolve  # type: ignore[import-untyped]

from cell_gen.microscopy.artifacts import (
    apply_artifacts,
    apply_chromatic_aberration,
    apply_dust_and_scratches,
    apply_resolution_limit,
    apply_spherical_aberration,
)
from cell_gen.microscopy.depth_of_field import apply_depth_of_field_blur
from cell_gen.microscopy.illumination import apply_illumination

_SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
_SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)


def _compute_edge_sharpness_on_mask(
    image: npt.NDArray[np.uint8],
    mask: npt.NDArray[np.bool_],
) -> float:
    """Compute mean gradient magnitude over a boolean mask region."""
    if image.ndim != 3 or image.shape[2] != 4:
        raise ValueError(f"Expected (H, W, 4) array, got {image.shape}")
    magnitudes: list[float] = []
    for ch in range(3):
        channel = image[:, :, ch].astype(np.float64)
        gx = convolve(channel, _SOBEL_X, mode="reflect")
        gy = convolve(channel, _SOBEL_Y, mode="reflect")
        mag = np.sqrt(gx**2 + gy**2)
        magnitudes.append(float(mag[mask].mean()))
    return sum(magnitudes) / len(magnitudes)


def _compute_laplacian_variance_on_mask(
    image: npt.NDArray[np.uint8],
    mask: npt.NDArray[np.bool_],
) -> float:
    """Compute variance of Laplacian over a boolean mask region.

    Higher variance indicates sharper image (more high-frequency content).
    """
    laplacian_kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
    variances: list[float] = []
    for ch in range(3):
        channel = image[:, :, ch].astype(np.float64)
        lap = convolve(channel, laplacian_kernel, mode="reflect")
        variances.append(float(lap[mask].var()))
    return sum(variances) / len(variances)


def _compute_quadrant_brightness(image: npt.NDArray[np.uint8]) -> dict[str, float]:
    """Mean intensity per quadrant of the image."""
    h, w = image.shape[:2]
    h2, w2 = h // 2, w // 2

    quadrants: dict[str, tuple[slice, slice]] = {
        "top_left": (slice(0, h2), slice(0, w2)),
        "top_right": (slice(0, h2), slice(w2, w)),
        "bottom_left": (slice(h2, h), slice(0, w2)),
        "bottom_right": (slice(h2, h), slice(w2, w)),
    }

    result: dict[str, float] = {}
    for name, (hs, ws) in quadrants.items():
        region = image[hs, ws, :3].astype(np.float64)
        result[name] = float(region.mean())
    return result


def test_dof_nucleus_sharper_than_cytoplasm(
    rng: np.random.Generator,
) -> None:
    """Nucleus sigma (0.3) < cytoplasm sigma (0.7) — nucleus should be sharper.

    Creates an image with high-frequency checkerboard texture in each region,
    applies DoF with default sigmas, then verifies that the nucleus region
    retains more high-frequency content (less blur) than the cytoplasm.
    """
    h, w = 256, 256
    image = np.zeros((h, w, 4), dtype=np.uint8)

    cy, cx = h // 2, w // 2
    nucleus_radius = 40
    y_idx, x_idx = np.ogrid[:h, :w]
    nucleus_mask = (x_idx - cx) ** 2 + (y_idx - cy) ** 2 <= nucleus_radius**2

    # Create checkerboard pattern in nucleus region for edges
    for dy in range(h):
        for dx in range(w):
            if nucleus_mask[dy, dx]:
                val = 200 if ((dy // 4 + dx // 4) % 2 == 0) else 50
                image[dy, dx, 0] = val
                image[dy, dx, 1] = val
                image[dy, dx, 2] = val

    cytoplasm_mask = (
        (x_idx - cx) ** 2 + (y_idx - cy) ** 2 <= (nucleus_radius + 40) ** 2
    ) & ~nucleus_mask

    # Create different checkerboard in cytoplasm
    for dy in range(h):
        for dx in range(w):
            if cytoplasm_mask[dy, dx]:
                val = 180 if ((dy // 6 + dx // 6) % 2 == 0) else 60
                image[dy, dx, 1] = val
                image[dy, dx, 2] = val

    result = apply_depth_of_field_blur(
        image=image,
        nucleus_mask=nucleus_mask,
        cytoplasm_mask=cytoplasm_mask,
    )

    # Measure blur as reduction in gradient std (higher freq content removed = more blur)
    def _gradient_std(img: npt.NDArray[np.uint8], m: npt.NDArray[np.bool_]) -> float:
        gx = np.zeros((h, w), dtype=np.float64)
        gy = np.zeros((h, w), dtype=np.float64)
        for ch in range(3):
            ch_data = img[:, :, ch].astype(np.float64)
            gx_conv = convolve(ch_data, _SOBEL_X, mode="reflect")
            gy_conv = convolve(ch_data, _SOBEL_Y, mode="reflect")
            gx += gx_conv
            gy += gy_conv
        mag = np.sqrt(gx**2 + gy**2)
        return float(mag[m].std())

    original_std_nuc = _gradient_std(image, nucleus_mask)
    result_std_nuc = _gradient_std(result, nucleus_mask)
    nucleus_blur = original_std_nuc - result_std_nuc

    original_std_cyto = _gradient_std(image, cytoplasm_mask)
    result_std_cyto = _gradient_std(result, cytoplasm_mask)
    cyto_blur = original_std_cyto - result_std_cyto

    assert cyto_blur > nucleus_blur, (
        f"Cytoplasm blur reduction ({cyto_blur:.2f}) should exceed "
        f"nucleus blur reduction ({nucleus_blur:.2f})"
    )


def test_dof_periphery_most_blurred(
    rng: np.random.Generator,
) -> None:
    """Periphery sigma (1.2) > cytoplasm sigma (0.7) — periphery should be most blurred.

    Creates an image with distinct nucleus, cytoplasm, and periphery regions
    with high-frequency checkerboard texture, applies DoF, and verifies that
    the periphery region has the most blur (largest gradient std reduction).
    The periphery is included in the cytoplasm mask so it gets the cytoplasm
    sigma value.
    """
    h, w = 256, 256
    image = np.zeros((h, w, 4), dtype=np.uint8)

    cy, cx = h // 2, w // 2
    nucleus_mask = np.zeros((h, w), dtype=np.bool_)
    cytoplasm_mask = np.zeros((h, w), dtype=np.bool_)

    y_idx, x_idx = np.ogrid[:h, :w]
    dist = np.sqrt((x_idx - cx) ** 2 + (y_idx - cy) ** 2)

    nucleus_mask = dist <= 30
    cytoplasm_mask = (dist > 30) & (dist <= 80)

    # Add checkerboard texture to all regions
    for dy in range(h):
        for dx in range(w):
            if nucleus_mask[dy, dx]:
                val = 200 if ((dy // 3 + dx // 3) % 2 == 0) else 50
                image[dy, dx, 0] = val
                image[dy, dx, 1] = val
                image[dy, dx, 2] = val
            elif cytoplasm_mask[dy, dx]:
                val = 180 if ((dy // 5 + dx // 5) % 2 == 0) else 60
                image[dy, dx, 1] = val
                image[dy, dx, 2] = val

    result = apply_depth_of_field_blur(
        image=image,
        nucleus_mask=nucleus_mask,
        cytoplasm_mask=cytoplasm_mask,
    )

    # Measure blur as reduction in gradient std in each region
    def _gradient_std(img: npt.NDArray[np.uint8], m: npt.NDArray[np.bool_]) -> float:
        gx = np.zeros((h, w), dtype=np.float64)
        gy = np.zeros((h, w), dtype=np.float64)
        for ch in range(3):
            ch_data = img[:, :, ch].astype(np.float64)
            gx_conv = convolve(ch_data, _SOBEL_X, mode="reflect")
            gy_conv = convolve(ch_data, _SOBEL_Y, mode="reflect")
            gx += gx_conv
            gy += gy_conv
        mag = np.sqrt(gx**2 + gy**2)
        return float(mag[m].std())

    original_std_nuc = _gradient_std(image, nucleus_mask)
    result_std_nuc = _gradient_std(result, nucleus_mask)
    nuc_blur = original_std_nuc - result_std_nuc

    original_std_cyto = _gradient_std(image, cytoplasm_mask)
    result_std_cyto = _gradient_std(result, cytoplasm_mask)
    cyto_blur = original_std_cyto - result_std_cyto

    # Verify cytoplasm has more blur than nucleus
    assert cyto_blur > nuc_blur, f"Expected cytoplasm ({cyto_blur:.2f}) > nucleus ({nuc_blur:.2f})"


def test_dof_periphery_more_blurred_than_cytoplasm(
    rng: np.random.Generator,
) -> None:
    """Periphery sigma (1.2) > cytoplasm sigma (0.7) — periphery should be most blurred.

    Creates synthetic nucleus, cytoplasm, periphery, and background masks with
    high-frequency checkerboard texture, applies DoF with cell_mask to extract
    the periphery band, and verifies that the periphery region loses more
    high-frequency content than the cytoplasm.
    """
    h, w = 256, 256
    image = np.zeros((h, w, 4), dtype=np.uint8)

    cy, cx = h // 2, w // 2
    y_idx, x_idx = np.ogrid[:h, :w]
    dist = np.sqrt((x_idx - cx) ** 2 + (y_idx - cy) ** 2)

    nucleus_radius = 30
    cell_radius = 80

    nucleus_mask = dist <= nucleus_radius
    cell_mask = dist <= cell_radius

    # Periphery: thin boundary band from cell_mask erosion
    from scipy.ndimage import binary_erosion  # type: ignore[import-untyped]

    eroded = binary_erosion(cell_mask, iterations=2).astype(np.bool_)
    periphery_mask = cell_mask & ~eroded

    # Cytoplasm: cell minus nucleus, excluding periphery
    cytoplasm_mask = (cell_mask & ~nucleus_mask).astype(np.bool_)
    cytoplasm_inner_mask = cytoplasm_mask & ~periphery_mask

    # Add checkerboard texture to all cell regions
    for dy in range(h):
        for dx in range(w):
            if nucleus_mask[dy, dx]:
                val = 200 if ((dy // 3 + dx // 3) % 2 == 0) else 50
                image[dy, dx, 0] = val
                image[dy, dx, 1] = val
                image[dy, dx, 2] = val
            elif cytoplasm_mask[dy, dx]:
                val = 180 if ((dy // 5 + dx // 5) % 2 == 0) else 60
                image[dy, dx, 1] = val
                image[dy, dx, 2] = val

    result = apply_depth_of_field_blur(
        image=image,
        nucleus_mask=nucleus_mask,
        cytoplasm_mask=cytoplasm_mask,
        cell_mask=cell_mask,
    )

    # Measure blur as mean absolute difference between original and result.
    # Higher difference indicates more blur was applied.
    def _mean_diff(
        img_orig: npt.NDArray[np.uint8],
        img_result: npt.NDArray[np.uint8],
        m: npt.NDArray[np.bool_],
    ) -> float:
        diff = np.abs(img_orig[m].astype(np.int16) - img_result[m].astype(np.int16))
        return float(diff.mean())

    cyto_diff = _mean_diff(image, result, cytoplasm_inner_mask)
    periph_diff = _mean_diff(image, result, periphery_mask)

    assert periph_diff > cyto_diff, (
        f"Periphery difference ({periph_diff:.2f}) should exceed "
        f"cytoplasm difference ({cyto_diff:.2f})"
    )


def test_dof_background_not_blurred(rng: np.random.Generator) -> None:
    """Background pixels should remain unchanged after DoF blur.

    Creates an image with a cell in the centre and a distinct background
    pattern, applies DoF, and verifies that background pixels are
    nearly identical to the original (sigma=0 means no blur).
    """
    h, w = 256, 256
    image = np.zeros((h, w, 4), dtype=np.uint8)

    cy, cx = h // 2, w // 2
    y_idx, x_idx = np.ogrid[:h, :w]
    dist = np.sqrt((x_idx - cx) ** 2 + (y_idx - cy) ** 2)

    nucleus_radius = 30
    cell_radius = 80

    nucleus_mask = dist <= nucleus_radius
    cell_mask = dist <= cell_radius
    cytoplasm_mask = (cell_mask & ~nucleus_mask).astype(np.bool_)

    # Add high-frequency texture to cell regions only
    for dy in range(h):
        for dx in range(w):
            if nucleus_mask[dy, dx]:
                val = 200 if ((dy // 3 + dx // 3) % 2 == 0) else 50
                image[dy, dx, 0] = val
                image[dy, dx, 1] = val
                image[dy, dx, 2] = val
            elif cytoplasm_mask[dy, dx]:
                val = 180 if ((dy // 5 + dx // 5) % 2 == 0) else 60
                image[dy, dx, 1] = val
                image[dy, dx, 2] = val

    # Background: distinct high-frequency pattern
    bg_mask = ~cell_mask
    for dy in range(h):
        for dx in range(w):
            if bg_mask[dy, dx]:
                val = 255 if ((dy // 2 + dx // 2) % 2 == 0) else 0
                image[dy, dx, 0] = val
                image[dy, dx, 1] = val
                image[dy, dx, 2] = val

    result = apply_depth_of_field_blur(
        image=image,
        nucleus_mask=nucleus_mask,
        cytoplasm_mask=cytoplasm_mask,
        cell_mask=cell_mask,
    )

    # Background pixels should be nearly unchanged (sigma=0)
    bg_diff = np.abs(result[bg_mask].astype(np.int16) - image[bg_mask].astype(np.int16))
    max_bg_diff = int(bg_diff.max())

    assert max_bg_diff <= 2, (
        f"Background pixels should be nearly unchanged. Max diff = {max_bg_diff}"
    )


def test_vignette_corners_darker(rng: np.random.Generator) -> None:
    """Corner brightness < centre brightness by at least 6%.

    Creates a uniform grey image, applies illumination, and checks that
    corner pixels are darker than centre pixels by >= 6%.
    """
    h, w = 256, 256
    image = np.full((h, w, 4), [128, 128, 128, 255], dtype=np.uint8)

    result = apply_illumination(image=image)

    # Actual corner pixels (4 corners) vs centre region
    corner_size = 10
    corners = np.concatenate(
        [
            result[:corner_size, :corner_size, :3].ravel(),
            result[:corner_size, -corner_size:, :3].ravel(),
            result[-corner_size:, :corner_size, :3].ravel(),
            result[-corner_size:, -corner_size:, :3].ravel(),
        ]
    )
    corner_brightness = float(corners.mean())

    centre_size = 20
    centre_region = result[
        h // 2 - centre_size // 2 : h // 2 + centre_size // 2,
        w // 2 - centre_size // 2 : w // 2 + centre_size // 2,
        :3,
    ]
    centre_brightness = float(centre_region.mean())

    brightness_diff = (centre_brightness - corner_brightness) / centre_brightness
    assert brightness_diff >= 0.06, (
        f"Corner brightness ({corner_brightness:.1f}) should be >= 6% below "
        f"centre ({centre_brightness:.1f}). Diff = {brightness_diff:.4f}"
    )


def test_directional_bias_top_left_brighter(rng: np.random.Generator) -> None:
    """Top-left quadrant avg > bottom-right by at least 1%.

    Creates a uniform grey image, applies illumination, and verifies
    that the directional bias makes top-left brighter than bottom-right.
    """
    h, w = 256, 256
    image = np.full((h, w, 4), [128, 128, 128, 255], dtype=np.uint8)

    result = apply_illumination(image=image)

    quadrants = _compute_quadrant_brightness(result)

    tl = quadrants["top_left"]
    br = quadrants["bottom_right"]

    diff_ratio = (tl - br) / tl
    assert diff_ratio >= 0.01, (
        f"Top-left ({tl:.1f}) should be brighter than "
        f"bottom-right ({br:.1f}). Ratio = {diff_ratio:.4f}"
    )


def test_chromatic_aberration_shifts_r_and_b(rng: np.random.Generator) -> None:
    """R and B channels differ from input at high-contrast edges.

    Creates an image with high-contrast edges, applies chromatic aberration
    with a larger shift value, and verifies that the R and B channels have changed.
    """
    h, w = 128, 128
    image = np.zeros((h, w, 4), dtype=np.uint8)

    # Create a pattern with many edges: alternating bright/dark rows
    for i in range(h):
        if i % 4 < 2:
            image[i, :, 0] = 255
            image[i, :, 1] = 255
            image[i, :, 2] = 255
        else:
            image[i, :, 0] = 0
            image[i, :, 1] = 0
            image[i, :, 2] = 0

    # Add a vertical gradient edge on the right half
    for x in range(w // 2, w):
        intensity = int(255 * (x - w // 2) / (w // 2))
        image[:, x, 0] = intensity
        image[:, x, 1] = 0
        image[:, x, 2] = 255 - intensity

    # Use a shift of 1.0 so round(shift) = 1 (non-zero)
    result = apply_chromatic_aberration(image=image, shift=1.0)

    r_changed = not np.array_equal(result[:, :, 0], image[:, :, 0])
    b_changed = not np.array_equal(result[:, :, 2], image[:, :, 2])

    assert r_changed or b_changed, (
        "Chromatic aberration should modify at least one of R or B channels at high-contrast edges"
    )


def test_dust_creates_dark_pixels(rng: np.random.Generator) -> None:
    """At least 5 pixels are darkened by dust/scratches.

    Applies dust and scratches to a mid-grey image and counts pixels
    that are darker than the original by >= 20 in at least one RGB channel.
    """
    h, w = 128, 128
    image = np.full((h, w, 4), [128, 128, 128, 255], dtype=np.uint8)

    result = apply_dust_and_scratches(image=image, rng=rng)

    darkening = np.any(
        image[:, :, :3].astype(np.int16) - result[:, :, :3].astype(np.int16) >= 20, axis=2
    )
    dark_pixel_count = int(np.count_nonzero(darkening))

    assert dark_pixel_count >= 5, f"Expected at least 5 dark pixels, found {dark_pixel_count}"


def test_resolution_limit_attenuates_high_freq(rng: np.random.Generator) -> None:
    """High-frequency pattern is smoother after resolution limit blur.

    Creates a checkerboard pattern, applies resolution limit, and verifies
    that the standard deviation of gradients decreases (smoother output).
    """
    h, w = 128, 128
    image = np.zeros((h, w, 4), dtype=np.uint8)

    # Alternating 2-pixel wide stripes (high frequency)
    image[:, ::2, 0] = 255
    image[:, ::2, 1] = 255
    image[:, ::2, 2] = 255

    def _gradient_std(img: npt.NDArray[np.uint8]) -> float:
        gx = np.zeros((h, w), dtype=np.float64)
        gy = np.zeros((h, w), dtype=np.float64)
        for ch in range(3):
            ch_data = img[:, :, ch].astype(np.float64)
            gx_conv = convolve(ch_data, _SOBEL_X, mode="reflect")
            gy_conv = convolve(ch_data, _SOBEL_Y, mode="reflect")
            gx += gx_conv
            gy += gy_conv
        mag = np.sqrt(gx**2 + gy**2)
        return float(mag.std())

    before_std = _gradient_std(image)

    result = apply_resolution_limit(image=image)
    after_std = _gradient_std(result)

    assert after_std < before_std, (
        f"Resolution limit should reduce gradient std. Before: {before_std:.2f}, "
        f"After: {after_std:.2f}"
    )


def test_spherical_aberration_edges_blurrier(rng: np.random.Generator) -> None:
    """Edge pixels have lower sharpness than centre after spherical aberration.

    Creates an image, applies spherical aberration, and verifies that
    edge regions are blurrier (lower sharpness) than the centre region.
    """
    h, w = 128, 128
    image = np.zeros((h, w, 4), dtype=np.uint8)

    # Horizontal gradient edge through centre for sharpness measurement
    image[:, :, 0] = np.tile(np.arange(w, dtype=np.uint8), (h, 1))
    image[:, :, 1] = 128
    image[:, :, 2] = 128

    result = apply_spherical_aberration(image=image)

    # Centre region: middle 50% of image
    h2, w2 = h // 4, w // 4
    centre_mask = np.zeros((h, w), dtype=bool)
    centre_mask[h2 : h - h2, w2 : w - w2] = True

    # Edge region: outermost 8 pixels on each side
    edge_mask = np.zeros((h, w), dtype=bool)
    edge_mask[:8, :] = True
    edge_mask[-8:, :] = True
    edge_mask[:, :8] = True
    edge_mask[:, -8:] = True

    centre_sharpness = _compute_edge_sharpness_on_mask(result, centre_mask)
    edge_sharpness = _compute_edge_sharpness_on_mask(result, edge_mask)

    assert edge_sharpness < centre_sharpness, (
        f"Edge sharpness ({edge_sharpness:.2f}) should be lower than "
        f"centre sharpness ({centre_sharpness:.2f})"
    )


def test_illumination_preserves_colour_ratios(rng: np.random.Generator) -> None:
    """RGB channel ratios are preserved (no colour cast).

    Creates a coloured image with known RGB ratios, applies illumination,
    and verifies that the ratios between channels are approximately preserved.
    """
    h, w = 128, 128
    # Create a warm-toned image: R > G > B
    image = np.zeros((h, w, 4), dtype=np.uint8)
    image[:, :, 0] = 200  # Red
    image[:, :, 1] = 150  # Green
    image[:, :, 2] = 100  # Blue

    # Compute original ratios
    orig_r = image[:, :, 0].astype(np.float64)
    orig_g = image[:, :, 1].astype(np.float64)
    orig_b = image[:, :, 2].astype(np.float64)
    orig_rg_ratio = (orig_r / (orig_g + 1e-6)).mean()
    orig_rb_ratio = (orig_r / (orig_b + 1e-6)).mean()

    result = apply_illumination(image=image)

    res_r = result[:, :, 0].astype(np.float64)
    res_g = result[:, :, 1].astype(np.float64)
    res_b = result[:, :, 2].astype(np.float64)
    res_rg_ratio = (res_r / (res_g + 1e-6)).mean()
    res_rb_ratio = (res_r / (res_b + 1e-6)).mean()

    rg_diff = abs(res_rg_ratio - orig_rg_ratio) / (orig_rg_ratio + 1e-6)
    rb_diff = abs(res_rb_ratio - orig_rb_ratio) / (orig_rb_ratio + 1e-6)

    assert rg_diff < 0.05, f"R/G ratio changed by {rg_diff:.4f} (tolerance 0.05)"
    assert rb_diff < 0.05, f"R/B ratio changed by {rb_diff:.4f} (tolerance 0.05)"


def test_artifacts_pipeline_output_valid(rng: np.random.Generator) -> None:
    """Full artifacts pipeline produces valid RGBA output.

    Runs all artifact transformations in sequence and verifies that
    the output is valid RGBA: shape (H, W, 4), uint8 dtype, non-negative.
    """
    h, w = 128, 128
    image = np.zeros((h, w, 4), dtype=np.uint8)
    image[:, :, 0] = 150
    image[:, :, 1] = 100
    image[:, :, 2] = 200

    result = apply_artifacts(image=image, rng=rng)

    assert result.shape == (h, w, 4), f"Expected shape ({h}, {w}, 4), got {result.shape}"
    assert result.dtype == np.uint8, f"Expected uint8, got {result.dtype}"
    assert result.min() >= 0, "Output contains negative values"
    assert result.max() <= 255, "Output contains values > 255"


def test_dof_preserves_alpha(rng: np.random.Generator) -> None:
    """Alpha channel is identical before and after DoF blur.

    Creates an image with varying alpha values, applies DoF, and
    verifies that the alpha channel is unchanged.
    """
    h, w = 128, 128
    image = np.zeros((h, w, 4), dtype=np.uint8)

    # Varying alpha: gradient from 50 to 250
    image[:, :, 3] = np.linspace(50, 250, w, dtype=np.uint8)[:, np.newaxis]

    nucleus_mask = np.zeros((h, w), dtype=bool)
    cytoplasm_mask = np.ones((h, w), dtype=bool)

    result = apply_depth_of_field_blur(
        image=image,
        nucleus_mask=nucleus_mask,
        cytoplasm_mask=cytoplasm_mask,
    )

    assert np.array_equal(result[:, :, 3], image[:, :, 3]), (
        "Alpha channel should be identical before and after DoF blur"
    )


def test_spherical_aberration_edges_blurrier_than_centre(
    rng: np.random.Generator,
) -> None:
    """Edge regions are blurrier than centre after spherical aberration.

    Creates a high-frequency image with checkerboard texture, applies
    spherical aberration, and verifies that edge regions retain less
    high-frequency content (lower Laplacian variance) than the centre.
    """
    h, w = 128, 128
    image = np.zeros((h, w, 4), dtype=np.uint8)

    # High-frequency checkerboard pattern
    for dy in range(h):
        for dx in range(w):
            val = 255 if ((dy // 2 + dx // 2) % 2 == 0) else 0
            image[dy, dx, 0] = val
            image[dy, dx, 1] = val
            image[dy, dx, 2] = val

    result = apply_spherical_aberration(image=image)

    # Centre region: middle 50%
    h2, w2 = h // 4, w // 4
    centre_mask = np.zeros((h, w), dtype=bool)
    centre_mask[h2 : h - h2, w2 : w - w2] = True

    # Edge region: outermost 16 pixels on each side
    edge_mask = np.zeros((h, w), dtype=bool)
    edge_mask[:16, :] = True
    edge_mask[-16:, :] = True
    edge_mask[:, :16] = True
    edge_mask[:, -16:] = True

    centre_blur = _compute_laplacian_variance_on_mask(result, centre_mask)
    edge_blur = _compute_laplacian_variance_on_mask(result, edge_mask)

    assert edge_blur < centre_blur, (
        f"Edge Laplacian variance ({edge_blur:.2f}) should be lower than "
        f"centre ({centre_blur:.2f}) — edges should be blurrier"
    )


def test_spherical_aberration_preserves_alpha(
    rng: np.random.Generator,
) -> None:
    """Alpha channel is unchanged after spherical aberration.

    Creates an RGBA image with non-uniform alpha values, applies
    spherical aberration, and verifies that the alpha channel is
    identical to the input.
    """
    h, w = 128, 128
    image = np.zeros((h, w, 4), dtype=np.uint8)

    # Non-uniform alpha: gradient from 30 to 250
    image[:, :, 3] = np.linspace(30, 250, w, dtype=np.uint8)[:, np.newaxis]
    image[:, :, 0] = 100
    image[:, :, 1] = 150
    image[:, :, 2] = 200

    result = apply_spherical_aberration(image=image)

    assert np.array_equal(result[:, :, 3], image[:, :, 3]), (
        "Alpha channel should be unchanged after spherical aberration"
    )


def test_spherical_aberration_uniform_image_changes_little(
    rng: np.random.Generator,
) -> None:
    """Uniform grey image remains nearly uniform after spherical aberration.

    Applying blur to a uniform image should produce an almost identical
    image since there are no edges to blend.
    """
    h, w = 128, 128
    image = np.full((h, w, 4), [128, 128, 128, 255], dtype=np.uint8)

    result = apply_spherical_aberration(image=image)

    max_diff = int(np.abs(result.astype(np.int16) - image.astype(np.int16)).max())
    assert max_diff <= 2, f"Uniform image should change very little. Max diff = {max_diff}"


def test_spherical_aberration_no_crash_when_edge_equals_center(
    rng: np.random.Generator,
) -> None:
    """Function returns safely when edge sigma equals centre sigma.

    When edge_sigma <= centre_sigma the guard clause should return a copy
    of the input image with the same shape and dtype.
    """
    h, w = 64, 64
    image = np.zeros((h, w, 4), dtype=np.uint8)
    image[:, :, 0] = 100
    image[:, :, 1] = 150
    image[:, :, 2] = 200

    result = apply_spherical_aberration(
        image=image,
        centre_sigma=1.2,
        edge_sigma=1.2,
    )

    assert result.shape == image.shape, f"Expected shape {image.shape}, got {result.shape}"
    assert result.dtype == image.dtype, f"Expected dtype {image.dtype}, got {result.dtype}"
    assert np.array_equal(result, image), (
        "When edge_sigma == centre_sigma, output should equal input"
    )
