#!/usr/bin/env python3
"""Demo: a single WBC surrounded by a few RBCs on a blood-smear canvas."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image
from scipy.ndimage import gaussian_filter  # type: ignore[import-untyped]
from scipy.ndimage import rotate as scipy_rotate
from skimage import draw  # type: ignore[reportUnknownVariableType]

from cell_gen.color.palette import BACKGROUND, RBC_BODY, RBC_CENTRAL_PALLOR, RBC_RIM
from cell_gen.composition.single_cell import generate_single_cell
from cell_gen.config import (
    CENTRE_BRIGHTNESS_VAR,
    CHROMATIC_ABERRATION_SHIFT,
    CHROMATIC_ABERRATION_SIGMA,
    DIRECTIONAL_BIAS_STRENGTH,
    DOF_SIGMA_CYTOPLASM,
    DOF_SIGMA_NUCLEUS,
    DOF_SIGMA_PERIPHERY,
    DUST_SCRATCH_COUNT_MAX,
    DUST_SCRATCH_COUNT_MIN,
    DUST_SCRATCH_OPACITY_MAX,
    DUST_SCRATCH_OPACITY_MIN,
    DUST_SCRATCH_SIZE_MAX_PX,
    DUST_SCRATCH_SIZE_MIN_PX,
    RESOLUTION_LIMIT_SIGMA,
    SPHERICAL_ABERRATION_EDGE_FACTOR,
    VIGNETTE_STRENGTH,
)
from cell_gen.shapes.parametric import generate_rbc_boundary
from cell_gen.types import UInt8Array, WBCType

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "rbc-wbc-pair"

# Canvas size
CANVAS_H, CANVAS_W = 1024, 1024

# RBC count per image
RBC_COUNT = 12


def _alpha_over_region(
    src: npt.NDArray[np.float64],
    dst: npt.NDArray[np.float64],
    image: UInt8Array,
    y_off: int,
    y_end: int,
    x_off: int,
    x_end: int,
) -> None:
    """Alpha-over compositing into a region of the image."""
    dh, dw = dst.shape[:2]
    sh, sw = src.shape[:2]
    if sh != dh or sw != dw:
        src = src[:dh, :dw]

    src_rgb = src[:, :, :3]
    src_a = src[:, :, 3] / 255.0
    dst_rgb = dst[:, :, :3]
    dst_a = dst[:, :, 3] / 255.0

    src_a_3 = src_a[:, :, np.newaxis]
    result_a = src_a + dst_a * (1.0 - src_a)
    result_rgb = src_rgb + dst_rgb * (1.0 - src_a_3)

    safe_a = np.where(result_a > 0, result_a, 1.0)
    result_rgb = result_rgb / safe_a[:, :, np.newaxis]

    image[y_off:y_end, x_off:x_end, :3] = np.clip(np.round(result_rgb), 0, 255).astype(np.uint8)
    image[y_off:y_end, x_off:x_end, 3] = np.clip(np.round(result_a * 255), 0, 255).astype(np.uint8)


def _resize_cell_no_padding(cell: UInt8Array, target_diameter_px: int) -> UInt8Array:
    """Resize a WBC cell image to its target diameter with no extra padding.

    Used for demo compositing where we want the WBC at a display-appropriate
    size rather than strict biological pixel diameter.
    """
    h, w = cell.shape[:2]

    alpha = cell[:, :, 3].astype(np.bool_)
    rows = np.any(alpha, axis=1)
    cols = np.any(alpha, axis=0)
    y_min, y_max = np.argmax(rows), h - np.argmax(rows[::-1])
    x_min, x_max = np.argmax(cols), w - np.argmax(cols[::-1])

    cell_crop = cell[y_min:y_max, x_min:x_max]

    new_size = max(target_diameter_px, 4)
    from skimage import transform

    resized = transform.resize(  # type: ignore[assignment]
        cell_crop.astype(np.float64) / 255.0,
        (new_size, new_size, 4),
        order=1,
        mode="constant",
        cval=0,
        anti_aliasing=True,
    )
    resized = np.clip(np.round(resized * 255), 0, 255).astype(np.uint8)  # type: ignore[assignment]

    return resized


def _rotate_image(image: npt.NDArray[np.uint8], angle: float) -> npt.NDArray[np.uint8]:
    """Rotate an RGBA image by a given angle in radians."""
    angle_deg = np.degrees(angle)
    rgb = image[:, :, :3].astype(np.float64)
    alpha = image[:, :, 3:4].astype(np.float64)

    rgb_rotated = scipy_rotate(rgb, angle_deg, reshape=False, order=1, mode="constant", cval=0)
    alpha_rotated = scipy_rotate(alpha, angle_deg, reshape=False, order=0, mode="constant", cval=0)

    result = np.zeros_like(image)
    result[:, :, :3] = np.clip(np.round(rgb_rotated), 0, 255).astype(np.uint8)
    result[:, :, 3] = np.clip(np.round(alpha_rotated).squeeze(axis=2), 0, 255).astype(np.uint8)
    return result


def _place_rbc(
    image: UInt8Array,
    cx: float,
    cy: float,
    diameter: float,
    angle: float,
    rng: np.random.Generator,
) -> None:
    """Place a single RBC on the canvas."""
    boundary = generate_rbc_boundary(diameter, rng)

    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    rotated = np.empty_like(boundary)
    rotated[:, 0] = boundary[:, 0] * cos_a - boundary[:, 1] * sin_a
    rotated[:, 1] = boundary[:, 0] * sin_a + boundary[:, 1] * cos_a
    rotated[:, 0] += cx
    rotated[:, 1] += cy

    x_min = max(0, int(rotated[:, 0].min()))
    x_max = min(CANVAS_W, int(rotated[:, 0].max()) + 1)
    y_min = max(0, int(rotated[:, 1].min()))
    y_max = min(CANVAS_H, int(rotated[:, 1].max()) + 1)

    bw = x_max - x_min
    bh = y_max - y_min
    if bw <= 0 or bh <= 0:
        return

    small = np.zeros((bh, bw, 4), dtype=np.uint8)
    shifted = rotated.copy()
    shifted[:, 0] -= x_min
    shifted[:, 1] -= y_min

    rr, cc = draw.polygon(shifted[:, 1], shifted[:, 0], shape=(bh, bw))  # type: ignore[reportUnknownMemberType]
    small[rr, cc, :3] = RBC_BODY
    small[rr, cc, 3] = 255

    pallor_radius = max(1, int(rotated[:, 0].std() * 0.35 * 2))
    prr, pcc = draw.disk((int(bh / 2), int(bw / 2)), pallor_radius, shape=(bh, bw))  # type: ignore[reportUnknownMemberType]
    small[prr, pcc, :3] = RBC_CENTRAL_PALLOR
    small[prr, pcc, 3] = 255

    outer_r = int(rotated[:, 0].std() * 1.0) + 1
    inner_r = max(1, int(rotated[:, 0].std() * 0.85))
    if inner_r > 0:
        orr, occ = draw.disk((int(bh / 2), int(bw / 2)), outer_r, shape=(bh, bw))  # type: ignore[reportUnknownMemberType]
        irl, icl = draw.disk((int(bh / 2), int(bw / 2)), inner_r, shape=(bh, bw))  # type: ignore[reportUnknownMemberType]
        rim_mask = np.zeros((bh, bw), dtype=np.bool_)
        rim_mask[orr, occ] = True
        rim_mask[irl, icl] = False
        small[rim_mask, :3] = RBC_RIM
        small[rim_mask, 3] = 255

    _alpha_over_region(
        src=small.astype(np.float64),
        dst=image[y_min:y_max, x_min:x_max].astype(np.float64),
        image=image,
        y_off=y_min,
        y_end=y_max,
        x_off=x_min,
        x_end=x_max,
    )


def _apply_stain_noise(image: UInt8Array, rng: np.random.Generator) -> UInt8Array:
    """Apply Gaussian colour noise to simulate stain variation."""
    noise = rng.normal(0, 5.0, image.shape[:2]).astype(np.float64)
    result = image.astype(np.float64)
    for ch in range(3):
        result[:, :, ch] = np.clip(result[:, :, ch] + noise, 0, 255)
    result[:, :, 3] = image[:, :, 3]
    return result.astype(np.uint8)


def _apply_uneven_staining(image: UInt8Array, rng: np.random.Generator) -> UInt8Array:
    """Apply a gentle stain gradient across the image."""
    h, w = image.shape[:2]
    y_idx = np.arange(h, dtype=np.float64)[:, np.newaxis]
    x_idx = np.arange(w, dtype=np.float64)[np.newaxis, :]
    gradient = 1.0 + 0.05 * (y_idx / h - 0.5) + 0.05 * (x_idx / w - 0.5)
    result = image.astype(np.float64)
    result[:, :, :3] *= gradient[:, :, np.newaxis]
    result[:, :, :3] = np.clip(result[:, :, :3], 0, 255)
    result[:, :, 3] = image[:, :, 3]
    return result.astype(np.uint8)


def _apply_dof_blur(
    image: UInt8Array,
    cell_mask: npt.NDArray[np.bool_],
    nucleus_mask: npt.NDArray[np.bool_],
) -> UInt8Array:
    """Apply depth-of-field blur: nucleus sharpest, cytoplasm moderate, periphery soft."""
    h, w = image.shape[:2]
    cytoplasm_mask = cell_mask & ~nucleus_mask

    sigma_map: npt.NDArray[np.float64] = np.full((h, w), 0.0, dtype=np.float64)
    sigma_map[cytoplasm_mask] = DOF_SIGMA_CYTOPLASM
    sigma_map[nucleus_mask] = DOF_SIGMA_NUCLEUS

    max_sigma = max(DOF_SIGMA_NUCLEUS, DOF_SIGMA_CYTOPLASM, DOF_SIGMA_PERIPHERY)
    blend = np.clip(sigma_map / max(max_sigma, 1e-6), 0.0, 1.0)

    blurred = np.empty_like(image)
    for ch in range(3):
        blurred[:, :, ch] = gaussian_filter(
            image[:, :, ch].astype(np.float64), sigma=max_sigma
        ).astype(np.uint8)
    blurred[:, :, 3] = image[:, :, 3]

    blend_3 = blend[:, :, np.newaxis]
    result = (
        (1.0 - blend_3) * image.astype(np.float64) + blend_3 * blurred.astype(np.float64)
    ).astype(np.uint8)
    result[:, :, 3] = image[:, :, 3]
    return result


def _apply_illumination(image: UInt8Array) -> UInt8Array:
    """Apply vignette + directional bias + centre brightness gradient."""
    h, w = image.shape[:2]
    result = image.astype(np.float64)

    cx = w / 2.0
    cy = h / 2.0

    y_idx = np.arange(h, dtype=np.float64)[:, np.newaxis]
    x_idx = np.arange(w, dtype=np.float64)[np.newaxis, :]

    dist = np.sqrt((x_idx - cx) ** 2 + (y_idx - cy) ** 2)
    max_dist = np.sqrt(cx**2 + cy**2)
    normalized_dist = dist / max(max_dist, 1.0)

    vignette = 1.0 - VIGNETTE_STRENGTH * normalized_dist**2
    nx = x_idx / w
    ny = y_idx / h
    directional = 1.0 + DIRECTIONAL_BIAS_STRENGTH * (1.0 - nx - ny) / 2.0
    centre_grad = 1.0 + CENTRE_BRIGHTNESS_VAR * (1.0 - normalized_dist)

    combined = vignette * directional * centre_grad

    combined_3 = combined[:, :, np.newaxis]
    result[:, :, :3] = result[:, :, :3] * combined_3
    result[:, :, :3] = np.clip(result[:, :, :3], 0, 255)
    result[:, :, 3] = image[:, :, 3]
    return result.astype(np.uint8)


def _apply_resolution_limit(image: UInt8Array) -> UInt8Array:
    """Apply mild Gaussian blur for optical resolution limit."""
    result = np.empty_like(image)
    for ch in range(3):
        result[:, :, ch] = gaussian_filter(
            image[:, :, ch].astype(np.float64), sigma=RESOLUTION_LIMIT_SIGMA
        ).astype(np.uint8)
    result[:, :, 3] = image[:, :, 3]
    return result


def _apply_chromatic_aberration(image: UInt8Array) -> UInt8Array:
    """Apply chromatic aberration at high-contrast edges."""
    luminance = (
        0.299 * image[:, :, 0].astype(np.float64)
        + 0.587 * image[:, :, 1].astype(np.float64)
        + 0.114 * image[:, :, 2].astype(np.float64)
    )

    from scipy.ndimage import convolve

    smoothed = gaussian_filter(luminance, sigma=CHROMATIC_ABERRATION_SIGMA)
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
    gx = convolve(smoothed, sobel_x, mode="reflect")
    gy = convolve(smoothed, sobel_y, mode="reflect")
    edge_mag = np.sqrt(gx**2 + gy**2)

    threshold = edge_mag.max() * 0.3
    edge_mask = edge_mag > threshold

    r = image[:, :, 0].astype(np.float64)
    b = image[:, :, 2].astype(np.float64)

    r_shifted = np.roll(r, round(CHROMATIC_ABERRATION_SHIFT), axis=1)
    b_shifted = np.roll(b, -round(CHROMATIC_ABERRATION_SHIFT), axis=1)

    result = image.copy()
    result[:, :, 0] = np.where(edge_mask, r_shifted, r).astype(np.uint8)
    result[:, :, 2] = np.where(edge_mask, b_shifted, b).astype(np.uint8)
    return result


def _apply_spherical_aberration(image: UInt8Array) -> UInt8Array:
    """Apply spherical aberration: increasing blur toward image edges."""
    h, w = image.shape[:2]
    cx, cy = w / 2, h / 2

    y_idx = np.arange(h, dtype=np.float64)[:, np.newaxis]
    x_idx = np.arange(w, dtype=np.float64)[np.newaxis, :]
    dist = np.sqrt((x_idx - cx) ** 2 + (y_idx - cy) ** 2)
    max_dist = np.sqrt(cx**2 + cy**2)
    normalised_dist = dist / max(max_dist, 1.0)

    sigma_map = 0.3 * (1.0 + normalised_dist * SPHERICAL_ABERRATION_EDGE_FACTOR)
    max_sigma = sigma_map.max()
    blend = np.clip(sigma_map / max(max_sigma, 1e-6), 0.0, 1.0)

    blurred = np.empty_like(image)
    for ch in range(3):
        blurred[:, :, ch] = gaussian_filter(
            image[:, :, ch].astype(np.float64), sigma=float(max_sigma)
        ).astype(np.uint8)
    blurred[:, :, 3] = image[:, :, 3]

    blend_3 = blend[:, :, np.newaxis]
    result = (
        (1.0 - blend_3) * image.astype(np.float64) + blend_3 * blurred.astype(np.float64)
    ).astype(np.uint8)
    result[:, :, 3] = image[:, :, 3]
    return result


def _apply_dust_and_scratches(image: UInt8Array, rng: np.random.Generator) -> UInt8Array:
    """Add random dark pixels or short lines to simulate dust/scratches."""
    h, w = image.shape[:2]
    count = int(rng.integers(DUST_SCRATCH_COUNT_MIN, DUST_SCRATCH_COUNT_MAX + 1))
    result = image.copy()

    for _ in range(count):
        px = int(rng.integers(0, w))
        py = int(rng.integers(0, h))
        size = int(rng.integers(DUST_SCRATCH_SIZE_MIN_PX, DUST_SCRATCH_SIZE_MAX_PX + 1))
        opacity = float(rng.uniform(DUST_SCRATCH_OPACITY_MIN, DUST_SCRATCH_OPACITY_MAX))

        is_line = rng.random() > 0.5
        if is_line:
            angle = float(rng.integers(0, 4)) * np.pi / 2
            for d in range(size * 2):
                dx = int(d * np.cos(angle))
                dy = int(d * np.sin(angle))
                qx, qy = px + dx, py + dy
                if 0 <= qx < w and 0 <= qy < h:
                    result[qy, qx, 0] = max(0, int(result[qy, qx, 0] * (1 - opacity)))
                    result[qy, qx, 1] = max(0, int(result[qy, qx, 1] * (1 - opacity)))
                    result[qy, qx, 2] = max(0, int(result[qy, qx, 2] * (1 - opacity)))
        else:
            for dy in range(-size, size + 1):
                for dx in range(-size, size + 1):
                    if dx**2 + dy**2 <= size**2:
                        qx, qy = px + dx, py + dy
                        if 0 <= qx < w and 0 <= qy < h:
                            result[qy, qx, 0] = max(0, int(result[qy, qx, 0] * (1 - opacity)))
                            result[qy, qx, 1] = max(0, int(result[qy, qx, 1] * (1 - opacity)))
                            result[qy, qx, 2] = max(0, int(result[qy, qx, 2] * (1 - opacity)))

    return result


def _apply_microscopy(
    image: UInt8Array,
    cell_mask: npt.NDArray[np.bool_],
    nucleus_mask: npt.NDArray[np.bool_],
    rng: np.random.Generator,
) -> UInt8Array:
    """Apply full microscopy post-processing pipeline."""
    result = _apply_stain_noise(image, rng)
    result = _apply_uneven_staining(result, rng)
    result = _apply_dof_blur(result, cell_mask, nucleus_mask)
    result = _apply_illumination(result)
    result = _apply_resolution_limit(result)
    result = _apply_chromatic_aberration(result)
    result = _apply_spherical_aberration(result)
    result = _apply_dust_and_scratches(result, rng)
    return result


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed=123)

    for wbc_type in WBCType:
        print(f"Generating {wbc_type.value} + RBCs...", file=sys.stderr)

        # Start with BACKGROUND canvas
        image = np.full((CANVAS_H, CANVAS_W, 4), (*BACKGROUND, 255), dtype=np.uint8)

        # Generate WBC at 512x512, then resize to display-appropriate size
        # (~200 px so it's prominent while keeping correct RBC proportion)
        wbc = generate_single_cell(wbc_type, image_size=(512, 512), rng=rng, apply_microscopy=False)
        display_wbc_diameter = 200
        wbc = _resize_cell_no_padding(wbc, display_wbc_diameter)
        wbc = _rotate_image(wbc, rng.uniform(0, 2 * np.pi))

        # Place WBC in centre
        wbc_h, wbc_w = wbc.shape[:2]
        wbc_x = (CANVAS_W - wbc_w) // 2
        wbc_y = (CANVAS_H - wbc_h) // 2
        _alpha_over_region(
            src=wbc.astype(np.float64),
            dst=image[wbc_y : wbc_y + wbc_h, wbc_x : wbc_x + wbc_w].astype(np.float64),
            image=image,
            y_off=wbc_y,
            y_end=wbc_y + wbc_h,
            x_off=wbc_x,
            x_end=wbc_x + wbc_w,
        )

        # Build WBC cell mask for DoF
        wbc_cell_mask = wbc[:, :, 3].astype(np.bool_)
        wbc_cell_mask_padded = np.zeros((CANVAS_H, CANVAS_W), dtype=np.bool_)
        wbc_cell_mask_padded[wbc_y : wbc_y + wbc_h, wbc_x : wbc_x + wbc_w] = wbc_cell_mask

        # Approximate nucleus as darker pixels within the WBC region
        wbc_rgb = wbc[:, :, :3].astype(np.float64)
        wbc_gray = wbc_rgb.mean(axis=2)
        wbc_nucleus_mask = (wbc_gray < 150) & wbc_cell_mask
        wbc_nucleus_mask_padded = np.zeros((CANVAS_H, CANVAS_W), dtype=np.bool_)
        wbc_nucleus_mask_padded[wbc_y : wbc_y + wbc_h, wbc_x : wbc_x + wbc_w] = wbc_nucleus_mask

        # Place RBCs around the WBC — scaled proportionally to the display WBC size
        # Neutrophil is 12.5 um, RBC is 7 um → RBC = 200 * 7/12.5 = 112 px
        rbc_display_diameter = display_wbc_diameter * 7.0 / 12.5
        for _ in range(RBC_COUNT):
            angle = float(rng.uniform(0, 2 * np.pi))
            dist = float(rng.uniform(200, 400))
            cx = CANVAS_W / 2.0 + dist * np.cos(angle)
            cy = CANVAS_H / 2.0 + dist * np.sin(angle)
            cx = max(rbc_display_diameter, min(CANVAS_W - rbc_display_diameter, cx))
            cy = max(rbc_display_diameter, min(CANVAS_H - rbc_display_diameter, cy))
            _place_rbc(image, cx, cy, rbc_display_diameter, rng.uniform(0, 2 * np.pi), rng)

        # Build full composite masks
        full_cell_mask = wbc_cell_mask_padded.copy()
        full_nucleus_mask = wbc_nucleus_mask_padded.copy()
        # RBCs are cell regions too (no nucleus)
        for _ in range(RBC_COUNT):
            pass  # RBC masks already composited; rebuild from alpha

        # Rebuild full cell mask from alpha channel
        full_cell_mask = image[:, :, 3].astype(np.bool_)
        # RBCs have no nucleus, so nucleus mask stays as-is

        # Apply microscopy post-processing to the full composite
        image = _apply_microscopy(image, full_cell_mask, full_nucleus_mask, rng)

        path = OUTPUT_DIR / f"rbc-with-{wbc_type.value}.png"
        Image.fromarray(image).save(str(path))
        print(f"  -> {path}", file=sys.stderr)

    total = len(list(WBCType))
    print(f"\nDone. {total} images saved to {OUTPUT_DIR}/", file=sys.stderr)


if __name__ == "__main__":
    main()
