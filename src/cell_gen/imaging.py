from __future__ import annotations

from typing import Final

import numpy as np
import numpy.typing as npt
from scipy.ndimage import rotate  # type: ignore[import-not-found]
from skimage import transform

from cell_gen.types import BoolArray, UInt8Array

__all__: list[str] = [
    "alpha_over",
    "alpha_over_region",
    "crop_alpha_bbox",
    "resize_mask",
    "resize_rgba",
    "rotate_mask",
    "rotate_rgba",
]

# Default resize target size for empty content
_DEFAULT_MIN_SIZE: Final[int] = 4


def alpha_over(
    src: npt.NDArray[np.float64] | npt.NDArray[np.uint8],
    dst: npt.NDArray[np.float64] | npt.NDArray[np.uint8],
) -> npt.NDArray[np.float64]:
    """Straight-alpha Porter-Duff "over" compositing.

    src and dst are (H, W, 4) RGBA arrays with values in [0, 255].
    Returns (H, W, 4) float64 with values in [0, 255].

    Uses straight-alpha compositing with un-premultiplication of the result:
        result_alpha = src_a + dst_a * (1 - src_a)
        result_rgb = (src_rgb * src_a + dst_rgb * dst_a * (1 - src_a)) / result_alpha

    Args:
        src: Source (foreground) RGBA array.
        dst: Destination (background) RGBA array.

    Returns:
        Composited RGBA array (float64) in straight (un-premultiplied) form.
    """
    src_f = src.astype(np.float64)
    dst_f = dst.astype(np.float64)

    src_rgb = src_f[:, :, :3]
    src_a = src_f[:, :, 3] / 255.0
    dst_rgb = dst_f[:, :, :3]
    dst_a = dst_f[:, :, 3] / 255.0

    src_a_3 = src_a[:, :, np.newaxis]
    dst_a_3 = dst_a[:, :, np.newaxis]

    result_a = src_a + dst_a * (1.0 - src_a)
    result_rgb = src_rgb * src_a_3 + dst_rgb * dst_a_3 * (1.0 - src_a_3)

    safe_a = np.where(result_a > 0, result_a, 1.0)
    result_rgb = result_rgb / safe_a[:, :, np.newaxis]

    result = np.zeros((*src_f.shape[:2], 4), dtype=np.float64)
    result[:, :, :3] = result_rgb
    result[:, :, 3] = result_a * 255.0

    return result


def alpha_over_region(
    src: npt.NDArray[np.float64],
    dst: npt.NDArray[np.float64],
    image: UInt8Array,
    y_off: int,
    y_end: int,
    x_off: int,
    x_end: int,
) -> None:
    """Straight-alpha alpha-over compositing into a region of the image.

    Args:
        src: Source RGBA array (float64).
        dst: Destination slice (same shape as src, float64).
        image: Full image array (uint8) for writing back results.
        y_off: Start row in the full image.
        y_end: End row in the full image.
        x_off: Start column in the full image.
        x_end: End column in the full image.
    """
    dh, dw = dst.shape[:2]
    sh, sw = src.shape[:2]
    if sh != dh or sw != dw:
        src = src[:dh, :dw]

    src_rgb = src[:, :, :3]
    src_a = src[:, :, 3] / 255.0
    dst_rgb = dst[:, :, :3]
    dst_a = dst[:, :, 3] / 255.0

    src_a_3 = src_a[:, :, np.newaxis]
    dst_a_3 = dst_a[:, :, np.newaxis]

    result_a = src_a + dst_a * (1.0 - src_a)
    result_rgb = src_rgb * src_a_3 + dst_rgb * dst_a_3 * (1.0 - src_a_3)

    safe_a = np.where(result_a > 0, result_a, 1.0)
    result_rgb = result_rgb / safe_a[:, :, np.newaxis]

    image[y_off:y_end, x_off:x_end, :3] = np.clip(np.round(result_rgb), 0, 255).astype(np.uint8)
    image[y_off:y_end, x_off:x_end, 3] = np.clip(np.round(result_a * 255), 0, 255).astype(np.uint8)


def crop_alpha_bbox(
    image: UInt8Array,
) -> tuple[int, int, int, int]:
    """Compute the bounding box of non-transparent pixels.

    If the alpha channel is entirely empty (all zeros), returns the full
    image bounding box (0, H, 0, W).

    Args:
        image: RGBA image array (H, W, 4) uint8.

    Returns:
        Tuple of (y_min, y_max, x_min, x_max) bounding box of
        pixels with alpha > 0. Returns the full image dimensions
        when no non-transparent pixels exist.
    """
    alpha = image[:, :, 3].astype(np.bool_)
    rows = np.any(alpha, axis=1)
    cols = np.any(alpha, axis=0)
    y_min = int(np.argmax(rows))
    y_max = int(image.shape[0] - np.argmax(rows[::-1]))
    x_min = int(np.argmax(cols))
    x_max = int(image.shape[1] - np.argmax(cols[::-1]))
    return (y_min, y_max, x_min, x_max)


def resize_rgba(
    image: UInt8Array,
    target_size: int,
    bbox: tuple[int, int, int, int] | None = None,
    canvas_size: int | None = None,
) -> UInt8Array:
    """Resize an RGBA image, optionally cropping to alpha bbox first.

    Args:
        image: RGBA image array (H, W, 4) uint8.
        target_size: Target size for the cropped content (square).
        bbox: Optional (y_min, y_max, x_min, x_max) to crop before resize.
        canvas_size: Optional final canvas size. Defaults to target_size * 2.

    Returns:
        Resized RGBA image centered in a canvas.
    """
    if bbox is not None:
        y_min, y_max, x_min, x_max = bbox
    else:
        y_min, y_max, x_min, x_max = crop_alpha_bbox(image)

    crop = image[y_min:y_max, x_min:x_max]

    new_size = max(target_size, _DEFAULT_MIN_SIZE)
    resized = _scale_image(crop, new_size)

    if canvas_size is None:
        canvas_size = new_size * 2
    canvas = np.zeros((canvas_size, canvas_size, 4), dtype=np.uint8)
    offset = (canvas_size - new_size) // 2
    canvas[offset : offset + new_size, offset : offset + new_size] = resized

    return canvas


def resize_mask(
    mask: BoolArray,
    target_size: int,
    bbox: tuple[int, int, int, int] | None = None,
    canvas_size: int | None = None,
) -> BoolArray:
    """Resize a boolean mask, optionally cropping to content bbox first.

    Args:
        mask: Boolean mask array (H, W).
        target_size: Target size for the cropped content (square).
        bbox: Optional (y_min, y_max, x_min, x_max) to crop before resize.
        canvas_size: Optional final canvas size. Defaults to target_size * 2.

    Returns:
        Resized boolean mask centered in a canvas.
    """
    h, w = mask.shape

    if bbox is not None:
        y_min, y_max, x_min, x_max = bbox
    else:
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        y_min = int(np.argmax(rows))
        y_max = int(h - np.argmax(rows[::-1]))
        x_min = int(np.argmax(cols))
        x_max = int(w - np.argmax(cols[::-1]))

    crop = mask[y_min:y_max, x_min:x_max]

    if crop.size == 0:
        new_size = max(target_size, _DEFAULT_MIN_SIZE)
        if canvas_size is None:
            canvas_size = new_size * 2
        return np.zeros((canvas_size, canvas_size), dtype=np.bool_)

    new_size = max(target_size, _DEFAULT_MIN_SIZE)
    resized = _scale_mask(crop, new_size)

    if canvas_size is None:
        canvas_size = new_size * 2
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.bool_)
    offset = (canvas_size - new_size) // 2
    canvas[offset : offset + new_size, offset : offset + new_size] = resized

    return canvas


def rotate_rgba(
    image: npt.NDArray[np.uint8],
    angle: float,
) -> npt.NDArray[np.uint8]:
    """Rotate an RGBA image by a given angle in radians.

    Uses scipy.ndimage.rotate for efficient rotation. Alpha channel
    is rotated separately to preserve transparency.

    Args:
        image: RGBA image array (H, W, 4) uint8.
        angle: Rotation angle in radians (counter-clockwise).

    Returns:
        Rotated RGBA image (same shape as input).
    """
    angle_deg = np.degrees(angle)

    rgb = image[:, :, :3].astype(np.float64)
    alpha = image[:, :, 3:4].astype(np.float64)

    rgb_rotated = rotate(rgb, angle_deg, reshape=False, order=1, mode="constant", cval=0)
    alpha_rotated = rotate(alpha, angle_deg, reshape=False, order=1, mode="constant", cval=0)

    result = np.zeros_like(image)
    result[:, :, :3] = np.clip(np.round(rgb_rotated), 0, 255).astype(np.uint8)
    result[:, :, 3] = np.clip(np.round(alpha_rotated).squeeze(axis=2), 0, 255).astype(np.uint8)

    return result


def rotate_mask(
    mask: BoolArray,
    angle: float,
) -> BoolArray:
    """Rotate a boolean mask by a given angle in radians.

    Uses scipy.ndimage.rotate with nearest-neighbour interpolation
    (order=0) and re-thresholds at 0.5 to re-binarize.

    Args:
        mask: Boolean mask array (H, W).
        angle: Rotation angle in radians (counter-clockwise).

    Returns:
        Rotated boolean mask (same shape as input).
    """
    angle_deg = np.degrees(angle)

    rotated = rotate(
        mask.astype(np.float64),
        angle_deg,
        reshape=False,
        order=0,
        mode="constant",
        cval=0,
    )
    return rotated > 0.5


def _scale_image(
    crop: UInt8Array,
    new_size: int,
) -> UInt8Array:
    """Scale a cropped RGBA image to the target size using skimage.

    Args:
        crop: Cropped RGBA image (H, W, 4) uint8.
        new_size: Target square size.

    Returns:
        Scaled RGBA image (new_size, new_size, 4) uint8.
    """
    resized = transform.resize(
        crop.astype(np.float64) / 255.0,
        (new_size, new_size, 4),
        order=1,
        mode="constant",
        cval=0,
        anti_aliasing=True,
    )
    return np.clip(np.round(resized * 255), 0, 255).astype(np.uint8)  # type: ignore[return-value]


def _scale_mask(
    crop: BoolArray,
    new_size: int,
) -> BoolArray:
    """Scale a cropped boolean mask to the target size using skimage.

    Args:
        crop: Cropped boolean mask (H, W).
        new_size: Target square size.

    Returns:
        Scaled boolean mask (new_size, new_size).
    """
    resized = transform.resize(
        crop.astype(np.float64),
        (new_size, new_size),
        order=0,
        mode="constant",
        cval=0,
        anti_aliasing=False,
    )
    return (resized > 0.5).astype(np.bool_)  # type: ignore[return-value]
