from __future__ import annotations

import numpy as np
import numpy.typing as npt

from cell_gen.types import UInt8Array

__all__: list[str] = ["apply_depth_of_field_blur"]


def apply_depth_of_field_blur(
    image: UInt8Array,
    center_x: float,
    center_y: float,
    blur_radius: float,
    falloff: float = 0.5,
) -> UInt8Array:
    """Apply depth-of-field blur to an image.

    Blur is strongest at the image center and falls off towards
    the edges, simulating a microscope objective's shallow depth
    of field. Alpha channel is preserved unblurred.

    Args:
        image: RGBA image array.
        center_x: X coordinate of the focal plane centre.
        center_y: Y coordinate of the focal plane centre.
        blur_radius: Maximum blur radius in pixels.
        falloff: Rate at which blur decreases from centre (0-1).
            Lower = sharper falloff.

    Returns:
        Blurred image array.
    """
    h, w = image.shape[:2]
    result = image.copy()

    if blur_radius < 1.5:
        return result

    # Compute blur kernel sizes for each pixel
    y_idx = np.arange(h, dtype=np.float64)[:, np.newaxis]
    x_idx = np.arange(w, dtype=np.float64)[np.newaxis, :]

    dist_from_center = np.sqrt((y_idx - center_y) ** 2 + (x_idx - center_x) ** 2)
    max_dist = np.sqrt(center_y**2 + center_x**2)
    normalized_dist = dist_from_center / max(max_dist, 1.0)

    # Blur kernel size varies with distance from center
    kernel_sizes = np.clip(blur_radius * (1 - falloff * normalized_dist), 1.0, blur_radius).astype(
        int
    )

    # Apply a single Gaussian blur with the max kernel
    # and then blend based on local kernel size
    blurred = _gaussian_blur(image, int(blur_radius))

    # Blend original and blurred based on local kernel size
    blend_ratio = kernel_sizes / max(blur_radius, 1.0)
    blend_ratio = blend_ratio[:, :, np.newaxis]
    result[:, :, :3] = (
        (1 - blend_ratio) * image[:, :, :3].astype(np.float64)
        + blend_ratio * blurred[:, :, :3].astype(np.float64)
    ).astype(np.uint8)
    # Preserve alpha channel unblurred
    result[:, :, 3] = image[:, :, 3]

    return result


def _gaussian_blur(image: UInt8Array, radius: int) -> UInt8Array:
    """Apply a Gaussian blur with a given radius.

    Args:
        image: RGBA image array.
        radius: Blur radius (kernel size = 2*radius + 1).

    Returns:
        Blurred image array (alpha preserved).
    """
    kernel_size = 2 * radius + 1
    kernel = _gaussian_kernel(kernel_size)

    result = np.zeros_like(image)
    for c in range(3):
        channel = image[:, :, c].astype(np.float64)
        # Simple separable convolution
        kernel_t = kernel[:, np.newaxis]
        kernel_h = kernel[np.newaxis, :]
        temp = np.convolve(channel.flatten(), kernel_t.flatten(), mode="same")
        temp = temp.reshape(channel.shape)
        result[:, :, c] = (
            np.convolve(temp.flatten(), kernel_h.flatten(), mode="same")
            .reshape(channel.shape)
            .astype(np.uint8)
        )
    # Preserve alpha channel
    result[:, :, 3] = image[:, :, 3]

    return result


def _gaussian_kernel(size: int) -> npt.NDArray[np.float64]:
    """Create a 1D Gaussian kernel.

    Args:
        size: Kernel size (must be odd).

    Returns:
        Normalised 1D Gaussian kernel.
    """
    sigma = size / 6.0
    x = np.arange(size, dtype=np.float64) - size // 2
    kernel = np.exp(-(x**2) / (2 * sigma**2))
    return kernel / kernel.sum()
