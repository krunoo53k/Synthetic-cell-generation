from __future__ import annotations

import numpy as np

from cell_gen.types import UInt8Array

__all__: list[str] = ["apply_compression_artifacts", "apply_sensor_noise"]


def apply_sensor_noise(
    image: UInt8Array,
    sigma: float = 2.0,
    rng: np.random.Generator | None = None,
) -> UInt8Array:
    """Add Gaussian sensor noise to simulate camera sensor grain.

    Args:
        image: RGBA image array.
        sigma: Standard deviation of the Gaussian noise.
        rng: Random number generator. If None, uses a fixed seed.

    Returns:
        Image with sensor noise applied (alpha preserved).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    noise = rng.normal(0, sigma, (*image.shape[:2], 3)).astype(np.int16)
    result = image.astype(np.int16)
    result[:, :, :3] += noise
    result[:, :, 3] = image[:, :, 3]  # preserve alpha
    clipped = np.clip(result, 0, 255)
    return clipped.astype(np.uint8)


def apply_compression_artifacts(
    image: UInt8Array,
    quality: int = 95,
) -> UInt8Array:
    """Simulate JPEG compression artifacts.

    Applies downsampling and upsampling to mimic JPEG's block-based
    compression, creating visible blocking at lower qualities.
    Alpha channel is preserved.

    Args:
        image: RGBA image array.
        quality: JPEG quality factor (1-100). Higher = less compression.

    Returns:
        Image with compression artifacts.
    """
    h, w = image.shape[:2]

    # Block size increases as quality decreases
    block_size = max(4, min(16, int(200 / quality)))

    result = image.copy()

    # Pad image to block_size multiples
    pad_h = (block_size - h % block_size) % block_size
    pad_w = (block_size - w % block_size) % block_size
    padded = np.pad(result, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")

    # Apply block averaging to RGB channels only
    for c in range(3):
        channel = padded[:, :, c].astype(np.float64)
        for y in range(0, padded.shape[0], block_size):
            for x in range(0, padded.shape[1], block_size):
                block = channel[y : y + block_size, x : x + block_size]
                mean_val = block.mean()
                # Quantize to simulate DCT rounding
                quantized = round(mean_val / 4) * 4
                channel[y : y + block_size, x : x + block_size] = quantized

        padded[:, :, c] = channel

    # Crop back to original size
    return padded[:h, :w, :]
