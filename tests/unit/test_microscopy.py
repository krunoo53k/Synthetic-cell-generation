from __future__ import annotations

import numpy as np

from cell_gen.microscopy.artifacts import apply_compression_artifacts, apply_sensor_noise
from cell_gen.microscopy.depth_of_field import apply_depth_of_field_blur
from cell_gen.microscopy.illumination import apply_illumination


def test_apply_depth_of_field_blur_preserves_shape(rng: np.random.Generator) -> None:
    """DOF blur preserves image shape."""
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    result = apply_depth_of_field_blur(
        image=image,
        center_x=32.0,
        center_y=32.0,
        blur_radius=2.0,
    )
    assert result.shape == (64, 64, 3)


def test_apply_illumination_preserves_shape(rng: np.random.Generator) -> None:
    """Illumination preserves image shape."""
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    result = apply_illumination(
        image=image,
        center_x=32.0,
        center_y=32.0,
    )
    assert result.shape == (64, 64, 3)


def test_apply_sensor_noise_preserves_shape(rng: np.random.Generator) -> None:
    """Sensor noise preserves image shape."""
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    result = apply_sensor_noise(
        image=image,
        sigma=1.5,
        rng=rng,
    )
    assert result.shape == (64, 64, 3)


def test_apply_compression_artifacts_preserves_shape(rng: np.random.Generator) -> None:
    """Compression artifacts preserve image shape."""
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    result = apply_compression_artifacts(image, quality=95)
    assert result.shape == (64, 64, 3)
