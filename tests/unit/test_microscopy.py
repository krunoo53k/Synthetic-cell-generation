from __future__ import annotations

import numpy as np

from cell_gen.microscopy.artifacts import (
    apply_artifacts,
    apply_chromatic_aberration,
    apply_dust_and_scratches,
    apply_resolution_limit,
    apply_spherical_aberration,
)
from cell_gen.microscopy.depth_of_field import apply_depth_of_field_blur
from cell_gen.microscopy.illumination import apply_illumination


def test_apply_depth_of_field_blur_preserves_shape(rng: np.random.Generator) -> None:
    """DOF blur preserves image shape."""
    image = np.zeros((64, 64, 4), dtype=np.uint8)
    nucleus_mask = np.zeros((64, 64), dtype=bool)
    cytoplasm_mask = np.ones((64, 64), dtype=bool)
    result = apply_depth_of_field_blur(
        image=image,
        nucleus_mask=nucleus_mask,
        cytoplasm_mask=cytoplasm_mask,
    )
    assert result.shape == (64, 64, 4)


def test_apply_depth_of_field_blur_preserves_alpha(rng: np.random.Generator) -> None:
    """DOF blur does not modify alpha channel."""
    image = np.zeros((64, 64, 4), dtype=np.uint8)
    image[:, :, 3] = 200
    nucleus_mask = np.zeros((64, 64), dtype=bool)
    cytoplasm_mask = np.ones((64, 64), dtype=bool)
    result = apply_depth_of_field_blur(
        image=image,
        nucleus_mask=nucleus_mask,
        cytoplasm_mask=cytoplasm_mask,
    )
    assert np.array_equal(result[:, :, 3], image[:, :, 3])


def test_apply_illumination_preserves_shape(rng: np.random.Generator) -> None:
    """Illumination preserves image shape."""
    image = np.zeros((64, 64, 4), dtype=np.uint8)
    result = apply_illumination(
        image=image,
        center_x=32.0,
        center_y=32.0,
    )
    assert result.shape == (64, 64, 4)


def test_apply_illumination_preserves_alpha(rng: np.random.Generator) -> None:
    """Illumination does not modify alpha channel."""
    image = np.zeros((64, 64, 4), dtype=np.uint8)
    image[:, :, 3] = 180
    result = apply_illumination(
        image=image,
        center_x=32.0,
        center_y=32.0,
    )
    assert np.array_equal(result[:, :, 3], image[:, :, 3])


def test_apply_resolution_limit_preserves_shape(rng: np.random.Generator) -> None:
    """Resolution limit blur preserves image shape."""
    image = np.zeros((64, 64, 4), dtype=np.uint8)
    result = apply_resolution_limit(image=image)
    assert result.shape == (64, 64, 4)


def test_apply_resolution_limit_preserves_alpha(rng: np.random.Generator) -> None:
    """Resolution limit blur does not modify alpha channel."""
    image = np.zeros((64, 64, 4), dtype=np.uint8)
    image[:, :, 3] = 220
    result = apply_resolution_limit(image=image)
    assert np.array_equal(result[:, :, 3], image[:, :, 3])


def test_apply_chromatic_aberration_preserves_shape(rng: np.random.Generator) -> None:
    """Chromatic aberration preserves image shape."""
    image = np.zeros((64, 64, 4), dtype=np.uint8)
    result = apply_chromatic_aberration(image=image)
    assert result.shape == (64, 64, 4)


def test_apply_spherical_aberration_preserves_shape(rng: np.random.Generator) -> None:
    """Spherical aberration preserves image shape."""
    image = np.zeros((64, 64, 4), dtype=np.uint8)
    result = apply_spherical_aberration(image=image)
    assert result.shape == (64, 64, 4)


def test_apply_dust_and_scratches_preserves_shape(rng: np.random.Generator) -> None:
    """Dust and scratches preserve image shape."""
    image = np.zeros((64, 64, 4), dtype=np.uint8)
    result = apply_dust_and_scratches(image=image, rng=rng)
    assert result.shape == (64, 64, 4)


def test_apply_artifacts_preserves_shape(rng: np.random.Generator) -> None:
    """Full artifact pipeline preserves image shape."""
    image = np.zeros((64, 64, 4), dtype=np.uint8)
    result = apply_artifacts(image=image, rng=rng)
    assert result.shape == (64, 64, 4)
