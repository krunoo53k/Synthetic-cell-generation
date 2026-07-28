from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from cell_gen.color.palette import RBC_BODY, RBC_CENTRAL_PALLOR, RBC_RIM
from cell_gen.shapes.parametric import generate_rbc_boundary, render_rbc, render_rbc_small


def test_generate_rbc_boundary_returns_correct_shape() -> None:
    """RBC boundary is a closed polygon with expected point count."""
    rng = np.random.default_rng(42)
    boundary = generate_rbc_boundary(diameter_px=28.0, rng=rng, n_points=120)
    assert boundary.shape == (120, 2)
    assert boundary.dtype == np.float64


def test_generate_rbc_boundary_radius_correct() -> None:
    """RBC boundary radius is approximately diameter/2."""
    rng = np.random.default_rng(42)
    diameter = 32.0
    boundary = generate_rbc_boundary(diameter_px=diameter, rng=rng)
    radii = np.sqrt(boundary[:, 0] ** 2 + boundary[:, 1] ** 2)
    expected_radius = diameter / 2.0
    assert np.mean(radii) / expected_radius == pytest.approx(1.0, abs=0.05)


def test_render_rbc_returns_rgba() -> None:
    """RBC rendering produces valid RGBA image."""
    rng = np.random.default_rng(42)
    boundary = generate_rbc_boundary(diameter_px=28.0, rng=rng)
    result = render_rbc(boundary, image_size=(256, 256))
    assert result.shape == (256, 256, 4)
    assert result.dtype == np.uint8


def test_render_rbc_has_non_background_content() -> None:
    """RBC rendering produces non-background pixels."""
    rng = np.random.default_rng(42)
    boundary = generate_rbc_boundary(diameter_px=28.0, rng=rng)
    result = render_rbc(boundary, image_size=(256, 256))
    # Should have more than just the background
    non_bg = np.sum(result[:, :, 3] > 0)
    assert non_bg > 0


def test_render_rbc_with_rotation() -> None:
    """RBC rendering with rotation produces valid output."""
    rng = np.random.default_rng(42)
    boundary = generate_rbc_boundary(diameter_px=28.0, rng=rng)
    result = render_rbc(boundary, image_size=(256, 256), rotation_angle=np.pi / 4)
    assert result.shape == (256, 256, 4)
    assert result.dtype == np.uint8
    non_bg = np.sum(result[:, :, 3] > 0)
    assert non_bg > 0


def _circle_boundary(radius: float, n_points: int = 120) -> npt.NDArray[np.float64]:
    theta = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    x = radius * np.cos(theta)
    y = radius * np.sin(theta)
    return np.column_stack([x, y]).astype(np.float64)


def test_render_rbc_central_pallor_is_35_percent_of_radius() -> None:
    """Central pallor radius should be about 35% of RBC radius."""
    boundary = _circle_boundary(radius=16.0)
    result = render_rbc(boundary, image_size=(128, 128))

    cy, cx = 64, 64

    # Centre should be central pallor
    assert tuple(result[cy, cx, :3]) == RBC_CENTRAL_PALLOR

    # Still inside pallor: 0.35 * 16 = 5.6 px, so 5 px should be pallor
    assert tuple(result[cy, cx + 5, :3]) == RBC_CENTRAL_PALLOR

    # Outside pallor but inside body: 10 px from centre should be body
    assert tuple(result[cy, cx + 10, :3]) == RBC_BODY

    # Rim pixels should exist somewhere
    assert np.any(np.all(result[:, :, :3] == RBC_RIM, axis=-1))


def test_render_rbc_small_central_pallor_and_rim() -> None:
    """render_rbc_small should also use correct pallor and rim rendering."""
    boundary = _circle_boundary(radius=16.0)

    small, y_min, y_max, x_min, x_max = render_rbc_small(
        boundary,
        rotation_angle=0.0,
        position=(32, 32),
    )

    cy = (y_max - y_min) // 2
    cx = (x_max - x_min) // 2

    # Centre should be central pallor
    assert tuple(small[cy, cx, :3]) == RBC_CENTRAL_PALLOR

    # Outside pallor but inside body
    assert tuple(small[cy, cx + 10, :3]) == RBC_BODY

    # Rim pixels should exist somewhere
    assert np.any(np.all(small[:, :, :3] == RBC_RIM, axis=-1))
