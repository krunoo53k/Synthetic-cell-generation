from __future__ import annotations

import numpy as np
import pytest

from cell_gen.shapes.parametric import generate_rbc_boundary, render_rbc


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
