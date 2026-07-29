from __future__ import annotations

import numpy as np
import pytest

from cell_gen.composition.blood_smear import _place_rbc_layer  # pyright: ignore[reportPrivateUsage]
from cell_gen.shapes.parametric import generate_rbc_boundary, render_rbc_small


@pytest.mark.parametrize("angle", [0.0, 0.3, 1.0, 2.5, 5.7])
def test_render_rbc_small_bbox_contains_all_vertices(angle: float) -> None:
    """The small RBC tile bbox must contain all rotated boundary vertices."""
    rng = np.random.default_rng(42)
    boundary = generate_rbc_boundary(28.0, rng)
    position = (50, 50)

    _, y_min, y_max, x_min, x_max = render_rbc_small(
        boundary.copy(),
        rotation_angle=angle,
        position=position,
    )

    cos_a = np.cos(angle)
    sin_a = np.sin(angle)

    rotated = np.empty_like(boundary)
    rotated[:, 0] = boundary[:, 0] * cos_a - boundary[:, 1] * sin_a + position[0]
    rotated[:, 1] = boundary[:, 0] * sin_a + boundary[:, 1] * cos_a + position[1]

    assert np.floor(rotated[:, 0].min()) >= x_min
    assert np.ceil(rotated[:, 0].max()) < x_max
    assert np.floor(rotated[:, 1].min()) >= y_min
    assert np.ceil(rotated[:, 1].max()) < y_max


def test_render_rbc_small_near_edge_returns_valid_tile() -> None:
    """render_rbc_small should return a valid tile even near edges."""
    rng = np.random.default_rng(0)
    boundary = generate_rbc_boundary(28.0, rng)

    tile, y_min, y_max, x_min, x_max = render_rbc_small(
        boundary.copy(),
        rotation_angle=0.7,
        position=(5, 5),
    )

    assert x_max > x_min
    assert y_max > y_min
    assert tile.shape[0] == y_max - y_min
    assert tile.shape[1] == x_max - x_min
    assert tile.dtype == np.uint8
    assert tile.shape[2] == 4


def test_place_rbc_layer_handles_edge_clipping() -> None:
    """_place_rbc_layer should place RBCs without hard-clipping crashes."""
    image = np.full((64, 64, 4), (242, 234, 226, 255), dtype=np.uint8)
    occupied = np.zeros((64, 64), dtype=np.float64)

    rng = np.random.default_rng(0)

    _place_rbc_layer(
        image=image,
        occupied=occupied,
        count=10,
        diameter_px_min=24.0,
        diameter_px_max=32.0,
        max_overlap=0.2,
        rotation_range_deg=360.0,
        rng=rng,
    )

    assert image.shape == (64, 64, 4)
    assert np.any(occupied > 0)
    assert np.any(image[:, :, 3] > 0)
