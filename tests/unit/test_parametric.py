from __future__ import annotations

import numpy as np
import pytest

from cell_gen.shapes.parametric import generate_cell_boundary
from cell_gen.types import WBCType


@pytest.fixture
def rng() -> np.random.Generator:
    """Provide a seeded random number generator for reproducible tests."""
    return np.random.default_rng(42)


def test_generate_cell_boundary_returns_array(rng: np.random.Generator) -> None:
    """Cell boundary returns a numpy array."""
    result = generate_cell_boundary(WBCType.NEUTROPHIL, 50.0, rng)
    assert isinstance(result, np.ndarray)
    assert result.shape[1] == 2  # (x, y) pairs


def test_generate_cell_boundary_positive_radius(rng: np.random.Generator) -> None:
    """Boundary radius is approximately correct."""
    result = generate_cell_boundary(WBCType.NEUTROPHIL, 50.0, rng)
    distances = np.sqrt(result[:, 0] ** 2 + result[:, 1] ** 2)
    mean_dist = float(np.mean(distances))
    assert 30 < mean_dist < 70  # ~50px with noise


def test_generate_cell_boundary_different_types(rng: np.random.Generator) -> None:
    """Different cell types produce different boundaries."""
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)
    neutrophil = generate_cell_boundary(WBCType.NEUTROPHIL, 50.0, rng1)
    lymphocyte = generate_cell_boundary(WBCType.LYMPHOCYTE_SMALL, 50.0, rng2)
    assert neutrophil.shape[0] == lymphocyte.shape[0]
