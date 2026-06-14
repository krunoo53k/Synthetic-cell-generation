from __future__ import annotations

import numpy as np

from cell_gen.shapes.noise import generate_perlin_noise


def test_generate_perlin_noise_returns_array(rng: np.random.Generator) -> None:
    """Perlin noise returns array with same shape as theta."""
    theta = np.linspace(0, 2 * np.pi, 100)
    result = generate_perlin_noise(theta, 1.0, 3, 0.5, rng)
    assert result.shape == theta.shape
    assert result.dtype == np.float64


def test_generate_perlin_noise_deterministic(rng: np.random.Generator) -> None:
    """Same input produces same output with same seed."""
    theta = np.linspace(0, 2 * np.pi, 100)
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)
    result1 = generate_perlin_noise(theta, 1.0, 3, 0.5, rng1)
    result2 = generate_perlin_noise(theta, 1.0, 3, 0.5, rng2)
    np.testing.assert_array_equal(result1, result2)


def test_generate_perlin_noise_finite(rng: np.random.Generator) -> None:
    """All noise values are finite."""
    theta = np.linspace(0, 2 * np.pi, 100)
    result = generate_perlin_noise(theta, 1.0, 3, 0.5, rng)
    assert np.all(np.isfinite(result))
