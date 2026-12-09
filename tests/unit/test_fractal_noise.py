from __future__ import annotations

import numpy as np
import pytest

from cell_gen.noise.fractal import _padded_geometry, generate_fractal_noise_2d

# Shapes that violate perlin_numpy's per-axis divisibility constraint
# (shape[axis] must be a multiple of res[axis] * lacunarity**(octaves - 1)).
# (360, 363) with res (45, 45) and octaves 4 is Finding X3 of the baseline
# report: generate_single_cell(MONOCYTE, image_size=(360, 363)) crashed.
_NON_SQUARE_SHAPES: list[tuple[tuple[int, int], tuple[int, int]]] = [
    ((360, 363), (45, 45)),
    ((363, 360), (45, 45)),
    ((100, 97), (10, 10)),
    ((511, 513), (32, 32)),
    ((64, 65), (8, 8)),
]


@pytest.mark.parametrize(("shape", "res"), _NON_SQUARE_SHAPES)
def test_fractal_noise_non_square_shape_returns_requested_shape(
    shape: tuple[int, int], res: tuple[int, int]
) -> None:
    """Any non-square shape is accepted and cropped back to the request."""
    rng = np.random.default_rng(7)
    noise = generate_fractal_noise_2d(shape=shape, res=res, octaves=4, persistence=0.5, rng=rng)
    assert noise.shape == shape


@pytest.mark.parametrize(("shape", "res"), _NON_SQUARE_SHAPES)
def test_fractal_noise_non_square_values_finite_and_bounded(
    shape: tuple[int, int], res: tuple[int, int]
) -> None:
    """Padded generation produces finite values within the perlin range."""
    rng = np.random.default_rng(7)
    noise = generate_fractal_noise_2d(shape=shape, res=res, octaves=4, persistence=0.5, rng=rng)
    assert np.all(np.isfinite(noise))
    # perlin_numpy fractal noise stays within roughly [-1, 1]
    assert noise.min() >= -1.5
    assert noise.max() <= 1.5


def test_fractal_noise_non_square_deterministic() -> None:
    """Same seed produces identical output for a padded (non-square) shape."""
    shape = (360, 363)
    res = (45, 45)
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)
    noise1 = generate_fractal_noise_2d(shape=shape, res=res, octaves=4, persistence=0.5, rng=rng1)
    noise2 = generate_fractal_noise_2d(shape=shape, res=res, octaves=4, persistence=0.5, rng=rng2)
    np.testing.assert_array_equal(noise1, noise2)


def test_fractal_noise_square_divisible_shape_unchanged() -> None:
    """Shapes already satisfying the constraint pass through unchanged.

    Backward compatibility: existing callers on square canvases must observe
    bit-identical noise (golden-image regression contract).
    """
    padded_shape, padded_res = _padded_geometry(
        shape=(256, 256), res=(32, 32), octaves=4, lacunarity=2
    )
    assert padded_shape == (256, 256)
    assert padded_res == (32, 32)

    padded_shape, padded_res = _padded_geometry(
        shape=(360, 360), res=(45, 45), octaves=4, lacunarity=2
    )
    assert padded_shape == (360, 360)
    assert padded_res == (45, 45)


def test_fractal_noise_padding_satisfies_divisibility() -> None:
    """Padded geometry satisfies shape % (res * lacunarity**(octaves-1)) == 0."""
    for shape, res in _NON_SQUARE_SHAPES:
        padded_shape, padded_res = _padded_geometry(shape=shape, res=res, octaves=4, lacunarity=2)
        for axis in range(2):
            group = padded_res[axis] * 2**3
            assert padded_shape[axis] % group == 0, (
                f"axis {axis}: padded shape {padded_shape} not divisible by {group}"
            )
            assert padded_shape[axis] >= shape[axis]


def test_fractal_noise_padding_preserves_frequency() -> None:
    """Padded res stays close to the frequency-preserving ideal (res * pad/dim)."""
    shape = (360, 363)
    res = (45, 45)
    padded_shape, padded_res = _padded_geometry(shape=shape, res=res, octaves=4, lacunarity=2)
    for axis in range(2):
        ideal = res[axis] * padded_shape[axis] / shape[axis]
        # Nearest valid divisor: deviation must stay below one full period
        # step (the divisor grid spacing near the ideal).
        assert abs(padded_res[axis] - ideal) <= max(1.0, ideal * 0.25)


def test_fractal_noise_invalid_inputs_raise() -> None:
    """Invalid octaves/shape/res raise ValueError."""
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        generate_fractal_noise_2d(shape=(64, 64), res=(8, 8), octaves=0, rng=rng)
    with pytest.raises(ValueError):
        generate_fractal_noise_2d(shape=(0, 64), res=(8, 8), octaves=2, rng=rng)
    with pytest.raises(ValueError):
        generate_fractal_noise_2d(shape=(64, 64), res=(0, 8), octaves=2, rng=rng)
