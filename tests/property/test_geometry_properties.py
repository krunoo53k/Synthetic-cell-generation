from __future__ import annotations

"""Property-based tests for cell boundary and nucleus shape generation.

Tests geometric invariants: finiteness, shape, radial distance bounds,
and determinism. Uses a small set of fixed seeds (0-2).
"""

import numpy as np  # noqa: E402

from cell_gen.nucleus.shapes import generate_nucleus_shape  # noqa: E402
from cell_gen.shapes.parametric import generate_cell_boundary  # noqa: E402
from cell_gen.types import WBCType  # noqa: E402

_SEEDS: tuple[int, ...] = (0, 1, 2)
_N_POINTS: int = 360


def _radial_distances(boundary: np.ndarray) -> np.ndarray:
    """Compute distances from centroid for a (N, 2) boundary array.

    Args:
        boundary: (N, 2) array of (x, y) coordinates.

    Returns:
        Array of radial distances from the centroid.
    """
    cx = float(np.mean(boundary[:, 0]))
    cy = float(np.mean(boundary[:, 1]))
    return np.sqrt((boundary[:, 0] - cx) ** 2 + (boundary[:, 1] - cy) ** 2)


# ---------------------------------------------------------------------------
# generate_cell_boundary properties
# ---------------------------------------------------------------------------


def test_cell_boundary_finite_values() -> None:
    """generate_cell_boundary returns finite values for all WBCType values."""
    for wbc_type in WBCType:
        for seed in _SEEDS:
            rng = np.random.default_rng(seed=seed)
            boundary = generate_cell_boundary(wbc_type=wbc_type, radius_px=50.0, rng=rng)
            assert np.all(np.isfinite(boundary)), (
                f"Non-finite values in boundary for {wbc_type} at seed {seed}"
            )


def test_cell_boundary_shape() -> None:
    """generate_cell_boundary returns shape (n_points, 2)."""
    for wbc_type in WBCType:
        for seed in _SEEDS:
            rng = np.random.default_rng(seed=seed)
            boundary = generate_cell_boundary(
                wbc_type=wbc_type, radius_px=50.0, rng=rng, n_points=_N_POINTS
            )
            assert boundary.shape == (_N_POINTS, 2), (
                f"Unexpected shape {boundary.shape} for {wbc_type} at seed {seed}"
            )


def test_cell_boundary_radial_distances() -> None:
    """Radial distances stay within approximately [0.4 * radius, 2.2 * radius].

    Per the perturbation model, r = R * (1 + perturbation), where
    perturbation is bounded. For monocytes with pseudopodia the upper
    bound may be slightly larger, so we use a generous 2.2x factor.
    """
    radius: float = 50.0
    lower = 0.4 * radius
    upper = 2.2 * radius
    for wbc_type in WBCType:
        for seed in _SEEDS:
            rng = np.random.default_rng(seed=seed)
            boundary = generate_cell_boundary(
                wbc_type=wbc_type, radius_px=radius, rng=rng, n_points=_N_POINTS
            )
            dists = _radial_distances(boundary)
            assert np.all(dists >= lower), (
                f"Radial distance below {lower} for {wbc_type} at seed {seed}: "
                f"min={float(dists.min()):.2f}"
            )
            assert np.all(dists <= upper), (
                f"Radial distance above {upper} for {wbc_type} at seed {seed}: "
                f"max={float(dists.max()):.2f}"
            )


def test_cell_boundary_deterministic() -> None:
    """Same seed produces identical output for cell boundary generation."""
    radius: float = 50.0
    for wbc_type in WBCType:
        rng1 = np.random.default_rng(seed=42)
        rng2 = np.random.default_rng(seed=42)
        b1 = generate_cell_boundary(wbc_type=wbc_type, radius_px=radius, rng=rng1)
        b2 = generate_cell_boundary(wbc_type=wbc_type, radius_px=radius, rng=rng2)
        assert np.array_equal(b1, b2), f"Non-deterministic output for {wbc_type} with seed 42"


# ---------------------------------------------------------------------------
# generate_nucleus_shape properties
# ---------------------------------------------------------------------------


def _is_valid_nucleus_output(
    result: np.ndarray | list[np.ndarray],
) -> bool:
    """Check that nucleus output is either a finite (N, 2) array or a
    non-empty list of finite (N, 2) arrays.

    Args:
        result: Output from generate_nucleus_shape.

    Returns:
        True if the output satisfies the expected contract.
    """
    if isinstance(result, np.ndarray):
        if result.shape[1] != 2:
            return False
        return bool(np.all(np.isfinite(result)))
    # After the ndarray check above, result is narrowed to list[np.ndarray]
    if len(result) == 0:
        return False
    for arr in result:
        if arr.shape[1] != 2:
            return False
        if not np.all(np.isfinite(arr)):
            return False
    return True


def test_nucleus_shape_finite() -> None:
    """generate_nucleus_shape returns finite values for all WBCType values."""
    cell_radius: float = 50.0
    for wbc_type in WBCType:
        for seed in _SEEDS:
            rng = np.random.default_rng(seed=seed)
            result = generate_nucleus_shape(wbc_type=wbc_type, cell_radius_px=cell_radius, rng=rng)
            assert _is_valid_nucleus_output(result), (
                f"Invalid nucleus output for {wbc_type} at seed {seed}: "
                f"type={type(result).__name__}"
            )


def test_nucleus_shape_deterministic() -> None:
    """Same seed produces identical output for nucleus shape generation."""
    cell_radius: float = 50.0
    for wbc_type in WBCType:
        rng1 = np.random.default_rng(seed=42)
        rng2 = np.random.default_rng(seed=42)
        n1 = generate_nucleus_shape(wbc_type=wbc_type, cell_radius_px=cell_radius, rng=rng1)
        n2 = generate_nucleus_shape(wbc_type=wbc_type, cell_radius_px=cell_radius, rng=rng2)
        if isinstance(n1, np.ndarray):
            assert np.array_equal(n1, n2), f"Non-deterministic output for {wbc_type} with seed 42"
        else:
            assert len(n1) == len(n2), f"Non-deterministic lobe count for {wbc_type} with seed 42"
            for a, b in zip(n1, n2, strict=True):
                assert np.array_equal(a, b), (
                    f"Non-deterministic lobe output for {wbc_type} with seed 42"
                )
