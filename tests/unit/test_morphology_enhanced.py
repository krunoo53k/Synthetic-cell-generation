from __future__ import annotations

import numpy as np
import pytest

from cell_gen.shapes.parametric import (
    _add_monocyte_pseudopodia,  # type: ignore[private-import]
    generate_cell_boundary,
)
from cell_gen.types import WBCType

_MODIFIED_TYPES: list[WBCType] = [WBCType.MONOCYTE, WBCType.LYMPHOCYTE_LARGE]

_NON_MODIFIED_TYPES: list[WBCType] = [
    WBCType.NEUTROPHIL,
    WBCType.EOSINOPHIL,
    WBCType.BASOPHIL,
    WBCType.LYMPHOCYTE_SMALL,
    WBCType.BAND_NEUTROPHIL,
]


def _radial_distances(boundary: np.ndarray) -> np.ndarray:
    """Compute distance of each boundary point from the centroid."""
    cx = float(np.mean(boundary[:, 0]))
    cy = float(np.mean(boundary[:, 1]))
    return np.sqrt((boundary[:, 0] - cx) ** 2 + (boundary[:, 1] - cy) ** 2)


def _roughness_metric(boundary: np.ndarray) -> float:
    """Compute boundary roughness as mean absolute second difference of radius.

    Normalized by the mean radius so the metric is scale-invariant.
    Second difference captures high-frequency irregularity (bumps/wiggles)
    in the radial signal.
    """
    dists = _radial_distances(boundary)
    mean_r = float(np.mean(dists))
    if mean_r < 1e-6:
        return 0.0
    # Circular second difference: r[i+1] - 2*r[i] + r[i-1]
    second_diff = np.roll(dists, -1) - 2.0 * dists + np.roll(dists, 1)
    return float(np.mean(np.abs(second_diff)) / mean_r)


@pytest.fixture
def rng() -> np.random.Generator:
    """Provide a seeded random number generator for reproducible tests."""
    return np.random.default_rng(42)


def test_generate_cell_boundary_finite_and_closed_for_modified_types(
    rng: np.random.Generator,
) -> None:
    """Modified cell types must produce valid, finite, closed boundaries.

    For MONOCYTE and LYMPHOCYTE_LARGE:
    - output shape is (n_points, 2)
    - all values are finite
    - boundary is closed (first/last point continuity is reasonable)
    """
    for wbc_type in _MODIFIED_TYPES:
        for i in range(10):
            r = np.random.default_rng(100 + i)
            boundary = generate_cell_boundary(wbc_type, 50.0, r)

            # Shape check
            assert boundary.shape == (360, 2), (
                f"{wbc_type} sample {i}: wrong shape {boundary.shape}"
            )
            assert boundary.dtype == np.float64, (
                f"{wbc_type} sample {i}: wrong dtype {boundary.dtype}"
            )

            # All values finite
            assert np.all(np.isfinite(boundary)), (
                f"{wbc_type} sample {i}: non-finite boundary values"
            )

            # Closed boundary: first and last points should be close
            closing_error = float(np.linalg.norm(boundary[0] - boundary[-1]))
            assert closing_error < 3.0, (
                f"{wbc_type} sample {i}: boundary not closed, gap={closing_error:.3f} px"
            )

            # All radii positive and reasonable
            dists = _radial_distances(boundary)
            assert np.all(dists > 5.0), (
                f"{wbc_type} sample {i}: boundary collapsed (min dist={np.min(dists):.2f})"
            )


def test_generate_cell_boundary_deterministic_for_modified_types() -> None:
    """Same seed must produce identical boundaries for modified types."""
    for wbc_type in _MODIFIED_TYPES:
        rng1 = np.random.default_rng(7)
        rng2 = np.random.default_rng(7)
        b1 = generate_cell_boundary(wbc_type, 50.0, rng1)
        b2 = generate_cell_boundary(wbc_type, 50.0, rng2)
        np.testing.assert_array_equal(b1, b2, err_msg=f"Determinism failed for {wbc_type}")


def test_monocyte_pseudopod_contribution_is_positive_and_localized() -> None:
    """Monocyte pseudopodia contribution must be non-negative and localized.

    Tests _add_monocyte_pseudopodia directly:
    - contribution is non-negative (Gaussian bumps are positive)
    - contribution has at least one meaningful bump (max > threshold)
    - contribution is not globally uniform (std > 0)
    """
    rng = np.random.default_rng(42)
    theta = np.linspace(0, 2 * np.pi, 360, endpoint=False)

    contribution = _add_monocyte_pseudopodia(theta, rng)

    # Non-negative: Gaussian bumps are always positive
    assert np.all(contribution >= 0), (
        f"Pseudopod contribution has negative values: min={np.min(contribution):.4f}"
    )

    # Has at least one meaningful bump
    max_val = float(np.max(contribution))
    assert max_val > 0.05, f"No meaningful bump found, max={max_val:.4f}"

    # Not globally uniform: there should be variation
    std_val = float(np.std(contribution))
    assert std_val > 0.01, f"Contribution is too uniform, std={std_val:.4f}"

    # Localization: most of the contribution should be concentrated
    # in a small fraction of angles (the bumps are narrow)
    threshold = max_val * 0.8
    concentrated_fraction = float(np.mean(contribution > threshold))
    assert concentrated_fraction < 0.5, (
        f"Contribution not localized, {concentrated_fraction:.2%} of angles above 80% of max"
    )


def test_monocyte_boundary_has_outward_protrusions(rng: np.random.Generator) -> None:
    """Monocyte boundary should exhibit outward protrusions (pseudopodia).

    Generate monocyte boundaries over multiple seeds and check that
    at least one has a max/median radius ratio indicating a protrusion.
    Uses a robust threshold, not a brittle exact value.
    """
    n_seeds = 15
    ratios: list[float] = []

    for i in range(n_seeds):
        r = np.random.default_rng(200 + i)
        boundary = generate_cell_boundary(WBCType.MONOCYTE, 50.0, r)
        dists = _radial_distances(boundary)
        ratio = float(np.max(dists) / np.median(dists))
        ratios.append(ratio)

    # At least one seed should show a protrusion (ratio > 1.1)
    max_ratio = float(np.max(ratios))
    assert max_ratio > 1.1, f"No protrusion detected in {n_seeds} seeds, max ratio={max_ratio:.4f}"

    # Average ratio should be above 1.05 (indicating protrusions are common)
    avg_ratio = float(np.mean(ratios))
    assert avg_ratio > 1.05, (
        f"Average ratio too low ({avg_ratio:.4f}), protrusions should be common in monocytes"
    )


def test_reactive_lymphocyte_skirt_increases_boundary_roughness(
    rng: np.random.Generator,
) -> None:
    """Reactive lymphocyte skirt should increase boundary roughness.

    Compare LYMPHOCYTE_LARGE vs LYMPHOCYTE_SMALL using a roughness metric
    (mean absolute second difference of radius, normalized by mean radius).
    Assert that large lymphocytes are rougher on average over multiple seeds.
    """
    n_samples = 20
    large_roughness: list[float] = []
    small_roughness: list[float] = []

    for i in range(n_samples):
        r_large = np.random.default_rng(300 + i)
        r_small = np.random.default_rng(400 + i)
        b_large = generate_cell_boundary(WBCType.LYMPHOCYTE_LARGE, 50.0, r_large)
        b_small = generate_cell_boundary(WBCType.LYMPHOCYTE_SMALL, 50.0, r_small)
        large_roughness.append(_roughness_metric(b_large))
        small_roughness.append(_roughness_metric(b_small))

    avg_large = float(np.mean(large_roughness))
    avg_small = float(np.mean(small_roughness))

    # Large lymphocytes should be rougher on average
    assert avg_large > avg_small, (
        f"Large lymphocyte roughness ({avg_large:.6f}) should exceed "
        f"small lymphocyte roughness ({avg_small:.6f}) due to skirt"
    )

    # Absolute check: large lymphocyte roughness should be non-trivial
    assert avg_large > 0.0001, f"Large lymphocyte roughness ({avg_large:.6f}) seems too low"


def test_non_modified_types_do_not_get_large_spikes(
    rng: np.random.Generator,
) -> None:
    """Non-modified types should not exhibit large spikes.

    For NEUTROPHIL, EOSINOPHIL, BASOPHIL, LYMPHOCYTE_SMALL, BAND_NEUTROPHIL:
    - assert max/median radius ratio stays below a safe upper bound
    - This ensures the new morphology did not leak into other types.
    """
    n_samples = 15
    spike_ratios: dict[WBCType, list[float]] = {t: [] for t in _NON_MODIFIED_TYPES}

    for wbc_type in _NON_MODIFIED_TYPES:
        for i in range(n_samples):
            r = np.random.default_rng(500 + i)
            boundary = generate_cell_boundary(wbc_type, 50.0, r)
            dists = _radial_distances(boundary)
            ratio = float(np.max(dists) / np.median(dists))
            spike_ratios[wbc_type].append(ratio)

    for wbc_type in _NON_MODIFIED_TYPES:
        ratios = spike_ratios[wbc_type]
        avg_ratio = float(np.mean(ratios))
        max_ratio = float(np.max(ratios))

        # Safe upper bound: non-modified types should have ratio < 1.3
        # (a smooth circle has ratio ~1.0, moderate perturbation ~1.1-1.2)
        assert avg_ratio < 1.3, (
            f"{wbc_type} avg spike ratio {avg_ratio:.3f} exceeds 1.3 — unexpected large spikes"
        )
        assert max_ratio < 1.5, (
            f"{wbc_type} max spike ratio {max_ratio:.3f} exceeds 1.5 — "
            f"an outlier spike was generated"
        )
