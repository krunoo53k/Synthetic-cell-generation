from __future__ import annotations

import numpy as np
import numpy.typing as npt

from cell_gen.config import (
    MICROSCOPE_RESOLUTION_UM_PER_PX,
    NOISE_AMP,
    PERLIN_OCTAVES,
    PERLIN_PERSISTENCE,
    PERTURBATION_COEFFICIENTS,
)
from cell_gen.shapes.noise import generate_perlin_noise
from cell_gen.types import WBCType

__all__: list[str] = ["compute_radius_px", "generate_cell_boundary"]


def generate_cell_boundary(
    wbc_type: WBCType,
    radius_px: float,
    rng: np.random.Generator,
    n_points: int = 360,
) -> npt.NDArray[np.float64]:
    """Generate a cell boundary polygon in polar coordinates.

    Boundary is defined as r(theta) = R * (1 + perturbation(theta)),
    where perturbation includes deterministic sin/cos terms and
    Perlin noise for biological realism.

    Args:
        wbc_type: Type of white blood cell.
        radius_px: Cell radius in pixels.
        rng: Random number generator.
        n_points: Number of points on the boundary.

    Returns:
        (n_points, 2) array of (x, y) boundary coordinates.
    """
    theta = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    perturbation = _compute_perturbation(wbc_type, theta, rng)
    r = radius_px * (1.0 + perturbation)
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return np.column_stack([x, y])


def _compute_perturbation(
    wbc_type: WBCType,
    theta: npt.NDArray[np.float64],
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    """Compute the perturbation function for a given cell type.

    Args:
        wbc_type: Type of white blood cell.
        theta: Array of angle values.
        rng: Random number generator.

    Returns:
        Perturbation values (same shape as theta).
    """
    perturbation: npt.NDArray[np.float64] = np.zeros_like(theta)

    coefficients = PERTURBATION_COEFFICIENTS.get(wbc_type, [])
    for amp, freq, func_type in coefficients:
        if func_type == "sin":
            perturbation += amp * np.sin(freq * theta)
        else:
            perturbation += amp * np.cos(freq * theta)

    noise_amp = NOISE_AMP.get(wbc_type, 0.02)
    noise = generate_perlin_noise(theta, noise_amp, PERLIN_OCTAVES, PERLIN_PERSISTENCE, rng)
    perturbation = perturbation + noise

    return perturbation


def compute_radius_px(diameter_um: float) -> float:
    """Convert a diameter in micrometers to pixels.

    Args:
        diameter_um: Diameter in micrometers.

    Returns:
        Diameter in pixels.
    """
    return diameter_um / MICROSCOPE_RESOLUTION_UM_PER_PX
