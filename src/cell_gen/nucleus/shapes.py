from __future__ import annotations

import numpy as np
import numpy.typing as npt

from cell_gen.config import (
    BASOPHIL_LOBE_COUNT,
    BASOPHIL_LOBE_SIZE_UM_MAX,
    BASOPHIL_LOBE_SIZE_UM_MIN,
    LYMPHOCYTE_PERTURBATION,
    MONOCYTE_NUCLEAR_PERTURBATION,
    NC_RATIO,
    NEUTROPHIL_LOBE_COUNT_MAX,
    NEUTROPHIL_LOBE_COUNT_MIN,
    NEUTROPHIL_LOBE_SIZE_UM_MAX,
    NEUTROPHIL_LOBE_SIZE_UM_MIN,
)
from cell_gen.shapes.parametric import generate_cell_boundary
from cell_gen.types import WBCType

__all__: list[str] = ["generate_nucleus_shape"]


def generate_nucleus_shape(
    wbc_type: WBCType,
    cell_radius_px: float,
    rng: np.random.Generator,
) -> npt.NDArray[np.float64] | list[npt.NDArray[np.float64]]:
    """Generate a nucleus polygon for a given WBC type.

    For mononuclear cells, returns a single boundary.
    For segmented cells (neutrophils), returns a list of lobe boundaries.

    Args:
        wbc_type: Type of white blood cell.
        cell_radius_px: Cell radius in pixels.
        rng: Random number generator.

    Returns:
        Single (N, 2) array for mononuclear, or list of lobes for segmented.
    """
    if wbc_type == WBCType.NEUTROPHIL:
        return _generate_segmented_nucleus(wbc_type, cell_radius_px, rng)
    elif wbc_type == WBCType.EOSINOPHIL:
        return _generate_bilobed_nucleus(wbc_type, cell_radius_px, rng)
    else:
        return _generate_mononuclear_nucleus(wbc_type, cell_radius_px, rng)


def _generate_mononuclear_nucleus(
    wbc_type: WBCType,
    cell_radius_px: float,
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    """Generate a single-lobed nucleus using perturbed circular boundary.

    Args:
        wbc_type: Type of white blood cell.
        cell_radius_px: Cell radius in pixels.
        rng: Random number generator.

    Returns:
        (N, 2) array of nucleus boundary points.
    """
    nc_ratio = NC_RATIO.get(wbc_type, 0.5)
    nucleus_radius = cell_radius_px * (nc_ratio**0.5)

    theta = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    perturbation = np.zeros_like(theta)

    coefficients = (
        LYMPHOCYTE_PERTURBATION
        if wbc_type in (WBCType.LYMPHOCYTE_SMALL, WBCType.LYMPHOCYTE_LARGE)
        else MONOCYTE_NUCLEAR_PERTURBATION
    )

    for amp, freq, func_type in coefficients:
        if func_type == "sin":
            perturbation += amp * np.sin(freq * theta)
        else:
            perturbation += amp * np.cos(freq * theta)

    r = nucleus_radius * (1.0 + perturbation)
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return np.column_stack([x, y])


def _generate_segmented_nucleus(
    wbc_type: WBCType,
    cell_radius_px: float,
    rng: np.random.Generator,
) -> list[npt.NDArray[np.float64]]:
    """Generate a segmented (multi-lobed) nucleus for neutrophils.

    Args:
        wbc_type: Must be WBCType.NEUTROPHIL.
        cell_radius_px: Cell radius in pixels.
        rng: Random number generator.

    Returns:
        List of (N, 2) arrays, one per lobe.
    """
    lobe_count = int(rng.integers(NEUTROPHIL_LOBE_COUNT_MIN, NEUTROPHIL_LOBE_COUNT_MAX + 1))
    lobe_radius = ((NEUTROPHIL_LOBE_SIZE_UM_MIN + NEUTROPHIL_LOBE_SIZE_UM_MAX) / 2 / 0.25) * 0.5

    lobes: list[npt.NDArray[np.float64]] = []
    for _ in range(lobe_count):
        angle = rng.uniform(0, 2 * np.pi)
        offset = cell_radius_px * 0.3
        cx = offset * np.cos(angle)
        cy = offset * np.sin(angle)

        lobe = generate_cell_boundary(wbc_type, lobe_radius, rng)
        lobe[:, 0] = lobe[:, 0] + cx
        lobe[:, 1] = lobe[:, 1] + cy
        lobes.append(lobe)

    return lobes


def _generate_bilobed_nucleus(
    wbc_type: WBCType,
    cell_radius_px: float,
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    """Generate a bilobed nucleus for eosinophils/basophils.

    Args:
        wbc_type: Must be WBCType.EOSINOPHIL or WBCType.BASOPHIL.
        cell_radius_px: Cell radius in pixels.
        rng: Random number generator.

    Returns:
        (N, 2) array of combined bilobed boundary.
    """
    lobe_count = BASOPHIL_LOBE_COUNT
    lobe_radius = ((BASOPHIL_LOBE_SIZE_UM_MIN + BASOPHIL_LOBE_SIZE_UM_MAX) / 2 / 0.25) * 0.5

    points: list[npt.NDArray[np.float64]] = []
    for i in range(lobe_count):
        angle = i * np.pi - np.pi / 2
        offset = cell_radius_px * 0.25
        cx = offset * np.cos(angle)
        cy = offset * np.sin(angle)

        lobe = generate_cell_boundary(wbc_type, lobe_radius, rng)
        lobe[:, 0] = lobe[:, 0] + cx
        lobe[:, 1] = lobe[:, 1] + cy
        points.append(lobe)

    combined = np.vstack(points)
    return combined
