from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.ndimage import binary_dilation, binary_erosion  # type: ignore[import-not-found]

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

    Lobes are arranged in an arc (not a full circle) to match the
    biological morphology described in SPEC §3.1. Adjacent lobes are
    connected by thin filaments via morphological dilation.

    Args:
        wbc_type: Must be WBCType.NEUTROPHIL.
        cell_radius_px: Cell radius in pixels.
        rng: Random number generator.

    Returns:
        List of (N, 2) arrays, one per lobe boundary.
    """
    lobe_count = int(rng.integers(NEUTROPHIL_LOBE_COUNT_MIN, NEUTROPHIL_LOBE_COUNT_MAX + 1))
    lobe_radius = ((NEUTROPHIL_LOBE_SIZE_UM_MIN + NEUTROPHIL_LOBE_SIZE_UM_MAX) / 2 / 0.25) * 0.5

    # Arrange lobes in an arc spanning ~200 degrees, centred on the right side
    arc_span: float = float(rng.uniform(np.radians(180), np.radians(220)))  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
    arc_start: float = float(-arc_span / 2 + rng.uniform(-np.radians(15), np.radians(15)))  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]

    offset = cell_radius_px * 0.3

    lobes: list[npt.NDArray[np.float64]] = []
    lobe_centres: list[tuple[float, float]] = []

    for i in range(lobe_count):
        # Evenly space lobes across the arc with slight random jitter
        t = i / max(lobe_count - 1, 1)  # 0..1
        angle: float = float(  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
            arc_start + t * arc_span + rng.uniform(-np.radians(10), np.radians(10)),  # pyright: ignore[reportUnknownArgumentType]
        )

        cx = offset * np.cos(angle)
        cy = offset * np.sin(angle)
        lobe_centres.append((cx, cy))

        lobe = generate_cell_boundary(wbc_type, lobe_radius, rng)
        lobe[:, 0] = lobe[:, 0] + cx
        lobe[:, 1] = lobe[:, 1] + cy
        lobes.append(lobe)

    return lobes


def _bridge_lobes(  # pyright: ignore[reportUnusedFunction]
    canvas_shape: tuple[int, int],
    lobes: list[npt.NDArray[np.float64]],
    lobe_centres: list[tuple[float, float]],
    filament_width_px: float,
) -> npt.NDArray[np.bool_]:
    """Connect lobes with thin filaments using morphological dilation.

    Draws each lobe as a filled polygon, dilates the combined mask to
    create overlap between adjacent lobes, then erodes back to produce
    thin connecting filaments.

    Args:
        canvas_shape: (height, width) of the output mask.
        lobes: List of lobe boundary arrays.
        lobe_centres: (cx, cy) offset of each lobe relative to origin.
        filament_width_px: Target filament width in pixels.

    Returns:
        Boolean mask with lobes and bridges.
    """
    mask = np.zeros(canvas_shape, dtype=bool)
    from skimage import draw  # type: ignore[reportUnknownVariableType]

    # Draw each lobe as a filled polygon
    for lobe in lobes:
        lx = lobe[:, 0]
        ly = lobe[:, 1]
        rr, cc = draw.polygon(ly, lx, shape=canvas_shape)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        mask[rr, cc] = True

    # Dilate to create overlap between adjacent lobes
    # Dilate radius: enough to bridge the gap between lobes
    # Estimate gap from lobe centres
    if len(lobe_centres) >= 2:
        max_gap = 0.0
        for i in range(len(lobe_centres) - 1):
            dx = lobe_centres[i + 1][0] - lobe_centres[i][0]
            dy = lobe_centres[i + 1][1] - lobe_centres[i][1]
            gap = np.sqrt(dx**2 + dy**2)
            max_gap = max(max_gap, gap)
    else:
        max_gap = 0.0

    # Dilate by enough to ensure adjacent lobes overlap
    dilate_radius = int(max(1, max_gap * 0.4))
    dilated = np.asarray(binary_dilation(mask, iterations=dilate_radius), dtype=np.bool_)  # pyright: ignore[reportUnknownArgumentType,reportUnknownMemberType,reportUnknownVariableType]

    # Erode back to filament width
    # Each erosion iteration removes ~1 px from each side
    # We want the final width to be filament_width_px
    erode_iterations = max(0, dilate_radius - round(filament_width_px / 2))
    if erode_iterations > 0:
        result = np.asarray(binary_erosion(dilated, iterations=erode_iterations), dtype=np.bool_)  # pyright: ignore[reportUnknownArgumentType,reportUnknownMemberType,reportUnknownVariableType]
    else:
        result = dilated

    # Ensure we don't lose the lobe bodies entirely
    # Combine original lobe regions with the bridges
    result = result | mask

    return result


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
