from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.ndimage import binary_dilation, binary_erosion  # type: ignore[import-not-found]

from cell_gen.config import (
    BAND_ARC_RADIUS_FRACTION,
    BAND_ARC_SPAN_MAX_DEG,
    BAND_ARC_SPAN_MIN_DEG,
    BAND_ARC_START_MAX_DEG,
    BAND_THICKNESS_FRACTION_MAX,
    BAND_THICKNESS_FRACTION_MIN,
    BASOPHIL_LOBE_COUNT,
    BILOBED_LOBE_OFFSET_FRACTION,
    LYMPHOCYTE_LARGE_PERTURBATION,
    LYMPHOCYTE_PERTURBATION,
    MONOCYTE_INDENT_DEPTH_MAX,
    MONOCYTE_INDENT_DEPTH_MIN,
    MONOCYTE_INDENT_WIDTH_RAD,
    MONOCYTE_NUCLEAR_PERTURBATION,
    MONOCYTE_NUCLEUS_AREA_COMPENSATION,
    MONOCYTE_SECONDARY_INDENT_DEPTH_MAX,
    MONOCYTE_SECONDARY_INDENT_DEPTH_MIN,
    MONOCYTE_SECONDARY_INDENT_PROBABILITY,
    MONOCYTE_SECONDARY_INDENT_WIDTH_RAD,
    NC_RATIO,
    NEUTROPHIL_ARC_SPAN_MAX_DEG,
    NEUTROPHIL_ARC_SPAN_MIN_DEG,
    NEUTROPHIL_LOBE_COUNT_MAX,
    NEUTROPHIL_LOBE_COUNT_MIN,
    NEUTROPHIL_LOBE_OFFSET_FRACTION,
    NEUTROPHIL_LOBE_RADIUS_FRACTION,
)
from cell_gen.shapes.parametric import generate_cell_boundary
from cell_gen.types import WBCType

__all__: list[str] = ["bridge_lobes", "generate_nucleus_shape"]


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
    elif wbc_type in (WBCType.EOSINOPHIL, WBCType.BASOPHIL):
        return _generate_bilobed_nucleus(wbc_type, cell_radius_px, rng)
    elif wbc_type == WBCType.BAND_NEUTROPHIL:
        return _generate_band_neutrophil(cell_radius_px, rng)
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

    if wbc_type == WBCType.MONOCYTE:
        # The kidney-bean indentation (SPEC §3.1) and the pseudopod-bearing
        # cell boundary (SPEC §2) reduce the rendered nucleus/cell area
        # below the nominal nc_ratio; scale the base radius up so the
        # pipeline-level N:C reaches the SPEC §3.2 target. The factor is
        # calibrated on GT masks over 30 seeds (mean 0.315, every seed
        # inside [0.25, 0.40]; real monocytes average ~0.32). Area
        # compensation is applied as a radius factor of sqrt(compensation).
        nucleus_radius *= MONOCYTE_NUCLEUS_AREA_COMPENSATION**0.5

    theta = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    perturbation = np.zeros_like(theta)

    if wbc_type == WBCType.LYMPHOCYTE_LARGE:
        coefficients = LYMPHOCYTE_LARGE_PERTURBATION
    elif wbc_type == WBCType.LYMPHOCYTE_SMALL:
        coefficients = LYMPHOCYTE_PERTURBATION
    else:
        coefficients = MONOCYTE_NUCLEAR_PERTURBATION

    for amp, freq, func_type in coefficients:
        if func_type == "sin":
            perturbation += amp * np.sin(freq * theta)
        else:
            perturbation += amp * np.cos(freq * theta)

    r = nucleus_radius * (1.0 + perturbation)
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    boundary = np.column_stack([x, y])

    # Apply directional erosion for monocyte kidney-bean cleft
    if wbc_type == WBCType.MONOCYTE:
        boundary = _apply_monocyte_indentation(boundary, rng)

    return boundary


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
    # Scale lobes proportionally to cell size for correct N:C ratio (~0.25)
    # Nucleus area ≈ 25% of cell area → with 3-4 lobes, each lobe area ≈ cell_area * 0.25 / n_lobe
    # lobe_radius ≈ cell_radius * sqrt(0.25 / (n_lobe * π)) ≈ cell_radius * 0.28
    lobe_radius = cell_radius_px * NEUTROPHIL_LOBE_RADIUS_FRACTION

    # Arrange lobes in an arc spanning ~200 degrees, centred on the right side
    arc_span: float = float(
        rng.uniform(
            np.radians(NEUTROPHIL_ARC_SPAN_MIN_DEG), np.radians(NEUTROPHIL_ARC_SPAN_MAX_DEG)
        )
    )  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
    arc_start: float = float(-arc_span / 2 + rng.uniform(-np.radians(15), np.radians(15)))  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]

    # Offset: keep lobes close enough that they overlap the nucleus centre
    offset = lobe_radius * NEUTROPHIL_LOBE_OFFSET_FRACTION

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


def bridge_lobes(
    canvas_shape: tuple[int, int],
    lobes: list[npt.NDArray[np.float64]],
    lobe_centres: list[tuple[float, float]],
    filament_width_px: float,
) -> npt.NDArray[np.bool_]:
    """Connect lobes with thin filaments using morphological dilation.

    Draws each lobe as a filled polygon (translated to its centre),
    dilates the combined mask to create overlap between adjacent lobes,
    then erodes back to produce thin connecting filaments.

    Args:
        canvas_shape: (height, width) of the output mask.
        lobes: List of lobe boundary arrays in local coordinates.
        lobe_centres: (cx, cy) canvas coordinate of each lobe centre.
        filament_width_px: Target filament width in pixels.

    Returns:
        Boolean mask with lobes and bridges.
    """
    mask = np.zeros(canvas_shape, dtype=bool)
    from skimage import draw  # type: ignore[reportUnknownVariableType]

    # Draw each lobe as a filled polygon, translated to its centre
    for lobe, centre in zip(lobes, lobe_centres, strict=True):
        lx = lobe[:, 0] + centre[0]
        ly = lobe[:, 1] + centre[1]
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
) -> list[npt.NDArray[np.float64]]:
    """Generate a bilobed nucleus for eosinophils/basophils.

    Lobe size is scaled to maintain the species-appropriate N:C ratio.
    For basophils (N:C = 0.33), each lobe radius is ~41% of cell radius.
    The lobes are offset from center and connected by filaments in the
    composition stage via bridge_lobes.

    Args:
        wbc_type: Must be WBCType.EOSINOPHIL or WBCType.BASOPHIL.
        cell_radius_px: Cell radius in pixels.
        rng: Random number generator.

    Returns:
        List of two (N, 2) arrays, one per lobe boundary.
    """
    lobe_count = BASOPHIL_LOBE_COUNT
    nc_ratio = NC_RATIO.get(wbc_type, 0.25)
    # For bilobed nucleus: 2 * pi * r_lobe^2 / (pi * R_cell^2) = nc_ratio
    # Solving: r_lobe = R_cell * sqrt(nc_ratio / lobe_count)
    lobe_radius = cell_radius_px * (nc_ratio / lobe_count) ** 0.5

    lobes: list[npt.NDArray[np.float64]] = []
    for i in range(lobe_count):
        angle = i * np.pi + rng.uniform(-np.pi / 6, np.pi / 6)
        offset = cell_radius_px * BILOBED_LOBE_OFFSET_FRACTION * rng.uniform(0.8, 1.2)
        cx = offset * np.cos(angle)
        cy = offset * np.sin(angle)

        lobe = generate_cell_boundary(wbc_type, lobe_radius, rng)
        lobe[:, 0] = lobe[:, 0] + cx
        lobe[:, 1] = lobe[:, 1] + cy
        lobes.append(lobe)

    return lobes


def _apply_monocyte_indentation(
    boundary: npt.NDArray[np.float64],
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    """Apply a smooth Gaussian indentation to the monocyte nucleus boundary.

    Uses a polar-coordinate model to create the characteristic kidney-bean
    or horseshoe indentation described in SPEC §3.1. Points are converted
    to polar coordinates around the centroid, a Gaussian dip is applied
    at a random angle, and the result is converted back to Cartesian.

    An optional secondary smaller indentation may be applied with
    probability MONOCYTE_SECONDARY_INDENT_PROBABILITY.

    Args:
        boundary: (N, 2) array of nucleus boundary points.
        rng: Random number generator.

    Returns:
        New (N, 2) array with indented boundary.
    """
    # Step 1: Center the boundary around its centroid
    cx = float(boundary[:, 0].mean())
    cy = float(boundary[:, 1].mean())
    centered = boundary - np.array([cx, cy])

    # Step 2: Convert to polar coordinates
    x = centered[:, 0]
    y = centered[:, 1]
    r = np.sqrt(x**2 + y**2)
    theta = np.arctan2(y, x)

    # Step 3: Choose a random indentation angle
    indent_angle: float = float(rng.uniform(0, 2 * np.pi))  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]

    # Step 4: Apply smooth Gaussian angular indentation
    angle_diff = np.arctan2(np.sin(theta - indent_angle), np.cos(theta - indent_angle))
    indent_profile = np.exp(-(angle_diff**2) / (2 * MONOCYTE_INDENT_WIDTH_RAD**2))
    indent_depth = float(  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
        rng.uniform(MONOCYTE_INDENT_DEPTH_MIN, MONOCYTE_INDENT_DEPTH_MAX)
    )
    r = r * (1.0 - indent_depth * indent_profile)

    # Step 5: Optionally apply a secondary smaller indentation
    if rng.random() < MONOCYTE_SECONDARY_INDENT_PROBABILITY:
        secondary_angle: float = float(  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
            rng.uniform(0, 2 * np.pi)
        )
        secondary_angle_diff = np.arctan2(
            np.sin(theta - secondary_angle), np.cos(theta - secondary_angle)
        )
        secondary_profile = np.exp(
            -(secondary_angle_diff**2) / (2 * MONOCYTE_SECONDARY_INDENT_WIDTH_RAD**2)
        )
        secondary_depth = float(  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
            rng.uniform(
                MONOCYTE_SECONDARY_INDENT_DEPTH_MIN,
                MONOCYTE_SECONDARY_INDENT_DEPTH_MAX,
            )
        )
        r = r * (1.0 - secondary_depth * secondary_profile)

    # Step 6: Convert back to Cartesian coordinates
    new_x = r * np.cos(theta)
    new_y = r * np.sin(theta)

    # Step 7: Translate back to original centroid
    result = np.column_stack([new_x, new_y]) + np.array([cx, cy])

    return result


def _generate_band_neutrophil(  # pyright: ignore[reportUnusedFunction]
    cell_radius_px: float,
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    """Generate a band neutrophil nucleus using a Bézier curve.

    Produces a continuous curved band in horseshoe or C-shape with
    uniform thickness scaled to cell size, as described in SPEC §3.1.
    The C-shape is oriented horizontally (wider than tall) to match
    the biological morphology of band neutrophils.

    Args:
        cell_radius_px: Cell radius in pixels.
        rng: Random number generator.

    Returns:
        (N, 2) array of the band nucleus boundary.
    """
    from scipy.interpolate import make_interp_spline  # type: ignore[import-not-found]

    # Band thickness scaled to cell size for correct N:C ratio (~0.25)
    thickness_px: float = float(
        rng.uniform(
            cell_radius_px * BAND_THICKNESS_FRACTION_MIN,
            cell_radius_px * BAND_THICKNESS_FRACTION_MAX,
        )
    )  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
    # Arc span: 180-270 degrees
    arc_span: float = float(
        rng.uniform(np.radians(BAND_ARC_SPAN_MIN_DEG), np.radians(BAND_ARC_SPAN_MAX_DEG))
    )  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
    # Arc oriented horizontally: from right side curving around left (opening left)
    arc_start: float = float(rng.uniform(0, np.radians(BAND_ARC_START_MAX_DEG)))  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]

    # Arc radius scaled to cell size
    arc_radius: float = cell_radius_px * BAND_ARC_RADIUS_FRACTION

    # Generate control points for a C-shaped curve
    n_points = 30
    t = np.linspace(0, 1, n_points)
    # Parametric C-curve: x and y as functions of t
    x_ctrl: npt.NDArray[np.float64] = arc_radius * np.cos(arc_start + t * arc_span)  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType,reportOperatorIssue]
    y_ctrl: npt.NDArray[np.float64] = arc_radius * np.sin(arc_start + t * arc_span)  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType,reportOperatorIssue]

    # Add some curvature variation
    x_ctrl = x_ctrl + thickness_px * 0.5 * np.sin(t * np.pi)  # pyright: ignore[reportOperatorIssue]
    y_ctrl = y_ctrl + thickness_px * 0.3 * np.cos(t * np.pi)  # pyright: ignore[reportOperatorIssue]

    # Smooth with spline
    t_smooth = np.linspace(0, 1, 100)
    x_smooth: npt.NDArray[np.float64] = make_interp_spline(t, x_ctrl, k=3)(t_smooth)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
    y_smooth: npt.NDArray[np.float64] = make_interp_spline(t, y_ctrl, k=3)(t_smooth)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]

    # Create inner and outer boundaries
    # Compute tangent and normal at each point
    dx: npt.NDArray[np.float64] = np.gradient(x_smooth, t_smooth)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType,reportUnknownArgumentType]
    dy: npt.NDArray[np.float64] = np.gradient(y_smooth, t_smooth)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType,reportUnknownArgumentType]
    length = np.sqrt(dx**2 + dy**2)
    nx = -dy / (length + 1e-8)
    ny = dx / (length + 1e-8)

    outer_x: npt.NDArray[np.float64] = x_smooth + nx * thickness_px / 2  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType,reportOperatorIssue]
    outer_y: npt.NDArray[np.float64] = y_smooth + ny * thickness_px / 2  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType,reportOperatorIssue]
    inner_x: npt.NDArray[np.float64] = x_smooth - nx * thickness_px / 2  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType,reportOperatorIssue]
    inner_y: npt.NDArray[np.float64] = y_smooth - ny * thickness_px / 2  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType,reportOperatorIssue]

    # Combine outer (forward) + inner (backward) for closed boundary
    outer = np.column_stack([outer_x, outer_y])  # pyright: ignore[reportUnknownArgumentType,reportUnknownMemberType,reportUnknownVariableType]
    inner = np.column_stack([inner_x[::-1], inner_y[::-1]])  # pyright: ignore[reportUnknownArgumentType,reportUnknownMemberType,reportUnknownVariableType]
    boundary = np.vstack([outer, inner])  # pyright: ignore[reportUnknownArgumentType,reportUnknownMemberType,reportUnknownVariableType]

    return boundary
