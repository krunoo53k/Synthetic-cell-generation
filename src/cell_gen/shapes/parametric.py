from __future__ import annotations

from typing import Final

import numpy as np
import numpy.typing as npt
from skimage import draw  # type: ignore[reportUnknownVariableType]

from cell_gen.config import (
    LYMPHOCYTE_LARGE_SKIRT_AMPLITUDE_MAX,
    LYMPHOCYTE_LARGE_SKIRT_AMPLITUDE_MIN,
    LYMPHOCYTE_LARGE_SKIRT_COMPONENTS_MAX,
    LYMPHOCYTE_LARGE_SKIRT_COMPONENTS_MIN,
    LYMPHOCYTE_LARGE_SKIRT_FREQUENCY_MAX,
    LYMPHOCYTE_LARGE_SKIRT_FREQUENCY_MIN,
    MICROSCOPE_RESOLUTION_UM_PER_PX,
    MONOCYTE_PSEUDOPOD_AMPLITUDE_MAX,
    MONOCYTE_PSEUDOPOD_AMPLITUDE_MIN,
    MONOCYTE_PSEUDOPOD_COUNT_MAX,
    MONOCYTE_PSEUDOPOD_COUNT_MIN,
    MONOCYTE_PSEUDOPOD_MAX_CONTRIBUTION,
    MONOCYTE_PSEUDOPOD_SKIRT_RATIO,
    MONOCYTE_PSEUDOPOD_SKIRT_WIDTH_FACTOR,
    MONOCYTE_PSEUDOPOD_TAPER_RATIO,
    MONOCYTE_PSEUDOPOD_WIDTH_RAD_MAX,
    MONOCYTE_PSEUDOPOD_WIDTH_RAD_MIN,
    NOISE_AMP,
    PERLIN_OCTAVES,
    PERLIN_PERSISTENCE,
    PERTURBATION_COEFFICIENTS,
)
from cell_gen.shapes.noise import generate_perlin_noise
from cell_gen.types import WBCType

# SPEC §7.1: central pallor is ~35% of RBC diameter.
# Therefore pallor radius is ~35% of RBC radius.
_RBC_CENTRAL_PALLOR_RADIUS_FRACTION: Final[float] = 0.35
_RBC_RIM_WIDTH_PX: Final[int] = 1

__all__: list[str] = [
    "compute_radius_px",
    "generate_cell_boundary",
    "generate_rbc_boundary",
    "render_rbc",
]


def generate_cell_boundary(
    wbc_type: WBCType,
    radius_px: float,
    rng: np.random.Generator,
    n_points: int = 360,
) -> npt.NDArray[np.float64]:
    """Generate a cell boundary polygon in polar coordinates.

    Boundary is defined as r(theta) = R * (1 + perturbation(theta)),
    where perturbation includes deterministic sin/cos terms, Perlin noise,
    and (for select types) specialized morphology contributions such as
    monocyte pseudopodia and reactive lymphocyte skirt irregularity.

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

    if wbc_type == WBCType.MONOCYTE:
        perturbation = perturbation + _add_monocyte_pseudopodia(theta, rng)
        perturbation = np.maximum(perturbation, -0.85)
    elif wbc_type == WBCType.LYMPHOCYTE_LARGE:
        perturbation = perturbation + _add_reactive_lymphocyte_skirt(theta, rng)
        perturbation = np.maximum(perturbation, -0.85)

    r = radius_px * (1.0 + perturbation)
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return np.column_stack([x, y]).astype(np.float64)


def _compute_perturbation(
    wbc_type: WBCType,
    theta: npt.NDArray[np.float64],
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    """Compute the perturbation function for a given cell type.

    Monocyte perturbation harmonics get a random angular phase offset:
    SPEC §2 fixes the harmonic amplitudes but not their orientation, and
    a fixed phase produces an axis-aligned, rotationally symmetric
    "starfish" outline. Real monocytes point their irregularities in
    random directions. Other cell types keep phase 0 and consume no RNG,
    so their outputs are bit-identical to before.

    Args:
        wbc_type: Type of white blood cell.
        theta: Array of angle values.
        rng: Random number generator.

    Returns:
        Perturbation values (same shape as theta).
    """
    perturbation: npt.NDArray[np.float64] = np.zeros_like(theta)

    phase: float = rng.uniform(0.0, 2.0 * np.pi) if wbc_type == WBCType.MONOCYTE else 0.0

    coefficients = PERTURBATION_COEFFICIENTS.get(wbc_type, [])
    for amp, freq, func_type in coefficients:
        harmonic = freq * (theta + phase)
        if func_type == "sin":
            perturbation += amp * np.sin(harmonic)
        else:
            perturbation += amp * np.cos(harmonic)

    noise_amp = NOISE_AMP.get(wbc_type, 0.02)
    noise = generate_perlin_noise(theta, noise_amp, PERLIN_OCTAVES, PERLIN_PERSISTENCE, rng)
    perturbation = perturbation + noise

    return perturbation


def _add_monocyte_pseudopodia(
    theta: npt.NDArray[np.float64],
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    """Add asymmetric, flowing pseudopod projections to the cell boundary.

    Per SPEC §2, monocytes carry 2-4 tapering pseudopodia (length 2-8 um,
    base width 1-3 um) that give the outline an amoeboid, asymmetric look
    instead of a symmetric starfish. Each pseudopod is modelled as an
    angular Gaussian bump with two additions:

    - **Taper**: the trailing half of the bump uses a narrowed angular
      width (MONOCYTE_PSEUDOPOD_TAPER_RATIO), so the projection falls off
      steeply on one side and flows out gradually on the other.
    - **Skirt**: a wide, low bump (MONOCYTE_PSEUDOPOD_SKIRT_RATIO of the
      amplitude, MONOCYTE_PSEUDOPOD_SKIRT_WIDTH_FACTOR times the width)
      fused at the same centre, so the pseudopod merges smoothly into the
      cell body rather than appearing as an isolated spike.

    The summed contribution is clipped at MONOCYTE_PSEUDOPOD_MAX_CONTRIBUTION
    so overlapping bumps cannot exceed the [0.4R, 2.2R] boundary envelope
    asserted by the geometry property tests. The contribution is positive
    only (outward) and angularly localised.

    Args:
        theta: Array of angle values (0 to 2*pi).
        rng: Random number generator.

    Returns:
        Addition to the perturbation (same shape as theta), in [0, cap].
    """
    n_pseudopods: int = int(
        rng.integers(
            MONOCYTE_PSEUDOPOD_COUNT_MIN,
            MONOCYTE_PSEUDOPOD_COUNT_MAX + 1,
        )
    )
    contribution: npt.NDArray[np.float64] = np.zeros_like(theta)

    for _ in range(n_pseudopods):
        centre_angle: float = rng.uniform(0.0, 2.0 * np.pi)
        amplitude: float = rng.uniform(
            MONOCYTE_PSEUDOPOD_AMPLITUDE_MIN,
            MONOCYTE_PSEUDOPOD_AMPLITUDE_MAX,
        )
        width: float = rng.uniform(
            MONOCYTE_PSEUDOPOD_WIDTH_RAD_MIN,
            MONOCYTE_PSEUDOPOD_WIDTH_RAD_MAX,
        )
        angle_diff = np.arctan2(np.sin(theta - centre_angle), np.cos(theta - centre_angle))

        # Asymmetric profile: full width on the flow side, tapered
        # (narrower) on the trailing side — SPEC §2 "tapering".
        effective_width = np.where(
            angle_diff >= 0.0,
            width,
            width * MONOCYTE_PSEUDOPOD_TAPER_RATIO,
        )
        bump = amplitude * np.exp(-0.5 * (angle_diff / effective_width) ** 2)

        # Wide, low skirt fusing the pseudopod into the cell body.
        skirt_width = width * MONOCYTE_PSEUDOPOD_SKIRT_WIDTH_FACTOR
        skirt = (
            amplitude
            * MONOCYTE_PSEUDOPOD_SKIRT_RATIO
            * np.exp(-0.5 * (angle_diff / skirt_width) ** 2)
        )

        contribution = contribution + bump + skirt

    return np.minimum(contribution, MONOCYTE_PSEUDOPOD_MAX_CONTRIBUTION)


def _add_reactive_lymphocyte_skirt(
    theta: npt.NDArray[np.float64],
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    """Add mild high-frequency irregularity to simulate a reactive lymphocyte skirt.

    Sums 2-4 sinusoidal components with random frequencies, amplitudes, and phases.
    The effect is subtle and ruffled — not spike-like — producing the visual
    impression of a reactive large lymphocyte boundary.

    Args:
        theta: Array of angle values (0 to 2*pi).
        rng: Random number generator.

    Returns:
        Addition to the perturbation (same shape as theta).
    """
    n_components: int = int(
        rng.integers(
            LYMPHOCYTE_LARGE_SKIRT_COMPONENTS_MIN,
            LYMPHOCYTE_LARGE_SKIRT_COMPONENTS_MAX + 1,
        )
    )
    contribution: npt.NDArray[np.float64] = np.zeros_like(theta)

    for _ in range(n_components):
        frequency: int = int(
            rng.integers(
                LYMPHOCYTE_LARGE_SKIRT_FREQUENCY_MIN,
                LYMPHOCYTE_LARGE_SKIRT_FREQUENCY_MAX + 1,
            )
        )
        amplitude: float = rng.uniform(
            LYMPHOCYTE_LARGE_SKIRT_AMPLITUDE_MIN,
            LYMPHOCYTE_LARGE_SKIRT_AMPLITUDE_MAX,
        )
        phase: float = rng.uniform(0.0, 2.0 * np.pi)
        contribution = contribution + amplitude * np.sin(frequency * theta + phase)

    return contribution


def compute_radius_px(diameter_um: float) -> float:
    """Convert a diameter in micrometers to pixels.

    Args:
        diameter_um: Diameter in micrometers.

    Returns:
        Diameter in pixels.
    """
    return diameter_um / MICROSCOPE_RESOLUTION_UM_PER_PX


def generate_rbc_boundary(
    diameter_px: float,
    rng: np.random.Generator,
    n_points: int = 120,
) -> npt.NDArray[np.float64]:
    """Generate a red blood cell boundary polygon.

    RBCs are approximately circular with slight irregularity.
    The boundary is a perturbed circle, matching the smooth,
    regular shape of real erythrocytes.

    Args:
        diameter_px: RBC diameter in pixels (6-8 um → 24-32 px).
        rng: Random number generator.
        n_points: Number of points on the boundary.

    Returns:
        (n_points, 2) array of (x, y) boundary coordinates.
    """
    radius_px = diameter_px / 2.0
    theta = np.linspace(0, 2 * np.pi, n_points, endpoint=False)

    # Small perturbation for biological realism
    perturbation = 0.02 * np.sin(2 * theta) + 0.01 * np.cos(3 * theta)
    perturbation += rng.uniform(-0.005, 0.005, size=n_points)

    r = radius_px * (1.0 + perturbation)
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return np.column_stack([x, y]).astype(np.float64)


def _estimate_radius_px(boundary: npt.NDArray[np.float64]) -> float:
    """Estimate the mean radius of a closed boundary polygon.

    Args:
        boundary: (N, 2) array of (x, y) boundary coordinates.

    Returns:
        Mean distance from the boundary centroid to the boundary points.
    """
    cx = float(np.mean(boundary[:, 0]))
    cy = float(np.mean(boundary[:, 1]))
    distances = np.sqrt((boundary[:, 0] - cx) ** 2 + (boundary[:, 1] - cy) ** 2)
    return float(np.mean(distances))


def render_rbc(
    boundary: npt.NDArray[np.float64],
    image_size: tuple[int, int],
    rotation_angle: float = 0.0,
) -> npt.NDArray[np.uint8]:
    """Render a red blood cell onto an RGBA canvas.

    Draws the RBC as a filled salmon-pink circle with a lighter
    central pallor (~35% of diameter) and a slightly darker rim.

    Args:
        boundary: (N, 2) array of RBC boundary points (centered at origin).
        image_size: Output canvas dimensions (height, width).
        rotation_angle: Rotation in radians (applied before rendering).

    Returns:
        (H, W, 4) uint8 RGBA image with the RBC composited onto
        an opaque BACKGROUND canvas.
    """
    from scipy.ndimage import binary_dilation  # type: ignore[import-untyped]

    from cell_gen.color.palette import BACKGROUND, RBC_BODY, RBC_CENTRAL_PALLOR, RBC_RIM

    h, w = image_size
    canvas = np.full((h, w, 4), (*BACKGROUND, 255), dtype=np.uint8)

    # Apply rotation
    if rotation_angle != 0.0:
        cos_a = np.cos(rotation_angle)
        sin_a = np.sin(rotation_angle)
        rotated = np.empty_like(boundary)
        rotated[:, 0] = boundary[:, 0] * cos_a - boundary[:, 1] * sin_a
        rotated[:, 1] = boundary[:, 0] * sin_a + boundary[:, 1] * cos_a
        boundary = rotated

    # Offset to image centre
    cx = w / 2.0
    cy = h / 2.0
    boundary[:, 0] += cx
    boundary[:, 1] += cy

    # Draw filled RBC body
    rr, cc = draw.polygon(boundary[:, 1], boundary[:, 0], shape=(h, w))  # type: ignore[reportUnknownMemberType]
    canvas[rr, cc, :3] = RBC_BODY
    canvas[rr, cc, 3] = 255

    # Draw central pallor (~35% of RBC radius)
    radius_px = _estimate_radius_px(boundary)
    pallor_radius = max(1, round(radius_px * _RBC_CENTRAL_PALLOR_RADIUS_FRACTION))
    prr, pcc = draw.disk((int(cy), int(cx)), pallor_radius, shape=(h, w))  # type: ignore[reportUnknownMemberType]
    canvas[prr, pcc, :3] = RBC_CENTRAL_PALLOR
    canvas[prr, pcc, 3] = 255

    # Draw rim (outer ring) — dilate boundary by 1 px, subtract original
    body_mask = np.zeros((h, w), dtype=np.bool_)
    body_mask[rr, cc] = True
    dilated = np.asarray(
        binary_dilation(body_mask, iterations=_RBC_RIM_WIDTH_PX),
        dtype=np.bool_,
    )
    rim_mask = dilated & ~body_mask
    canvas[rim_mask, :3] = RBC_RIM
    canvas[rim_mask, 3] = 255

    return canvas


def render_rbc_small(
    boundary: npt.NDArray[np.float64],
    rotation_angle: float = 0.0,
    position: tuple[int, int] | None = None,
) -> tuple[npt.NDArray[np.uint8], int, int, int, int]:
    """Render a small RBC tile for efficient compositing.

    Renders only the bounding box of the RBC onto a small canvas,
    avoiding full-image allocation per cell.

    Args:
        boundary: (N, 2) array of RBC boundary points (centered at origin).
        rotation_angle: Rotation in radians.
        position: (x, y) centre on the main canvas. If None, uses origin.

    Returns:
        Tuple of (small RGBA image, y_min, y_max, x_min, x_max) bounding box
        in full-image coordinates.
    """
    from scipy.ndimage import binary_dilation  # type: ignore[import-untyped]

    from cell_gen.color.palette import RBC_BODY, RBC_CENTRAL_PALLOR, RBC_RIM

    # Apply rotation
    if rotation_angle != 0.0:
        cos_a = np.cos(rotation_angle)
        sin_a = np.sin(rotation_angle)
        rotated = np.empty_like(boundary)
        rotated[:, 0] = boundary[:, 0] * cos_a - boundary[:, 1] * sin_a
        rotated[:, 1] = boundary[:, 0] * sin_a + boundary[:, 1] * cos_a
        boundary = rotated

    # Shift boundary to target position
    if position is not None:
        cx, cy = position
        boundary = boundary.copy()
        boundary[:, 0] += cx
        boundary[:, 1] += cy

    # Compute bounding box using floor/ceil to robustly contain all rotated vertices
    # (int() truncates toward zero, which can clip negative fractional coordinates)
    x_min = int(np.floor(boundary[:, 0].min()))
    x_max = int(np.ceil(boundary[:, 0].max())) + 1
    y_min = int(np.floor(boundary[:, 1].min()))
    y_max = int(np.ceil(boundary[:, 1].max())) + 1

    bw = x_max - x_min
    bh = y_max - y_min

    # Clamp to non-negative
    if bw <= 0 or bh <= 0:
        # Degenerate case — return empty tile
        return np.zeros((1, 1, 4), dtype=np.uint8), 0, 1, 0, 1

    # Render onto small canvas with transparent background
    small = np.zeros((bh, bw, 4), dtype=np.uint8)

    # Shift boundary to small canvas coords
    shifted = boundary.copy()
    shifted[:, 0] -= x_min
    shifted[:, 1] -= y_min

    # Draw filled RBC body
    rr, cc = draw.polygon(shifted[:, 1], shifted[:, 0], shape=(bh, bw))  # type: ignore[reportUnknownMemberType]
    small[rr, cc, :3] = RBC_BODY
    small[rr, cc, 3] = 255

    # Build body mask for pallor clipping and rim computation
    body_mask = np.zeros((bh, bw), dtype=np.bool_)
    body_mask[rr, cc] = True

    # Draw central pallor (~35% of RBC radius)
    radius_px = _estimate_radius_px(shifted)
    pallor_radius = max(1, round(radius_px * _RBC_CENTRAL_PALLOR_RADIUS_FRACTION))
    pcx = float(shifted[:, 0].mean())
    pcy = float(shifted[:, 1].mean())
    prr, pcc = draw.disk((int(pcy), int(pcx)), pallor_radius, shape=(bh, bw))  # type: ignore[reportUnknownMemberType]
    pallor_mask = np.zeros((bh, bw), dtype=np.bool_)
    pallor_mask[prr, pcc] = True
    pallor_mask &= body_mask
    small[pallor_mask, :3] = RBC_CENTRAL_PALLOR
    small[pallor_mask, 3] = 255

    # Draw rim (outer ring) — dilate body mask by 1 px, subtract original
    dilated = np.asarray(
        binary_dilation(body_mask, iterations=_RBC_RIM_WIDTH_PX),
        dtype=np.bool_,
    )
    rim_mask = dilated & ~body_mask
    small[rim_mask, :3] = RBC_RIM
    small[rim_mask, 3] = 255

    return small, y_min, y_max, x_min, x_max
