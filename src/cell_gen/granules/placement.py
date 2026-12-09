from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Final

import numpy as np
import numpy.typing as npt

from cell_gen.config import (
    BASOPHIL_GRANULE_RADIUS_PX_MAX,
    BASOPHIL_GRANULE_RADIUS_PX_MIN,
    CELL_RADIUS_UM,
)
from cell_gen.types import RenderScale, WBCType

__all__: list[str] = [
    "GRANULE_COLOURS",
    "GranulePosition",
    "GranuleType",
    "PlacementStrategy",
    "place_granules",
]

# Sparse placement near-nucleus radius in um — per SPEC §5.2
_SPARSE_NEAR_NUCLEUS_RADIUS_UM: Final[float] = 5.0

# Scattered placement constants — per SPEC §5.1 (LGL azurophilic granules)
_SCATTERED_MIN_ATTEMPTS: Final[int] = 100
_SCATTERED_ATTEMPTS_PER_GRANULE: Final[int] = 50
_LGL_PERIPHERAL_THRESHOLD_FRACTION: Final[float] = 0.6
_LGL_PERIPHERAL_REJECTION_PROBABILITY: Final[float] = 0.5


class GranuleType(Enum):
    """Type of granule for placement and rendering.

    Attributes:
        SECONDARY: Specific/secondary granules (neutrophil dust).
        PRIMARY: Azurophilic/primary granules (dark, near nucleus).
        EOSINOPHIL: Eosinophil-specific granules (red-orange, refractile).
        BASOPHIL: Basophil-specific granules (deep purple, over nucleus).
        AZUROPHILIC: LGL azurophilic granules (reddish-purple, scattered).
    """

    SECONDARY = "secondary"
    PRIMARY = "primary"
    EOSINOPHIL = "eosinophil"
    BASOPHIL = "basophil"
    AZUROPHILIC = "azurophilic"


class PlacementStrategy(Enum):
    """Granule placement algorithm.

    Attributes:
        EVEN: Uniform distribution across cytoplasm.
        EVEN_DENSE: Same as even but with more candidates.
        SPARSE: 70% near nucleus, 30% anywhere.
        CLUMPED: 3-5 cluster centres with Gaussian spread.
        SCATTERED: Uniform random sample.
        OVER_NUCLEUS: Place granules over nucleus region (basophils).
    """

    EVEN = "even"
    EVEN_DENSE = "even_dense"
    SPARSE = "sparse"
    CLUMPED = "clumped"
    SCATTERED = "scattered"
    OVER_NUCLEUS = "over_nucleus"


@dataclass
class GranulePosition:
    """Position and size of a single granule.

    Attributes:
        x: X coordinate in pixels.
        y: Y coordinate in pixels.
        radius: Granule radius in pixels.
        granule_type: Type of granule for colour and rendering effects.
    """

    x: float
    y: float
    radius: float
    granule_type: GranuleType = GranuleType.SECONDARY


# Granule colour palette per type — per SPEC §5.1
GRANULE_COLOURS: Final[dict[GranuleType, tuple[int, int, int]]] = {
    GranuleType.SECONDARY: (240, 220, 210),  # faint pinkish-lilac
    GranuleType.PRIMARY: (96, 32, 80),  # reddish-purple azurophilic
    GranuleType.EOSINOPHIL: (224, 64, 32),  # brilliant red-orange
    GranuleType.BASOPHIL: (20, 25, 80),  # dark navy blue — per SPEC §5.1
    GranuleType.AZUROPHILIC: (96, 32, 80),  # reddish-purple
}

# Granule radius in um per type — per SPEC §5.1
_GRANULE_RADIUS_UM: dict[GranuleType, float] = {
    GranuleType.SECONDARY: 0.35,  # 0.2-0.5 um
    GranuleType.PRIMARY: 0.55,  # 0.3-0.8 um
    GranuleType.EOSINOPHIL: 0.75,  # 0.5-1.0 um
    # Legacy um budget — superseded for basophils by pixel-space sizing
    # (BASOPHIL_GRANULE_RADIUS_PX_MIN/MAX) per SPEC reconciliation C1.
    GranuleType.BASOPHIL: 1.5,
    GranuleType.AZUROPHILIC: 0.75,  # 0.5-1.0 um
}

# Granule size CV (coefficient of variation) per type — per SPEC §5.1
# Basophil: unused — pixel-space uniform radius sampling replaces the
# multiplicative CV (see _place_single_type) per SPEC reconciliation C1.
_GRANULE_SIZE_CV: dict[GranuleType, float] = {
    GranuleType.SECONDARY: 0.0,  # uniform (rendered as noise overlay)
    GranuleType.PRIMARY: 0.15,
    GranuleType.EOSINOPHIL: 0.15,
    GranuleType.BASOPHIL: 0.50,
    GranuleType.AZUROPHILIC: 0.15,
}

# Granule count ranges per cell type — per SPEC §5.1
# Format: (secondary_range, primary_or_azurophilic_range)
# Each range is (min, max) — counts are sampled uniformly at generation time.
# Basophil counts exceed the literal SPEC §5.1 range (20-50) by design: the
# fine pixel-space granules that mask (but do not erase) the nucleus require
# a high count to form a continuous punctate curtain (baseline report,
# improvement direction 3; SPEC reconciliation C1).
_GRANULE_COUNT_RANGES: Final[dict[WBCType, tuple[tuple[int, int], tuple[int, int]]]] = {
    WBCType.NEUTROPHIL: ((50, 100), (5, 15)),
    WBCType.EOSINOPHIL: ((50, 100), (0, 0)),
    WBCType.BASOPHIL: ((500, 900), (0, 0)),
    WBCType.MONOCYTE: ((0, 0), (0, 0)),
    WBCType.LYMPHOCYTE_SMALL: ((0, 0), (0, 0)),
    WBCType.LYMPHOCYTE_LARGE: ((0, 0), (5, 15)),
    WBCType.BAND_NEUTROPHIL: ((50, 100), (5, 15)),
}

# Placement strategy per cell type
_PLACEMENT_STRATEGIES: dict[WBCType, tuple[PlacementStrategy, PlacementStrategy]] = {
    WBCType.NEUTROPHIL: (PlacementStrategy.EVEN, PlacementStrategy.SPARSE),
    WBCType.EOSINOPHIL: (PlacementStrategy.EVEN, PlacementStrategy.EVEN),
    WBCType.BASOPHIL: (
        PlacementStrategy.OVER_NUCLEUS,
        PlacementStrategy.OVER_NUCLEUS,
    ),  # full cell coverage — per SPEC §5.4
    WBCType.MONOCYTE: (PlacementStrategy.EVEN, PlacementStrategy.EVEN),
    WBCType.LYMPHOCYTE_SMALL: (PlacementStrategy.EVEN, PlacementStrategy.EVEN),
    WBCType.LYMPHOCYTE_LARGE: (PlacementStrategy.SCATTERED, PlacementStrategy.SCATTERED),
    WBCType.BAND_NEUTROPHIL: (PlacementStrategy.EVEN, PlacementStrategy.SPARSE),
}


def place_granules(
    cytoplasm_mask: npt.NDArray[np.bool_],
    nucleus_mask: npt.NDArray[np.bool_],
    wbc_type: WBCType,
    render_scale: RenderScale,
    rng: np.random.Generator,
    nucleus_centre_px: tuple[float, float] | None = None,
) -> list[GranulePosition]:
    """Place granules in the cytoplasm using cell-type-appropriate strategies.

    Places both secondary (dust-like) and primary (azurophilic) granules
    for neutrophils, eosinophil granules for eosinophils, basophil granules
    over the nucleus, and azurophilic granules for LGL.

    Args:
        cytoplasm_mask: Boolean mask of the cytoplasm region.
        nucleus_mask: Boolean mask of the nucleus region.
        wbc_type: Type of white blood cell.
        rng: Random number generator.
        nucleus_centre_px: (x, y) centre of the nucleus in pixel coords.
            Required for sparse and peripheral placement strategies.

    Returns:
        List of GranulePosition objects with pixel coordinates and radii.
    """
    if nucleus_centre_px is None:
        h, w = cytoplasm_mask.shape
        nucleus_centre_px = (float(w) / 2.0, float(h) / 2.0)

    sec_range, pri_range = _GRANULE_COUNT_RANGES.get(wbc_type, ((0, 0), (0, 0)))

    sec_count = int(rng.integers(sec_range[0], sec_range[1] + 1)) if sec_range[1] > 0 else 0
    pri_count = int(rng.integers(pri_range[0], pri_range[1] + 1)) if pri_range[1] > 0 else 0

    sec_strategy, pri_strategy = _PLACEMENT_STRATEGIES.get(
        wbc_type, (PlacementStrategy.EVEN, PlacementStrategy.EVEN)
    )

    positions: list[GranulePosition] = []

    # Determine placement masks for secondary and primary granules
    # OVER_NUCLEUS / CLUMPED-basophil: granules placed across entire cell (including nucleus)
    # per SPEC §5.4 — basophil granules obscure the nucleus
    full_cell_mask = cytoplasm_mask | nucleus_mask
    _is_basophil = wbc_type == WBCType.BASOPHIL
    if sec_strategy == PlacementStrategy.OVER_NUCLEUS or (
        sec_strategy == PlacementStrategy.CLUMPED and _is_basophil
    ):
        sec_placement_mask = full_cell_mask.copy()
    else:
        sec_placement_mask = cytoplasm_mask & ~nucleus_mask

    if pri_strategy == PlacementStrategy.OVER_NUCLEUS or (
        pri_strategy == PlacementStrategy.CLUMPED and _is_basophil
    ):
        pri_placement_mask = full_cell_mask.copy()
    else:
        pri_placement_mask = cytoplasm_mask & ~nucleus_mask

    # Place secondary granules
    if sec_count > 0:
        sec_positions = _place_single_type(
            placement_mask=sec_placement_mask,
            granule_type=GranuleType.SECONDARY
            if wbc_type in (WBCType.NEUTROPHIL, WBCType.BAND_NEUTROPHIL)
            else GranuleType.EOSINOPHIL
            if wbc_type == WBCType.EOSINOPHIL
            else GranuleType.BASOPHIL
            if wbc_type == WBCType.BASOPHIL
            else GranuleType.SECONDARY,
            count=sec_count,
            strategy=sec_strategy,
            render_scale=render_scale,
            nucleus_centre_px=nucleus_centre_px,
            rng=rng,
        )
        positions.extend(sec_positions)

    # Place primary granules
    if pri_count > 0:
        pri_positions = _place_single_type(
            placement_mask=pri_placement_mask,
            granule_type=GranuleType.PRIMARY
            if wbc_type in (WBCType.NEUTROPHIL, WBCType.BAND_NEUTROPHIL)
            else GranuleType.AZUROPHILIC
            if wbc_type == WBCType.LYMPHOCYTE_LARGE
            else GranuleType.PRIMARY,
            count=pri_count,
            strategy=pri_strategy,
            render_scale=render_scale,
            nucleus_centre_px=nucleus_centre_px,
            rng=rng,
        )
        positions.extend(pri_positions)

    return positions


def _place_single_type(
    placement_mask: npt.NDArray[np.bool_],
    granule_type: GranuleType,
    count: int,
    strategy: PlacementStrategy,
    render_scale: RenderScale,
    nucleus_centre_px: tuple[float, float],
    rng: np.random.Generator,
) -> list[GranulePosition]:
    """Place granules of a single type using the specified strategy.

    Args:
        placement_mask: Boolean mask of valid placement region.
        granule_type: Type of granule to place.
        count: Target number of granules.
        strategy: Placement algorithm.
        nucleus_centre_px: (x, y) centre of the nucleus.
        rng: Random number generator.

    Returns:
        List of GranulePosition objects.
    """
    valid_pixels = np.argwhere(placement_mask)
    if len(valid_pixels) == 0 or count == 0:
        return []

    if granule_type == GranuleType.BASOPHIL:
        # Basophil granules are sized in pixel space, not um: the fine
        # punctate granularity that masks (but does not erase) the nucleus
        # must stay fine at presentation scale regardless of the um budget
        # (SPEC reconciliation C1). The spacing radius for placement is the
        # midpoint of the pixel radius budget; per-granule radii are
        # assigned after placement.
        radius_px = 0.5 * (BASOPHIL_GRANULE_RADIUS_PX_MIN + BASOPHIL_GRANULE_RADIUS_PX_MAX)
    else:
        radius_px = render_scale.to_px(_GRANULE_RADIUS_UM[granule_type])

    match strategy:
        case PlacementStrategy.EVEN | PlacementStrategy.EVEN_DENSE:
            positions = _place_even(
                valid_pixels, count, radius_px, placement_mask, granule_type, rng
            )
        case PlacementStrategy.SPARSE:
            positions = _place_sparse(
                valid_pixels,
                placement_mask,
                count,
                radius_px,
                granule_type,
                nucleus_centre_px,
                render_scale,
                rng,
            )
        case PlacementStrategy.CLUMPED:
            positions = _place_clumped(
                valid_pixels, count, radius_px, placement_mask, granule_type, rng
            )
        case PlacementStrategy.SCATTERED:
            positions = _place_scattered(
                valid_pixels,
                count,
                radius_px,
                placement_mask,
                granule_type,
                nucleus_centre_px,
                render_scale,
                rng,
            )
        case PlacementStrategy.OVER_NUCLEUS:
            positions = _place_over_nucleus(
                valid_pixels, count, radius_px, placement_mask, granule_type, rng
            )
        case _:
            positions = _place_even(
                valid_pixels, count, radius_px, placement_mask, granule_type, rng
            )

    if granule_type == GranuleType.BASOPHIL:
        # Per-granule pixel-space radii — per SPEC §5.1 as reconciled by
        # the baseline comparison (finding C1). Uniform sampling within the
        # pixel budget replaces the former multiplicative um-CV.
        if len(positions) > 0:
            radii = rng.uniform(
                BASOPHIL_GRANULE_RADIUS_PX_MIN, BASOPHIL_GRANULE_RADIUS_PX_MAX, len(positions)
            )
            for pos, granule_radius in zip(positions, radii, strict=True):
                pos.radius = float(granule_radius)
    else:
        # Apply size CV to each granule's radius — per SPEC §5.1
        size_cv = _GRANULE_SIZE_CV.get(granule_type, 0.0)
        if size_cv > 0 and len(positions) > 0:
            scales = rng.normal(1.0, size_cv, len(positions))
            for i, pos in enumerate(positions):
                pos.radius = max(0.5, pos.radius * float(scales[i]))

    return positions


def _place_even(
    valid_pixels: npt.NDArray[np.intp],
    count: int,
    radius_px: float,
    placement_mask: npt.NDArray[np.bool_],
    granule_type: GranuleType,
    rng: np.random.Generator,
) -> list[GranulePosition]:
    """Place granules evenly using Poisson disc sampling."""
    return _poisson_disc_sampling(valid_pixels, count, radius_px, placement_mask, granule_type, rng)


def _place_sparse(
    valid_pixels: npt.NDArray[np.intp],
    placement_mask: npt.NDArray[np.bool_],
    count: int,
    radius_px: float,
    granule_type: GranuleType,
    nucleus_centre_px: tuple[float, float],
    render_scale: RenderScale,
    rng: np.random.Generator,
) -> list[GranulePosition]:
    """Place 70% of granules near nucleus, 30% anywhere."""
    near_count = int(count * 0.7)
    far_count = count - near_count

    # Get pixels near nucleus (within biological near-nucleus radius)
    ny, nx = np.meshgrid(  # pyright: ignore[reportUnknownVariableType]
        np.arange(placement_mask.shape[0]),  # pyright: ignore[reportUnknownArgumentType]
        np.arange(placement_mask.shape[1]),  # pyright: ignore[reportUnknownArgumentType]
        indexing="ij",
    )
    dist_from_centre = np.sqrt(  # pyright: ignore[reportUnknownArgumentType]
        (nx - nucleus_centre_px[0]) ** 2  # pyright: ignore[reportUnknownArgumentType]
        + (ny - nucleus_centre_px[1]) ** 2
    )
    near_radius_px = render_scale.to_px(_SPARSE_NEAR_NUCLEUS_RADIUS_UM)
    near_mask = dist_from_centre < near_radius_px
    near_pixels = np.argwhere(placement_mask & near_mask)

    positions: list[GranulePosition] = []
    if len(near_pixels) > 0 and near_count > 0:
        positions.extend(
            _poisson_disc_sampling(
                near_pixels, near_count, radius_px, placement_mask, granule_type, rng
            )
        )
    if len(valid_pixels) > 0 and far_count > 0:
        positions.extend(
            _poisson_disc_sampling(
                valid_pixels, far_count, radius_px, placement_mask, granule_type, rng
            )
        )
    return positions


def _place_clumped(
    valid_pixels: npt.NDArray[np.intp],
    count: int,
    radius_px: float,
    placement_mask: npt.NDArray[np.bool_],
    granule_type: GranuleType,
    rng: np.random.Generator,
) -> list[GranulePosition]:
    """Generate 3-5 cluster centres and distribute granules around each."""
    n_clusters = int(rng.integers(3, 6))
    cluster_centres = valid_pixels[rng.choice(len(valid_pixels), n_clusters, replace=False)]

    positions: list[GranulePosition] = []
    granules_per_cluster = count // n_clusters

    for centre in cluster_centres:
        cy, cx = centre
        # Filter valid pixels near this cluster centre
        dists = np.sqrt((valid_pixels[:, 0] - cy) ** 2 + (valid_pixels[:, 1] - cx) ** 2)
        near = valid_pixels[dists < radius_px * 8]
        if len(near) > 0:
            positions.extend(
                _poisson_disc_sampling(
                    near, granules_per_cluster, radius_px, placement_mask, granule_type, rng
                )
            )

    return positions


def _place_scattered(
    valid_pixels: npt.NDArray[np.intp],
    count: int,
    radius_px: float,
    placement_mask: npt.NDArray[np.bool_],
    granule_type: GranuleType,
    nucleus_centre_px: tuple[float, float],
    render_scale: RenderScale,
    rng: np.random.Generator,
) -> list[GranulePosition]:
    """Uniform random sample with peripheral skew for LGL.

    Keeps sampling until the requested count is placed or a safe attempt
    limit is reached. This ensures LGL azurophilic granules (5-15) appear
    reliably even with the peripheral-skew rejection.

    Only marks candidate pixels as used after they are accepted (past both
    the duplicate check and the peripheral-skew rejection), so rejected
    near-centre pixels remain available for later sampling.
    """
    target = min(count, len(valid_pixels))
    if target == 0:
        return []

    # For LGL: skew toward periphery using biological cell radius
    cell_radius_um = CELL_RADIUS_UM[WBCType.LYMPHOCYTE_LARGE]
    max_dist_px = render_scale.to_px(cell_radius_um)
    peripheral_threshold = max_dist_px * _LGL_PERIPHERAL_THRESHOLD_FRACTION
    max_attempts = max(_SCATTERED_MIN_ATTEMPTS, target * _SCATTERED_ATTEMPTS_PER_GRANULE)

    positions: list[GranulePosition] = []
    used: set[tuple[int, int]] = set()

    for _ in range(max_attempts):
        if len(positions) >= target:
            break
        idx = int(rng.integers(len(valid_pixels)))
        y, x = int(valid_pixels[idx, 0]), int(valid_pixels[idx, 1])
        if (y, x) in used:
            continue
        dist = np.sqrt((x - nucleus_centre_px[0]) ** 2 + (y - nucleus_centre_px[1]) ** 2)
        if dist < peripheral_threshold and rng.random() < _LGL_PERIPHERAL_REJECTION_PROBABILITY:
            continue
        used.add((y, x))
        positions.append(
            GranulePosition(x=float(x), y=float(y), radius=radius_px, granule_type=granule_type)
        )

    return positions


def _place_over_nucleus(
    valid_pixels: npt.NDArray[np.intp],
    count: int,
    radius_px: float,
    placement_mask: npt.NDArray[np.bool_],
    granule_type: GranuleType,
    rng: np.random.Generator,
) -> list[GranulePosition]:
    """Place granules over the nucleus region (basophil obscuration)."""
    return _poisson_disc_sampling(valid_pixels, count, radius_px, placement_mask, granule_type, rng)


def _poisson_disc_sampling(
    valid_pixels: npt.NDArray[np.intp],
    count: int,
    min_radius: float,
    placement_mask: npt.NDArray[np.bool_],
    granule_type: GranuleType,
    rng: np.random.Generator,
) -> list[GranulePosition]:
    """Place points using Poisson disc sampling.

    Uses a dart-throwing approach with a spatial grid for fast neighbour lookup.

    The active list stores (y, x) coordinate tuples rather than indices,
    ensuring consistent indexing when new points are appended and popped.

    Args:
        valid_pixels: Array of (y, x) coordinates of valid pixels.
        count: Target number of granules.
        min_radius: Minimum distance between granules (in pixels).
        placement_mask: Boolean mask of valid placement region.
        granule_type: Type of granule for GranulePosition objects.
        rng: Random number generator.

    Returns:
        List of GranulePosition objects.
    """
    if len(valid_pixels) == 0:
        return []

    h, w = placement_mask.shape

    # Build a spatial grid for fast neighbour lookup
    cell_size = max(1.0, min_radius / np.sqrt(2))
    grid_h = int(np.ceil(h / cell_size)) + 1
    grid_w = int(np.ceil(w / cell_size)) + 1
    grid = np.full((grid_h, grid_w), -1, dtype=np.intp)

    # Store all placed positions for neighbour lookup
    all_positions: list[tuple[int, int]] = []

    def _set_grid(y: int, x: int, idx: int) -> None:
        gy = min(int(y / cell_size), grid_h - 1)
        gx = min(int(x / cell_size), grid_w - 1)
        grid[gy, gx] = idx

    def _has_neighbour(y: int, x: int) -> bool:
        gy = min(int(y / cell_size), grid_h - 1)
        gx = min(int(x / cell_size), grid_w - 1)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                ny, nx = gy + dy, gx + dx
                if 0 <= ny < grid_h and 0 <= nx < grid_w:
                    j = grid[ny, nx]
                    if j >= 0:
                        py, px = all_positions[j]  # pyright: ignore[reportUnknownVariableType]
                        dist = ((y - py) ** 2 + (x - px) ** 2) ** 0.5  # pyright: ignore[reportUnknownVariableType]
                        if dist < min_radius:
                            return True
        return False

    positions: list[GranulePosition] = []

    # Start with multiple seeds for dense packing — each seed can place ~1 granule
    # before its neighborhood fills, so we need enough seeds for the target count
    n_initial_seeds = min(count, max(10, min(50, len(valid_pixels))))
    seed_indices = rng.choice(len(valid_pixels), size=n_initial_seeds, replace=False)
    active: list[tuple[int, int]] = []
    for idx in seed_indices:
        y, x = valid_pixels[int(idx)]
        active.append((int(y), int(x)))
    max_attempts = 100

    while len(positions) < count and active:
        idx = int(rng.integers(len(active)))
        seed_y, seed_x = active.pop(idx)

        placed = False
        for _attempt in range(max_attempts):
            angle = rng.uniform(0, 2 * np.pi)
            distance = rng.uniform(min_radius, min_radius * 2)
            px = int(seed_x + distance * np.cos(angle))
            py = int(seed_y + distance * np.sin(angle))

            if py < 0 or py >= h or px < 0 or px >= w:
                continue
            if not bool(placement_mask[py, px]):
                continue
            if not _has_neighbour(py, px):
                new_idx = len(all_positions)
                all_positions.append((py, px))
                positions.append(
                    GranulePosition(
                        x=float(px),
                        y=float(py),
                        radius=min_radius,
                        granule_type=granule_type,
                    )
                )
                _set_grid(py, px, new_idx)
                active.append((py, px))
                placed = True
                break

        if not placed:
            continue

    return positions
