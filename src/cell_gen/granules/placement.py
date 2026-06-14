from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from cell_gen.types import BoolArray, WBCType

__all__: list[str] = ["GranulePosition", "place_granules"]


@dataclass
class GranulePosition:
    """Position and size of a single granule.

    Attributes:
        x: X coordinate in pixels.
        y: Y coordinate in pixels.
        radius: Granule radius in pixels.
    """

    x: float
    y: float
    radius: float


def place_granules(
    cytoplasm_mask: BoolArray,
    nucleus_mask: BoolArray,
    wbc_type: WBCType,
    rng: np.random.Generator,
) -> list[GranulePosition]:
    """Place granules in the cytoplasm using Poisson disc sampling.

    Granules are placed only in cytoplasm pixels, excluding the nucleus
    region. The count is determined by the WBC type.

    Args:
        cytoplasm_mask: Boolean mask of the cytoplasm region.
        nucleus_mask: Boolean mask of the nucleus region.
        wbc_type: Type of white blood cell.
        rng: Random number generator.

    Returns:
        List of GranulePosition objects.
    """
    # Get valid pixel coordinates (in cytoplasm, not in nucleus)
    valid_pixels = np.argwhere(cytoplasm_mask & ~nucleus_mask)
    if len(valid_pixels) == 0:
        return []

    # Determine granule count based on cell type
    count = GRANULE_COUNTS.get(wbc_type, 0)
    if count == 0:
        return []

    # Determine granule radius based on cell type
    radius = GRANULE_RADII.get(wbc_type, 1.5)

    # Poisson disc sampling
    positions = _poisson_disc_sampling(
        valid_pixels, count, radius, cytoplasm_mask, nucleus_mask, rng
    )

    return [GranulePosition(x=float(p[1]), y=float(p[0]), radius=radius) for p in positions]


# Granule counts per cell type — per SPEC §5
GRANULE_COUNTS: dict[WBCType, int] = {
    WBCType.NEUTROPHIL: 75,
    WBCType.EOSINOPHIL: 50,
    WBCType.BASOPHIL: 30,
    WBCType.LYMPHOCYTE_SMALL: 0,
    WBCType.LYMPHOCYTE_LARGE: 10,
    WBCType.MONOCYTE: 0,
}

# Granule radii in pixels — per SPEC §5
GRANULE_RADII: dict[WBCType, float] = {
    WBCType.NEUTROPHIL: 1.2,
    WBCType.EOSINOPHIL: 2.0,
    WBCType.BASOPHIL: 1.8,
    WBCType.LYMPHOCYTE_SMALL: 0.0,
    WBCType.LYMPHOCYTE_LARGE: 0.8,
    WBCType.MONOCYTE: 0.0,
}


def _poisson_disc_sampling(
    valid_pixels: npt.NDArray[np.intp],
    count: int,
    min_radius: float,
    cytoplasm_mask: BoolArray,
    nucleus_mask: BoolArray,
    rng: np.random.Generator,
) -> list[tuple[int, int]]:
    """Place points using Poisson disc sampling.

    Uses a dart-throwing approach with a rejection buffer.

    Args:
        valid_pixels: Array of (y, x) coordinates of valid pixels.
        count: Target number of granules.
        min_radius: Minimum distance between granules (in pixels).
        cytoplasm_mask: Boolean mask of the cytoplasm region.
        nucleus_mask: Boolean mask of the nucleus region.
        rng: Random number generator.

    Returns:
        List of (y, x) tuples for granule centres.
    """
    if len(valid_pixels) == 0:
        return []

    max_y = int(valid_pixels[:, 0].max())
    max_x = int(valid_pixels[:, 1].max())

    # Build a spatial grid for fast neighbour lookup
    cell_size = min_radius / np.sqrt(2)
    grid_h = int(np.ceil(max_y / cell_size)) + 1
    grid_w = int(np.ceil(max_x / cell_size)) + 1
    grid = np.full((grid_h, grid_w), -1, dtype=np.intp)

    # Store all placed positions (initial + new) for neighbour lookup
    all_positions: list[tuple[int, int]] = list(valid_pixels)  # pyright: ignore[reportArgumentType]

    # Helper to set grid cell
    def _set_grid(y: int, x: int, idx: int) -> None:
        gy = min(int(y / cell_size), grid_h - 1)
        gx = min(int(x / cell_size), grid_w - 1)
        grid[gy, gx] = idx

    # Helper to check neighbours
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

    # Start from a random valid pixel
    positions: list[tuple[int, int]] = []
    active: list[int] = [int(rng.integers(0, len(valid_pixels)))]

    max_attempts = 30

    while len(positions) < count and active:
        idx = int(rng.integers(len(active)))
        seed_idx = active.pop(idx)
        sy, sx = all_positions[seed_idx]

        # Try placing within a ring around the seed
        placed = False
        for _attempt in range(max_attempts):
            angle = rng.uniform(0, 2 * np.pi)
            distance = rng.uniform(min_radius, min_radius * 2)
            px = int(sx + distance * np.cos(angle))
            py = int(sy + distance * np.sin(angle))

            # Check bounds
            if py < 0 or py >= max_y or px < 0 or px >= max_x:
                continue

            # Check if pixel is valid
            if not (bool(cytoplasm_mask[py, px]) and not bool(nucleus_mask[py, px])):
                continue

            # Check no neighbours
            if not _has_neighbour(py, px):
                new_idx = len(all_positions)
                all_positions.append((py, px))
                positions.append((py, px))
                _set_grid(py, px, new_idx)
                active.append(new_idx)
                placed = True
                break

        if not placed:
            continue

    return positions
