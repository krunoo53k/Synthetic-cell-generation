from __future__ import annotations

import numpy as np

from cell_gen.color.palette import BACKGROUND
from cell_gen.composition.single_cell import generate_single_cell
from cell_gen.types import UInt8Array, WBCType

__all__: list[str] = ["generate_blood_smear"]


def generate_blood_smear(
    image_size: tuple[int, int] = (1024, 1024),
    cell_counts: dict[WBCType, int] | None = None,
    rng: np.random.Generator | None = None,
) -> UInt8Array:
    """Generate a multi-cell blood smear image.

    Places multiple cells at random positions on a background,
    simulating a blood smear slide.

    Args:
        image_size: Output image dimensions (height, width) in pixels.
        cell_counts: Mapping of WBC type to count. Defaults to balanced distribution.
        rng: Random number generator. If None, uses seed 42.

    Returns:
        RGB image array (uint8, shape=(height, width, 3)).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    if cell_counts is None:
        cell_counts = {
            WBCType.NEUTROPHIL: 5,
            WBCType.EOSINOPHIL: 1,
            WBCType.BASOPHIL: 0,
            WBCType.LYMPHOCYTE_SMALL: 3,
            WBCType.LYMPHOCYTE_LARGE: 1,
            WBCType.MONOCYTE: 1,
        }

    h, w = image_size

    # Start with background
    image = np.full((h, w, 3), BACKGROUND, dtype=np.uint8)

    # Generate cells and place them
    for wbc_type, count in cell_counts.items():
        for _ in range(count):
            cell = generate_single_cell(
                wbc_type=wbc_type,
                image_size=(256, 256),
                rng=rng,
            )

            # Random position
            max_x = w - cell.shape[1]
            max_y = h - cell.shape[0]
            if max_x <= 0 or max_y <= 0:
                continue

            x_offset = int(rng.integers(0, max_x))  # pyright: ignore[reportUnknownArgumentType]
            y_offset = int(rng.integers(0, max_y))  # pyright: ignore[reportUnknownArgumentType]

            # Composite onto image
            y_end = min(y_offset + cell.shape[0], h)
            x_end = min(x_offset + cell.shape[1], w)
            cell_h = y_end - y_offset
            cell_w = x_end - x_offset

            # Create alpha mask from cell (non-zero pixels)
            cell_mask = np.any(cell > 0, axis=2)
            cell_mask = cell_mask[:cell_h, :cell_w]

            # Soften mask edges for anti-aliased compositing
            # Distance transform gives distance from each pixel to nearest background pixel
            if np.any(cell_mask):
                from scipy.ndimage import distance_transform_edt  # type: ignore[import-not-found]

                dist = distance_transform_edt(cell_mask)  # pyright: ignore[reportUnknownVariableType]
                # Use a 3px falloff zone for smooth edges
                alpha = np.clip(dist / 3.0, 0.0, 1.0)  # pyright: ignore[reportOperatorIssue]
            else:
                alpha = cell_mask.astype(np.float64)  # pyright: ignore[reportUnknownMemberType]

            # Blend with alpha
            for c in range(3):
                cell_channel = cell[:cell_h, :cell_w, c].astype(np.float64)
                bg_channel = image[y_offset:y_end, x_offset:x_end, c].astype(np.float64)
                blended = bg_channel * (1 - alpha) + cell_channel * alpha
                image[y_offset:y_end, x_offset:x_end, c] = blended.astype(np.uint8)  # pyright: ignore[reportUnknownMemberType]

    return image
