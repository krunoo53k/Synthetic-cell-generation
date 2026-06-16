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
    simulating a blood smear slide. Uses alpha-over compositing
    for proper blending of overlapping cells.

    Args:
        image_size: Output image dimensions (height, width) in pixels.
        cell_counts: Mapping of WBC type to count. Defaults to balanced distribution.
        rng: Random number generator. If None, uses seed 42.

    Returns:
        RGBA image array (uint8, shape=(height, width, 4)).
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

    # Start with opaque background
    image = np.full((h, w, 4), (*BACKGROUND, 255), dtype=np.uint8)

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

            # Composite onto image using alpha-over
            y_end = min(y_offset + cell.shape[0], h)
            x_end = min(x_offset + cell.shape[1], w)
            cell_h = y_end - y_offset
            cell_w = x_end - x_offset

            dst = image[y_offset:y_end, x_offset:x_end].astype(np.float64)
            src = cell[:cell_h, :cell_w].astype(np.float64)

            src_rgb = src[:, :, :3]
            src_a = src[:, :, 3] / 255.0
            dst_rgb = dst[:, :, :3]
            dst_a = dst[:, :, 3] / 255.0

            # Over operator (broadcast src_a to 3 channels)
            src_a_3 = src_a[:, :, np.newaxis]
            result_a = src_a + dst_a * (1.0 - src_a)
            result_rgb = src_rgb + dst_rgb * (1.0 - src_a_3)

            # Un-premultiply
            safe_a = np.where(result_a > 0, result_a, 1.0)
            result_rgb = result_rgb / safe_a[:, :, np.newaxis]

            image[y_offset:y_end, x_offset:x_end, :3] = np.clip(
                np.round(result_rgb), 0, 255
            ).astype(np.uint8)
            image[y_offset:y_end, x_offset:x_end, 3] = np.clip(
                np.round(result_a * 255), 0, 255
            ).astype(np.uint8)

    return image
