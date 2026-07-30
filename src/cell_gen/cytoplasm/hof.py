from __future__ import annotations

from typing import Final

import numpy as np
import numpy.typing as npt
from skimage import (
    draw,  # pyright: ignore[reportMissingImports, reportUnknownVariableType]  # skimage has no type stubs
)

from cell_gen.types import RGBA, RenderScale, WBCType

__all__: list[str] = ["render_perinuclear_hof"]

# Perinuclear Hof parameters — per SPEC §4.3
# Size: 2-5 um
_HOF_SIZE_UM_MIN: Final[float] = 2.0
_HOF_SIZE_UM_MAX: Final[float] = 5.0
# Colour: 15-20% lighter than surrounding cytoplasm
_HOF_LIGHTEN_FACTOR: Final[float] = 1.18
# Frequency: present in ~30% of lymphocytes
_HOF_PRESENCE_PROBABILITY: Final[float] = 0.30


def render_perinuclear_hof(
    image: npt.NDArray[np.uint8],
    cytoplasm_mask: npt.NDArray[np.bool_],
    nucleus_mask: npt.NDArray[np.bool_],
    wbc_type: WBCType,
    render_scale: RenderScale,
    rng: np.random.Generator,
) -> npt.NDArray[np.uint8]:
    """Render a perinuclear Hof (Golgi zone) on lymphocyte cytoplasm.

    Some lymphocytes show a pale Golgi zone adjacent to the nucleus:
    oval shape, 2-5 um size, 15-20% lighter than surrounding cytoplasm,
    positioned randomly adjacent to the nuclear membrane.
    Present in ~30% of lymphocytes.

    Args:
        image: RGB image array with cytoplasm already rendered.
        cytoplasm_mask: Boolean mask of the cytoplasm region.
        nucleus_mask: Boolean mask of the nucleus region.
        wbc_type: Type of white blood cell (only effective for lymphocytes).
        render_scale: Render scale context for um-to-pixel conversions.
        rng: Random number generator.

    Returns:
        Image with perinuclear Hof rendered (if present), as RGBA.
    """
    # Only apply to lymphocyte types
    if wbc_type not in (
        WBCType.LYMPHOCYTE_SMALL,
        WBCType.LYMPHOCYTE_LARGE,
    ):
        return image

    # 30% chance of presence per SPEC §4.3
    if rng.random() > _HOF_PRESENCE_PROBABILITY:
        return image

    # Find nucleus boundary pixels for adjacency
    nucleus_coords = np.argwhere(nucleus_mask)
    if len(nucleus_coords) == 0:
        return image

    # Pick a random nucleus boundary pixel
    boundary_idx = int(rng.integers(0, len(nucleus_coords)))
    ny, nx = nucleus_coords[boundary_idx]

    # Size in pixels
    size_um = rng.uniform(_HOF_SIZE_UM_MIN, _HOF_SIZE_UM_MAX)
    size_px = render_scale.to_px(size_um)

    # Position the Hof slightly outside the nucleus (push outward)
    ny_float = float(ny)
    nx_float = float(nx)
    centre_y = float(image.shape[0]) / 2.0
    centre_x = float(image.shape[1]) / 2.0
    outward_dy = ny_float - centre_y
    outward_dx = nx_float - centre_x
    outward_len = max(0.001, (outward_dx**2 + outward_dy**2) ** 0.5)
    outward_dx /= outward_len
    outward_dy /= outward_len

    hof_cy = ny_float + outward_dy * size_px
    hof_cx = nx_float + outward_dx * size_px

    # Oval dimensions
    rx = size_px * rng.uniform(0.8, 1.2)
    ry = size_px * rng.uniform(0.6, 1.0)
    angle = float(rng.uniform(0, np.pi))

    # Draw filled ellipse using skimage draw
    h = image.shape[0]
    w = image.shape[1]
    rr, cc = draw.ellipse(  # pyright: ignore[reportUnknownMemberType]
        int(hof_cy),
        int(hof_cx),
        int(ry),
        int(rx),
        shape=(h, w),
        rotation=angle,
    )  # pyright: ignore[reportUnknownArgumentType]

    # Create Hof mask
    hof_mask = np.zeros((h, w), dtype=np.bool_)
    hof_mask[rr, cc] = True  # pyright: ignore[reportUnknownMemberType]  # draw.ellipse returns unknown-typed arrays

    # Apply only where cytoplasm exists
    apply_mask = hof_mask & cytoplasm_mask
    if np.any(apply_mask):
        coords = np.argwhere(apply_mask)
        # Lymphocyte base colour
        if wbc_type == WBCType.LYMPHOCYTE_LARGE:
            base_color: RGBA = (180, 200, 228, 255)
        else:
            base_color = (200, 216, 232, 255)

        hof_color: RGBA = (
            min(255, int(base_color[0] * _HOF_LIGHTEN_FACTOR)),
            min(255, int(base_color[1] * _HOF_LIGHTEN_FACTOR)),
            min(255, int(base_color[2] * _HOF_LIGHTEN_FACTOR)),
            128,  # semi-transparent
        )

        for c in range(3):
            channel = image[coords[:, 0], coords[:, 1], c].astype(np.float64)
            # Blend: 60% hof colour, 40% cytoplasm
            blended = channel * 0.4 + hof_color[c] * 0.6
            clipped: npt.NDArray[np.float64] = np.clip(  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]  # numpy clip on unknown-typed array
                np.round(blended),
                0,
                255,  # pyright: ignore[reportUnknownArgumentType]  # numpy round on unknown-typed array
            )
            image[coords[:, 0], coords[:, 1], c] = clipped.astype(  # pyright: ignore[reportUnknownMemberType]  # indexing on unknown-typed array
                np.uint8
            )
        # Set alpha on hof region
        image[coords[:, 0], coords[:, 1], 3] = 255

    return image
