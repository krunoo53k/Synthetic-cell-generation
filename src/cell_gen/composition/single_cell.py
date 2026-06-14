from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_fill_holes  # type: ignore[reportUnknownVariableType]

from cell_gen.config import (
    CELL_RADIUS_UM,
    MICROSCOPE_RESOLUTION_UM_PER_PX,
)
from cell_gen.cytoplasm.fill import render_cytoplasm
from cell_gen.cytoplasm.texture import apply_ground_glass_texture
from cell_gen.granules.placement import place_granules
from cell_gen.granules.render import render_granules
from cell_gen.microscopy.artifacts import apply_compression_artifacts, apply_sensor_noise
from cell_gen.microscopy.depth_of_field import apply_depth_of_field_blur
from cell_gen.microscopy.illumination import apply_illumination
from cell_gen.nucleus.chromatin import generate_chromatin_texture
from cell_gen.nucleus.membrane import render_nuclear_membrane
from cell_gen.nucleus.shapes import generate_nucleus_shape
from cell_gen.shapes.parametric import generate_cell_boundary
from cell_gen.types import BoolArray, UInt8Array, WBCType
from cell_gen.vacuoles.render import place_and_render_vacuoles

__all__: list[str] = ["generate_single_cell"]


def generate_single_cell(
    wbc_type: WBCType,
    image_size: tuple[int, int] = (512, 512),
    rng: np.random.Generator | None = None,
) -> UInt8Array:
    """Generate a synthetic single-cell image.

    Full pipeline: cell boundary -> nucleus -> chromatin -> cytoplasm ->
    granules -> vacuoles -> microscopy effects.

    Args:
        wbc_type: Type of white blood cell to generate.
        image_size: Output image dimensions (height, width) in pixels.
        rng: Random number generator. If None, uses seed 42.

    Returns:
        RGB image array (uint8, shape=(height, width, 3)).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    h, w = image_size
    center_x = float(w) / 2.0
    center_y = float(h) / 2.0

    # Convert cell radius from microns to pixels
    cell_radius_um = CELL_RADIUS_UM.get(wbc_type, 7.0)
    cell_radius_px = cell_radius_um / MICROSCOPE_RESOLUTION_UM_PER_PX

    # --- Step 1: Generate cell boundary ---
    cell_boundary = generate_cell_boundary(
        wbc_type=wbc_type,
        radius_px=cell_radius_px,
        rng=rng,
    )

    # Offset boundary to image center
    cell_boundary[:, 0] += center_x
    cell_boundary[:, 1] += center_y

    # --- Step 2: Create cell mask ---
    cell_mask = np.zeros((h, w), dtype=np.bool_)
    bx = cell_boundary[:, 0].astype(np.intp)
    by = cell_boundary[:, 1].astype(np.intp)
    cell_mask[by, bx] = True
    filled = binary_fill_holes(cell_mask)  # type: ignore[reportUnknownVariableType]
    cell_mask = np.asarray(filled, dtype=np.bool_) if filled is not None else cell_mask

    # --- Step 3: Generate nucleus ---
    nucleus_shapes = generate_nucleus_shape(
        wbc_type=wbc_type,
        cell_radius_px=cell_radius_px,
        rng=rng,
    )

    # --- Step 4: Create nucleus mask ---
    nucleus_mask = np.zeros((h, w), dtype=np.bool_)
    if isinstance(nucleus_shapes, list):
        for lobe in nucleus_shapes:
            lx = lobe[:, 0].astype(np.intp) + int(center_x)
            ly = lobe[:, 1].astype(np.intp) + int(center_y)
            nucleus_mask[ly, lx] = True
    else:
        lx = nucleus_shapes[:, 0].astype(np.intp) + int(center_x)
        ly = nucleus_shapes[:, 1].astype(np.intp) + int(center_y)
        nucleus_mask[ly, lx] = True
    nucleus_mask = binary_fill_holes(nucleus_mask).astype(np.bool_)  # type: ignore[reportUnknownVariableType, reportUnknownMemberType]

    # --- Step 5: Compose nucleus (chromatin + membrane) ---
    chromatin = generate_chromatin_texture(
        nucleus_mask=nucleus_mask,
        wbc_type=wbc_type,
        rng=rng,
    )
    membrane = render_nuclear_membrane(
        nucleus_mask=nucleus_mask,
        color=(60, 20, 80),
    )
    nucleus_image = np.where(
        nucleus_mask[:, :, np.newaxis],
        np.stack([chromatin, chromatin, chromatin], axis=2),
        0,
    )
    nucleus_image = np.maximum(nucleus_image, membrane)

    # --- Step 6: Render cytoplasm ---
    image = render_cytoplasm(
        cell_mask=cell_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=wbc_type,
        rng=rng,
    )

    # --- Step 8: Apply ground-glass texture ---
    cytoplasm_mask: BoolArray = (cell_mask & ~nucleus_mask).astype(np.bool_)
    image = apply_ground_glass_texture(
        image=image,
        mask=cytoplasm_mask,
        rng=rng,
    )

    # --- Step 9: Place and render granules ---
    granule_positions = place_granules(
        cytoplasm_mask=cytoplasm_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=wbc_type,
        rng=rng,
    )
    image = render_granules(
        image=image,
        positions=granule_positions,
        wbc_type=wbc_type,
        rng=rng,
    )

    # --- Step 10: Place and render vacuoles ---
    image = place_and_render_vacuoles(
        image=image,
        cytoplasm_mask=cytoplasm_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=wbc_type,
        rng=rng,
    )

    # --- Step 11: Apply microscopy effects ---
    # Illumination (vignette)
    image = apply_illumination(
        image=image,
        center_x=center_x,
        center_y=center_y,
    )

    # Depth of field blur
    image = apply_depth_of_field_blur(
        image=image,
        center_x=center_x,
        center_y=center_y,
        blur_radius=2.0,
    )

    # Sensor noise
    image = apply_sensor_noise(
        image=image,
        sigma=1.5,
        rng=rng,
    )

    # Compression artifacts
    image = apply_compression_artifacts(image, quality=95)

    return image
